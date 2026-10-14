"""
mapper.py — ToF-based Occupancy Grid Mapper
============================================
Builds a 2D occupancy grid using VL53L5CX ToF sensor data from the drone.

Architecture:
  - CLIENT: connects to Webots telemetry on port 8768 (receives ToF + GPS data directly)
  - SERVER: serves telemetry on port 8771 (occupancy grid + obstacle points)
  - Orchestrator connects to port 8771 unchanged

Approach:
  - GPS provides drone world position directly (no IMU integration needed)
  - VL53L5CX 8x8 ToF array detects obstacles and measures heights
  - After map_stop: marks scanned area as free, obstacles as occupied
  - Saves occupancy grid + drone path for UGV navigation
"""

import os
import sys
import json
import math
import time
import asyncio
import argparse
import threading
import numpy as np
import websocket
import websockets

# Inline OccupancyGrid (no separate file needed)
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Config ────────────────────────────────────────────────────────────────────
WEBOTS_TEL_URI    = "ws://127.0.0.1:8768"  # Webots telemetry — GPS, ToF, drone state
TELEMETRY_WS_HOST = "0.0.0.0"
TELEMETRY_WS_PORT = 8771

# Camera intrinsics from camera_config.yaml

# Camera-to-body transform (T_b_c) — rotation only, for attitude correction
# Derived from proto + 45° gimbal tilt (updated from 25°)

# IMU noise parameters (must match camera_stream.py)

# VIO tuning
# Feature quality filtering: obstacle corners produce strong ORB responses.
# Floor checker squares produce weak, repetitive responses.
# Keep only the top N strongest features by ORB response score.
# Also use top 70% of image mask to still exclude closest floor region.
FEATURE_MASK_FRAC  = 0.9   # use top this fraction of image height
MIN_RESPONSE       = 0.0   # disabled — Webots synthetic scene scores are all < 1.0
MAX_MAP_POINTS    = 20000  # cap on stored map points

# ── Internal state ─────────────────────────────────────────────────────────────
_state_lock = threading.Lock()
_state = {
    "map_position":       None,
    "map_points_3d":     [],
    "occupancy_grid":      None,
    "map_complete":        False,
    "ugv_detected":        None,   # [x, y, heading_deg] from ArUco marker 0
    "target_detected":     None,   # [x, y, heading_deg] from ArUco marker 1
    "obstacle_points":     [],     # live ToF obstacle points for ArUco snapping
}

def _state_set(k, v):
    with _state_lock:
        _state[k] = v

def _state_get_all():
    with _state_lock:
        return dict(_state)

# ── Telemetry server ───────────────────────────────────────────────────────────
async def _telemetry_handler(websocket):
    addr = websocket.remote_address
    pass  # suppress connection spam
    try:
        while True:
            await websocket.send(json.dumps(_state_get_all()))
            await asyncio.sleep(0.1)
    except websockets.exceptions.ConnectionClosed:
        pass  # suppress connection spam


ARUCO_WS_PORT = 8772


async def _aruco_handler(websocket):
    """Receives ArUco detections from aruco_processor.py."""
    try:
        async for raw in websocket:
            data = json.loads(raw)
            if data.get("ugv"):
                _state_set("ugv_detected", data["ugv"])
            if data.get("target"):
                _state_set("target_detected", data["target"])
    except Exception:
        pass


async def _start_telemetry_server():
    async with websockets.serve(_aruco_handler, TELEMETRY_WS_HOST, ARUCO_WS_PORT,
                                ping_interval=None, ping_timeout=None):
        print(f"[MAP_TEL] ArUco server on ws://{TELEMETRY_WS_HOST}:{ARUCO_WS_PORT}")
        async with websockets.serve(_telemetry_handler, TELEMETRY_WS_HOST, TELEMETRY_WS_PORT):
            print(f"[MAP_TEL] Telemetry server on ws://{TELEMETRY_WS_HOST}:{TELEMETRY_WS_PORT}")
            await asyncio.Future()

def _run_telemetry_server():
    asyncio.run(_start_telemetry_server())

# ── IMU integrator ─────────────────────────────────────────────────────────────
class ToFArray:
    """
    Processes VL53L5CX 8x8 zone readings for obstacle detection.
    Each zone covers ~5.625 degrees. At 2m altitude each zone is ~20cm wide.
    """
    ZONES    = 8
    FOV_DEG  = 45.0
    ZONE_DEG = FOV_DEG / ZONES
    MIN_HEIGHT = 0.05  # minimum obstacle height to report (m)

    def __init__(self):
        self._zone_dirs = []
        for row in range(self.ZONES):
            for col in range(self.ZONES):
                ah = math.radians((col - 3.5) * self.ZONE_DEG)
                av = math.radians((row - 3.5) * self.ZONE_DEG)
                dx = math.sin(av)
                dy = math.sin(ah)
                dz = -math.cos(av) * math.cos(ah)
                norm = math.sqrt(dx**2 + dy**2 + dz**2)
                self._zone_dirs.append((dx/norm, dy/norm, dz/norm))

    def process(self, readings, drone_pos, imu_R, ground_baseline=None):
        """
        Process 64 ToF readings and return list of (wx, wy, height) obstacle points.
        """
        if len(readings) != 64:
            return []
        if ground_baseline is None:
            ground_baseline = drone_pos[2]

        obstacle_pts = []
        readings_arr = np.array(readings)

        for i, (dx, dy, dz) in enumerate(self._zone_dirs):
            dist = readings_arr[i]
            if dist <= 0 or dist >= ground_baseline:
                continue
            row = i // self.ZONES
            col = i  % self.ZONES
            av  = math.radians((row - 3.5) * self.ZONE_DEG)
            ah  = math.radians((col - 3.5) * self.ZONE_DEG)
            cos_angle      = math.cos(av) * math.cos(ah)
            vertical_dist  = dist * cos_angle
            obstacle_height = drone_pos[2] - vertical_dist
            if obstacle_height < self.MIN_HEIGHT:
                continue
            d_body  = np.array([dx, dy, dz])
            d_world = imu_R @ d_body
            if d_world[2] >= -1e-6:
                continue
            t  = -(drone_pos[2] - obstacle_height) / d_world[2]
            wx = drone_pos[0] + t * d_world[0]
            wy = drone_pos[1] + t * d_world[1]
            obstacle_pts.append((wx, wy, obstacle_height))

        return obstacle_pts


class HybridMap:
    def __init__(self,
                 grid_resolution: float = 0.10,  # free space grid cell size (m)
                 width: float  = 12.0,
                 height: float = 8.0,
                 origin_x: float = -2.0,
                 origin_y: float = -2.0):

        # ── Free space grid ───────────────────────────────────────────────────
        self.resolution = grid_resolution
        self.origin_x   = origin_x
        self.origin_y   = origin_y
        self.cols = int(width  / grid_resolution)
        self.rows = int(height / grid_resolution)

        # -1=unknown, 0=free, 100=occupied
        self.grid       = np.full((self.rows, self.cols), -1, dtype=np.int8)

        # ── Obstacle point cloud ──────────────────────────────────────────────
        self._obstacle_pts = []   # list of [x, y, z] ToF obstacle points
        self._max_pts = 50000     # cap to avoid memory issues

    # ── Grid helpers ──────────────────────────────────────────────────────────

    def world_to_cell(self, x, y):
        col = int((x - self.origin_x) / self.resolution)
        row = int((y - self.origin_y) / self.resolution)
        if 0 <= col < self.cols and 0 <= row < self.rows:
            return col, row
        return None

    def cell_to_world(self, col, row):
        x = self.origin_x + (col + 0.5) * self.resolution
        y = self.origin_y + (row + 0.5) * self.resolution
        return x, y

    def add_obstacle_point(self, x, y, z):
        """
        Add obstacle point with spatial deduplication.
        Skips if a point already exists within MIN_SPACING radius.
        """
        MIN_SPACING = 0.05  # 5cm minimum distance between stored points

        # Check against recent points for efficiency
        if self._obstacle_pts:
            pts = np.array(self._obstacle_pts[-500:])  # check last 500 points
            dists = np.sqrt((pts[:,0]-x)**2 + (pts[:,1]-y)**2)
            if dists.min() < MIN_SPACING:
                return  # too close to existing point, skip

        self._obstacle_pts.append([float(x), float(y), float(z)])
        if len(self._obstacle_pts) > self._max_pts:
            self._obstacle_pts = self._obstacle_pts[-self._max_pts:]
        if len(self._obstacle_pts) > self._max_pts:
            self._obstacle_pts = self._obstacle_pts[-self._max_pts:]

        # Inflate: mark all cells within obstacle_radius as occupied
        # Sonar beam width at 2m range with 15deg cone = ~0.28m radius
        # Use 0.2m inflation radius to give obstacles realistic footprint
        inflate_r = 0.10   # meters — 1 cell radius = 2x2 cell footprint per hit
        r_cells   = max(1, int(inflate_r / self.resolution))
        cell = self.world_to_cell(x, y)
        if not cell:
            return
        cc, rc = cell
        for dr in range(-r_cells, r_cells + 1):
            for dc in range(-r_cells, r_cells + 1):
                if dr*dr + dc*dc <= r_cells*r_cells:
                    nr, nc = rc+dr, cc+dc
                    if 0 <= nr < self.rows and 0 <= nc < self.cols:
                        self.grid[nr, nc] = 100

    # ── Serialization ─────────────────────────────────────────────────────────

    def to_dict(self):
        # Mark all unknown cells as free before returning
        # (gaps between scan strips — no obstacle detected = traversable)
        grid = self.grid.copy()
        grid[grid == -1] = 0
        # Ensure obstacle cells are marked
        for pt in self._obstacle_pts:
            cell = self.world_to_cell(pt[0], pt[1])
            if cell:
                grid[cell[1], cell[0]] = 100
        return {
            "grid":            grid.tolist(),
            "obstacle_points": self._obstacle_pts,
            "resolution":      self.resolution,
            "origin_x":        self.origin_x,
            "origin_y":        self.origin_y,
            "rows":            self.rows,
            "cols":            self.cols,
        }

    @classmethod
    def from_dict(cls, d):
        m = cls(
            grid_resolution = d["resolution"],
            origin_x        = d["origin_x"],
            origin_y        = d["origin_y"],
            width           = d["cols"] * d["resolution"],
            height          = d["rows"] * d["resolution"],
        )
        m.grid = np.array(d["grid"], dtype=np.int8)
        m._obstacle_pts = d.get("obstacle_points", [])
        return m

    # ── UGV query helpers ─────────────────────────────────────────────────────

    def get_obstacle_points_near(self, x, y, radius):
        """Return obstacle points within radius of (x, y) — for UGV avoidance."""
        pts = np.array(self._obstacle_pts) if self._obstacle_pts else np.zeros((0,3))
        if len(pts) == 0:
            return []
        dists = np.sqrt((pts[:,0]-x)**2 + (pts[:,1]-y)**2)
        return pts[dists < radius].tolist()

    def is_free(self, x, y):
        """Check if a world position is confirmed free."""
        cell = self.world_to_cell(x, y)
        if not cell:
            return False
        col, row = cell
        return self.grid[row, col] == 0

    def filter_isolated_points(self, min_neighbors=1, radius=0.6):
        """Remove isolated obstacle points with no neighbors within radius."""
        if len(self._obstacle_pts) < 2:
            return
        try:
            from sklearn.cluster import DBSCAN
            pts = np.array(self._obstacle_pts)
            clustering = DBSCAN(eps=radius, min_samples=min_neighbors+1).fit(pts[:,:2])
            keep = [self._obstacle_pts[i] for i, l in enumerate(clustering.labels_) if l != -1]
            removed = len(self._obstacle_pts) - len(keep)
            if removed > 0:
                print(f"[MAP] Filtered {removed} isolated points, {len(keep)} remaining")
            self._obstacle_pts = keep
        except ImportError:
            pass

    @property
    def obstacle_points(self):
        return self._obstacle_pts

    @property
    def num_obstacle_points(self):
        return len(self._obstacle_pts)



class MapperModule:
    def __init__(self):
        # Occupancy grid
        self._grid = HybridMap(
            grid_resolution = 0.25,
            width      = 12.0,
            height     = 8.0,
            origin_x   = -2.0,
            origin_y   = -2.0,
        )
        self._running = False
        self._thread  = threading.Thread(target=self._run, daemon=True, name="Mapper")
        self._prev_map_active = False
        self._frame_count = 0
        self._tof_array        = ToFArray()
        self._tof_ground_base  = None
        self._settling_frames   = 0      # frames remaining in settling window (no obstacle marking)
        self._prev_mission_item = None   # track mission item changes
        self._drone_path = []   # GPS positions recorded every frame
        self._grid_initialized = False   # True after first map_start — grid persists across bands

    def _mark_scan_area_free(self):
        """Mark all non-obstacle cells as free."""
        self._grid.grid[self._grid.grid != 100] = 0
        for pt in self._grid._obstacle_pts:
            cell = self._grid.world_to_cell(pt[0], pt[1])
            if cell:
                col, row = cell
                self._grid.grid[row, col] = 100
        print(f"[MAP] Free cells: {(self._grid.grid == 0).sum()}")
    def start(self):
        self._running = True
        threading.Thread(target=_run_telemetry_server, daemon=True).start()
        self._thread.start()
        print("[MAP] Module started")

    def stop(self):
        self._running = False

    def _decode_packet(self, packet: dict):
        pos          = packet.get("position", [0.0, 0.0, 0.0])
        yaw          = packet.get("yaw", 0.0)
        ts           = packet.get("timestamp", 0.0)
        map_active   = packet.get("map_active", False)
        mission_step = packet.get("mission_step", 0)
        mission_item = packet.get("mission_item", "idle")
        return pos, yaw, ts, map_active, mission_step, mission_item

    def _run(self):
        ws = None
        while self._running:
            try:
                if ws is None:
                    ws = websocket.WebSocket()
                    ws.connect(WEBOTS_TEL_URI)
                    ws.settimeout(2.0)
                    print(f"[MAP] Connected to Webots telemetry at {WEBOTS_TEL_URI}")

                raw_msg = ws.recv()
                if not raw_msg:
                    continue
                packet  = json.loads(raw_msg)

                gps_pos, yaw, ts, map_active, \
                mission_step, mission_item = self._decode_packet(packet)

                # ── Settling window ───────────────────────────────────────────
                if mission_item != self._prev_mission_item:
                    if mission_item in ("turn",):
                        self._settling_frames = 30
                    elif self._prev_mission_item in ("turn",):
                        self._settling_frames = 20
                    elif mission_item == "goto":
                        self._settling_frames = 5
                    self._prev_mission_item = mission_item
                if self._settling_frames > 0:
                    self._settling_frames -= 1
                _settling = self._settling_frames > 0

                # ── map_active transitions ───────────────────────────────────
                prev_active = self._prev_map_active
                if not map_active:
                    if prev_active:
                        drone_alt = gps_pos[2] if gps_pos else 999.0
                        is_final  = drone_alt < 0.3  # drone has landed → end of mission
                        label     = "Final map_stop" if is_final else "Paused (mid-mission)"
                        print(f"[MAP] {label} at step={mission_step}({mission_item}), alt={drone_alt:.2f}m")

                        if self._drone_path:
                            np.save("output/drone_path.npy", np.array(self._drone_path))
                            print(f"[MAP] Saved {len(self._drone_path)} drone path points")

                        self._grid.filter_isolated_points(min_neighbors=1, radius=0.6)
                        _state_set("occupancy_grid", self._grid.to_dict())
                        print(f"[MAP] {'Final' if is_final else 'Cumulative'} map: "
                              f"{self._grid.num_obstacle_points} obstacle pts, "
                              f"{(self._grid.grid == 0).sum()} free cells")

                        if is_final:
                            # Reset so next mission gets a clean grid
                            self._grid_initialized = False
                    self._prev_map_active = False
                    continue

                if not prev_active:
                    if not self._grid_initialized:
                        # First map_start ever — create a fresh grid
                        print(f"[MAP] Started (new grid) at step={mission_step}({mission_item})")
                        self._tof_ground_base = None
                        self._grid = HybridMap(
                            grid_resolution=0.10, width=12.0, height=8.0,
                            origin_x=-2.0, origin_y=-2.0,
                        )
                        _state_set("occupancy_grid", None)
                        self._grid_initialized = True
                    else:
                        # Continuation band — keep existing grid, just resume accumulating
                        print(f"[MAP] Resumed (continuing grid) at step={mission_step}({mission_item})")
                        self._tof_ground_base = None
                self._prev_map_active = True

                self._frame_count += 1
                self._drone_path.append(list(gps_pos))

                if self._frame_count % 50 == 0:
                    print(f"[MAP] frame={self._frame_count} step={mission_step}({mission_item}) "
                          f"map_active={map_active}")

                # ── Use GPS directly for pose ──────────────────────────────────
                gps_pos_arr = np.array(gps_pos)
                cy, sy = math.cos(yaw), math.sin(yaw)
                imu_R = np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]], dtype=np.float64)
                tof_readings  = packet.get("tof_array", [])

                t_B_C   = np.array([0.05, 0.0, -0.018])
                # ── VL53L5CX ToF array processing ─────────────────────────
                if (len(tof_readings) == 64 and
                            mission_item not in ("turn", "takeoff", "land") and
                            not _settling):

                        readings_arr = np.array(tof_readings)

                        # Update ground baseline from center zones
                        center_idxs = [3*8+3, 3*8+4, 4*8+3, 4*8+4]
                        center_readings = readings_arr[center_idxs]
                        center_valid = center_readings[center_readings > 0]
                        if len(center_valid) > 0:
                            center_mean = float(center_valid.mean())
                            if abs(center_mean - gps_pos[2]) < 0.1:
                                if self._tof_ground_base is None:
                                    self._tof_ground_base = center_mean
                                else:
                                    self._tof_ground_base = 0.98 * self._tof_ground_base + 0.02 * center_mean

                        tof_pts = self._tof_array.process(
                            tof_readings, gps_pos_arr, imu_R,
                            ground_baseline=self._tof_ground_base
                        )

                        # Mark all visible zones as free first
                        for i, dist in enumerate(tof_readings):
                            if dist <= 0:
                                continue
                            row_i = i // 8
                            col_i = i % 8
                            av = math.radians((row_i - 3.5) * (45.0 / 8))
                            ah = math.radians((col_i - 3.5) * (45.0 / 8))
                            cos_angle = math.cos(av) * math.cos(ah)
                            # Project to ground
                            t_dist = gps_pos[2] / cos_angle if cos_angle > 0.1 else dist
                            dx = t_dist * math.sin(ah)
                            dy = t_dist * math.sin(av)
                            wx_f = gps_pos[0] + imu_R[0,0]*dx + imu_R[0,1]*dy
                            wy_f = gps_pos[1] + imu_R[1,0]*dx + imu_R[1,1]*dy
                            cell = self._grid.world_to_cell(wx_f, wy_f)
                            if cell and self._grid.grid[cell[1], cell[0]] != 100:
                                self._grid.grid[cell[1], cell[0]] = 0

                        # Mark obstacles as occupied on top
                        for wx, wy, wh in tof_pts:
                            self._grid.add_obstacle_point(wx, wy, wh)

                        if tof_pts and self._frame_count % 25 == 0:
                            print(f"[MAP] ToF: {len(tof_pts)} pts "
                                  f"at ({tof_pts[0][0]:.2f},{tof_pts[0][1]:.2f}) "
                                  f"h={tof_pts[0][2]:.2f}m "
                                  f"total={self._grid.num_obstacle_points}")
                            # Update live obstacle points in state for ArUco snapping
                            _state_set("obstacle_points", list(self._grid._obstacle_pts))

                if self._frame_count % 30 == 0:
                        _state_set("occupancy_grid", self._grid.to_dict())

                if self._frame_count % 50 == 0:
                    print(f"[MAP] frame={self._frame_count} step={mission_step}({mission_item}) "
                          f"pos=[{gps_pos[0]:.2f},{gps_pos[1]:.2f},{gps_pos[2]:.2f}] "
                          f"obs={self._grid.num_obstacle_points}")

                # ── Preview ───────────────────────────────────────────────────

            except websocket.WebSocketTimeoutException:
                continue
            except (websocket.WebSocketException, ConnectionRefusedError, OSError) as e:
                print(f"[MAP] Webots telemetry error: {e} — retrying in 1s")
                ws = None
                time.sleep(1.0)
            except Exception as e:
                import traceback
                print(f"[MAP] Unexpected error: {e}")
                traceback.print_exc()
                ws = None
                time.sleep(1.0)

        print("[MAP] Stopped")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mapper — ToF Occupancy Grid Mapper")
    args = parser.parse_args()

    mapper = MapperModule()
    mapper.start()

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("[MAP] Shutting down...")
        mapper.stop()