"""
Map Visualizer
==============
Two visualization modes:

1. LIVE — 2D top-down map updating in real time during mission
   Shows: drone path, UGV path, SLAM map points, obstacles

2. REPLAY — 3D point cloud viewer after mission
   Shows: full map in Open3D interactive viewer

Usage:
  # Live during mission (run alongside orchestrator):
  python visualizer.py --mode live

  # After mission (load saved map):
  python visualizer.py --mode replay --map map_data.npz

Requires:
  pip install matplotlib numpy
  pip install open3d    # for 3D replay mode only

The live visualizer reads from SharedState via a simple
UDP socket so it can run in a separate process.
Orchestrator broadcasts state updates to port 9000.
"""

import os
import sys
import json
import time
import math
import socket
import argparse
import threading
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation
from collections import deque

# ── Config ───────────────────────────────────────────────────────────────────

STATE_UDP_PORT  = 9000          # orchestrator broadcasts state here
MAX_PATH_POINTS = 10000         # max drone/ugv path history
UPDATE_INTERVAL = 200           # ms between plot updates
import pathlib as _pl
_MAPPING_DIR = _pl.Path(__file__).parent
_OUTPUT_DIR  = _MAPPING_DIR / "output"
_OUTPUT_DIR.mkdir(exist_ok=True)
MAP_SAVE_PATH = str(_OUTPUT_DIR / "map_data.npz")

# ── Colors ───────────────────────────────────────────────────────────────────

COLOR_MAP_POINTS = "#4FC3F7"    # light blue — SLAM map points
COLOR_DRONE_PATH = "#FF7043"    # orange     — drone flight path (GPS)
COLOR_SLAM_PATH  = "#E91E63"    # magenta/pink — SLAM's own estimated pose
                                  # path, for comparing against GPS to
                                  # diagnose camera-to-body transform issues
COLOR_DRONE_POS  = "#F44336"    # red        — drone current position
COLOR_UGV_PATH   = "#66BB6A"    # green      — UGV path
COLOR_UGV_POS    = "#2E7D32"    # dark green — UGV current position
COLOR_WAYPOINTS  = "#FFC107"    # yellow     — safe waypoints
COLOR_BACKGROUND = "#1A1A2E"    # dark blue  — background
COLOR_GRID       = "#2A2A4E"    # slightly lighter — grid lines


# ══════════════════════════════════════════════════════════════════════════════
# Live state receiver
# ══════════════════════════════════════════════════════════════════════════════

class StateReceiver:
    """
    Receives state broadcasts from orchestrator via UDP.
    Runs in a background thread, stores latest state.
    """

    def __init__(self, port: int = STATE_UDP_PORT):
        self.port    = port
        self._state  = {}
        self._lock   = threading.Lock()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def get(self) -> dict:
        with self._lock:
            return dict(self._state)

    def _run(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind(("0.0.0.0", self.port))
        sock.settimeout(1.0)
        print(f"[VIZ] Listening for state on UDP:{self.port}")

        while True:
            try:
                data, _ = sock.recvfrom(65535)
                state = json.loads(data.decode("utf-8"))
                with self._lock:
                    self._state = state
            except socket.timeout:
                continue
            except Exception as e:
                print(f"[VIZ] Receive error: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# Live 2D top-down visualizer
# ══════════════════════════════════════════════════════════════════════════════

class LiveVisualizer:
    """
    Real-time 2D top-down map.
    Updates every 200ms from state broadcasts.
    """

    def __init__(self, receiver: StateReceiver):
        self.receiver    = receiver
        self.drone_path  = deque(maxlen=MAX_PATH_POINTS)
        self.ugv_path    = deque(maxlen=MAX_PATH_POINTS)
        self.map_points  = np.zeros((0, 3))
        self.waypoints   = []

        # Setup dark theme plot
        matplotlib.rcParams["figure.facecolor"]  = COLOR_BACKGROUND
        matplotlib.rcParams["axes.facecolor"]    = COLOR_BACKGROUND
        matplotlib.rcParams["axes.edgecolor"]    = "#FFFFFF"
        matplotlib.rcParams["text.color"]        = "#FFFFFF"
        matplotlib.rcParams["xtick.color"]       = "#FFFFFF"
        matplotlib.rcParams["ytick.color"]       = "#FFFFFF"
        matplotlib.rcParams["axes.labelcolor"]   = "#FFFFFF"
        matplotlib.rcParams["grid.color"]        = COLOR_GRID

        self.fig, self.axes = plt.subplots(1, 2, figsize=(14, 7))
        self.fig.suptitle("Mission Map — Live View", color="white", fontsize=14)

        # Left: top-down XY map
        self.ax_map = self.axes[0]
        self.ax_map.set_title("Top-Down Map (X-Y)", color="white")
        self.ax_map.set_xlabel("X (m)")
        self.ax_map.set_ylabel("Y (m)")
        self.ax_map.grid(True, alpha=0.3)
        self.ax_map.set_aspect("equal")

        # Right: altitude over time
        self.ax_alt = self.axes[1]
        self.ax_alt.set_title("Drone Altitude", color="white")
        self.ax_alt.set_xlabel("Time (s)")
        self.ax_alt.set_ylabel("Altitude (m)")
        self.ax_alt.grid(True, alpha=0.3)

        self.altitude_times  = deque(maxlen=500)
        self.altitude_values = deque(maxlen=500)
        self.start_time = time.time()

        # Legend
        legend_elements = [
            mpatches.Patch(color=COLOR_MAP_POINTS, label="SLAM map points"),
            mpatches.Patch(color=COLOR_DRONE_PATH, label="Drone path"),
            mpatches.Patch(color=COLOR_UGV_PATH,   label="UGV path"),
            mpatches.Patch(color=COLOR_WAYPOINTS,  label="Waypoints"),
        ]
        self.ax_map.legend(handles=legend_elements, loc="upper left",
                          facecolor=COLOR_BACKGROUND, labelcolor="white")

    def update(self, frame):
        state = self.receiver.get()
        if not state:
            return

        # ── Read state ────────────────────────────────────────────────────────
        drone_pos    = state.get("drone_position",   [0, 0, 0])
        ugv_pos      = state.get("ugv_position",     [0, 0, 0])
        slam_pts     = state.get("slam_map_points",  [])
        waypoints    = state.get("safe_waypoints",   [])
        slam_track   = state.get("slam_tracking",    False)
        drone_alt    = state.get("drone_altitude",   0.0)
        drone_status = state.get("drone_status",     "idle")
        ugv_status   = state.get("ugv_status",       "idle")
        # ugv_position is [x, y, theta] (confirmed from burger_controller.py) —
        # theta (index 2) is real heading data, shown instead of the old
        # invented "distance" field, which doesn't exist on the real
        # controller (there's no waypoint/distance-to-target concept
        # tracked in SharedState).
        ugv_heading  = ugv_pos[2] if len(ugv_pos) > 2 else 0.0

        # ── Update paths ──────────────────────────────────────────────────────
        self.drone_path.append([drone_pos[0], drone_pos[1]])
        self.ugv_path.append([ugv_pos[0], ugv_pos[1]])

        if slam_pts:
            pts = np.array(slam_pts)
            # Same unverified-shape caution as replay_3d() — slam.py's
            # get_tracked_mappoints() element shape was never empirically
            # confirmed. Only accept it if it's at least 2D with 2+ columns;
            # otherwise keep whatever map_points we already had rather
            # than crashing on pts[:, 1] below.
            if pts.ndim == 2 and pts.shape[1] >= 2:
                self.map_points = pts

        self.waypoints = waypoints

        elapsed = time.time() - self.start_time
        self.altitude_times.append(elapsed)
        self.altitude_values.append(drone_alt)

        # ── Redraw map ────────────────────────────────────────────────────────
        self.ax_map.cla()
        self.ax_map.set_facecolor(COLOR_BACKGROUND)
        self.ax_map.set_title("Top-Down Map (X-Y)", color="white")
        self.ax_map.set_xlabel("X (m)")
        self.ax_map.set_ylabel("Y (m)")
        self.ax_map.grid(True, alpha=0.3)
        self.ax_map.set_aspect("equal")

        # SLAM map points (top-down = X-Y plane)
        if len(self.map_points) > 0:
            self.ax_map.scatter(
                self.map_points[:, 0],
                self.map_points[:, 1] if self.map_points.shape[1] > 1 else np.zeros(len(self.map_points)),
                s=1, c=COLOR_MAP_POINTS, alpha=0.5, label="Map points"
            )

        # Drone path
        if len(self.drone_path) > 1:
            path = np.array(self.drone_path)
            self.ax_map.plot(path[:, 0], path[:, 1],
                           color=COLOR_DRONE_PATH, linewidth=1.5, alpha=0.8)

        # Drone current position
        self.ax_map.scatter(drone_pos[0], drone_pos[1],
                          c=COLOR_DRONE_POS, s=80, zorder=5,
                          marker="^", label="Drone")
        self.ax_map.annotate(
            f"Drone\n{drone_status}\nalt={drone_alt:.2f}m",
            (drone_pos[0], drone_pos[1]),
            textcoords="offset points", xytext=(8, 8),
            color="white", fontsize=7
        )

        # UGV path
        if len(self.ugv_path) > 1:
            path = np.array(self.ugv_path)
            self.ax_map.plot(path[:, 0], path[:, 1],
                           color=COLOR_UGV_PATH, linewidth=1.5, alpha=0.8)

        # UGV current position
        self.ax_map.scatter(ugv_pos[0], ugv_pos[1],
                          c=COLOR_UGV_POS, s=80, zorder=5,
                          marker="s", label="UGV")
        self.ax_map.annotate(
            f"UGV\n{ugv_status}\nheading={math.degrees(ugv_heading):.0f}°",
            (ugv_pos[0], ugv_pos[1]),
            textcoords="offset points", xytext=(8, -20),
            color="white", fontsize=7
        )

        # Safe waypoints
        for wp in self.waypoints:
            self.ax_map.scatter(wp[0], wp[1],
                              c=COLOR_WAYPOINTS, s=60, zorder=4,
                              marker="*")

        # SLAM tracking indicator
        tracking_color = "#4CAF50" if slam_track else "#F44336"
        tracking_text  = "SLAM: TRACKING" if slam_track else "SLAM: LOST"
        self.ax_map.text(0.02, 0.98, tracking_text,
                        transform=self.ax_map.transAxes,
                        color=tracking_color, fontsize=9,
                        verticalalignment="top",
                        bbox=dict(boxstyle="round", facecolor=COLOR_BACKGROUND,
                                 edgecolor=tracking_color, alpha=0.8))

        # ── Redraw altitude plot ───────────────────────────────────────────────
        self.ax_alt.cla()
        self.ax_alt.set_facecolor(COLOR_BACKGROUND)
        self.ax_alt.set_title("Drone Altitude", color="white")
        self.ax_alt.set_xlabel("Time (s)")
        self.ax_alt.set_ylabel("Altitude (m)")
        self.ax_alt.grid(True, alpha=0.3)

        if len(self.altitude_times) > 1:
            self.ax_alt.plot(
                list(self.altitude_times),
                list(self.altitude_values),
                color=COLOR_DRONE_PATH, linewidth=1.5
            )
            self.ax_alt.axhline(y=1.0, color="#FFC107",
                               linestyle="--", alpha=0.5, label="Target 1m")
            self.ax_alt.legend(facecolor=COLOR_BACKGROUND, labelcolor="white")

        self.fig.tight_layout()

    def run(self):
        ani = FuncAnimation(
            self.fig, self.update,
            interval=UPDATE_INTERVAL, cache_frame_data=False
        )
        plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# 3D point cloud replay
# ══════════════════════════════════════════════════════════════════════════════

def replay_3d(map_path: str):
    """
    Load saved map and display as interactive 3D point cloud using Open3D.
    """
    try:
        import open3d as o3d
    except ImportError:
        print("[VIZ] Open3D not installed — pip install open3d")
        return

    loaded = _load_map_data(map_path)
    if loaded is None:
        return
    map_points, drone_path, ugv_path, slam_path = loaded

    geometries = []

    # SLAM map points — blue
    if len(map_points) > 0:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(map_points[:, :3])
        pcd.paint_uniform_color([0.31, 0.76, 0.97])   # light blue
        geometries.append(pcd)

    # Drone path — orange line
    if len(drone_path) > 1:
        lines = [[i, i+1] for i in range(len(drone_path)-1)]
        ls = o3d.geometry.LineSet()
        ls.points = o3d.utility.Vector3dVector(drone_path[:, :3])
        ls.lines  = o3d.utility.Vector2iVector(lines)
        ls.paint_uniform_color([1.0, 0.44, 0.26])   # orange
        geometries.append(ls)

    # UGV path — green line (at Z=0)
    if len(ugv_path) > 1:
        ugv_3d = np.hstack([ugv_path[:, :2], np.zeros((len(ugv_path), 1))])
        lines  = [[i, i+1] for i in range(len(ugv_3d)-1)]
        ls = o3d.geometry.LineSet()
        ls.points = o3d.utility.Vector3dVector(ugv_3d)
        ls.lines  = o3d.utility.Vector2iVector(lines)
        ls.paint_uniform_color([0.4, 0.73, 0.41])   # green
        geometries.append(ls)

    # SLAM's own pose path — magenta/pink line. Compare this against the
    # orange GPS drone path: if GPS looks correct but this diverges
    # (different scale, offset, or shape), that points at IMU.T_b_c1 in
    # camera_config.yaml rather than a general drift/scale problem.
    # Split into contiguous valid (non-NaN) segments since LineSet can't
    # render through a gap the way matplotlib's NaN-skipping plot can —
    # connecting a line straight through a lost-tracking gap would
    # visually fabricate motion that was never actually tracked.
    if len(slam_path) > 1:
        valid_mask = ~np.isnan(slam_path[:, 0])
        # Find contiguous runs of valid samples
        segment_start = None
        for i in range(len(valid_mask) + 1):
            is_valid = i < len(valid_mask) and valid_mask[i]
            if is_valid and segment_start is None:
                segment_start = i
            elif not is_valid and segment_start is not None:
                segment = slam_path[segment_start:i, :3]
                if len(segment) > 1:
                    lines = [[j, j+1] for j in range(len(segment)-1)]
                    ls = o3d.geometry.LineSet()
                    ls.points = o3d.utility.Vector3dVector(segment)
                    ls.lines  = o3d.utility.Vector2iVector(lines)
                    ls.paint_uniform_color([0.91, 0.12, 0.39])   # magenta/pink
                    geometries.append(ls)
                segment_start = None
        geometries.append(ls)

    # Coordinate frame at origin
    geometries.append(
        o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)
    )

    print("[VIZ] Opening 3D viewer — use mouse to rotate/zoom")
    o3d.visualization.draw_geometries(
        geometries,
        window_name="SLAM Map — DJI Mini 3 Pro",
        width=1280,
        height=720
    )


def _load_map_data(map_path: str):
    """
    Shared loading logic for both replay_3d() (Open3D) and
    replay_3d_matplotlib() (no extra dependency) — same defensive shape
    checking either way, so neither path crashes on an unexpected
    get_tracked_mappoints() element shape.

    Returns (map_points, drone_path, ugv_path, slam_path) as numpy
    arrays, or None if the file doesn't exist. slam_path will be an
    empty (0, 3) array for .npz files saved before this field was
    added — older saved maps still load fine, just without a SLAM
    trajectory to compare.
    """
    if not os.path.exists(map_path):
        print(f"[VIZ] Map file not found: {map_path}")
        return None

    print(f"[VIZ] Loading map from {map_path}...")
    data = np.load(map_path, allow_pickle=True)

    map_points  = data["map_points"]   if "map_points"  in data else np.zeros((0, 3))
    drone_path  = data["drone_path"]   if "drone_path"  in data else np.zeros((0, 3))
    ugv_path    = data["ugv_path"]     if "ugv_path"    in data else np.zeros((0, 2))
    slam_path   = data["slam_path"]    if "slam_path"   in data else np.zeros((0, 3))

    # Fallback: load drone path from vio.py's direct save if npz path is empty
    if len(drone_path) == 0:
        import os
        drone_path_file = os.path.join(os.path.dirname(map_path), "mapping/output/drone_path.npy")
        if os.path.exists(drone_path_file):
            drone_path = np.load(drone_path_file)
            print(f"[VIZ] Loaded drone path from drone_path.npy: {len(drone_path)} points")

    # Defensive shape check — slam.py's get_tracked_mappoints() element
    # shape was never empirically confirmed (see slam.py's own notes on
    # this). If it's not a clean (N, 3+) numeric array, indexing
    # map_points[:, :3] below would raise a confusing IndexError/
    # TypeError. Catch it here with an actionable message instead.
    if map_points.size > 0:
        if map_points.ndim != 2 or map_points.shape[1] < 3:
            print(f"[VIZ] WARNING: map_points has unexpected shape "
                  f"{map_points.shape} (expected (N, 3+)) — skipping map "
                  f"points. This likely means slam.py's get_tracked_mappoints() "
                  f"returns elements in a different shape than assumed; "
                  f"inspect a saved map_data.npz directly to check.")
            map_points = np.zeros((0, 3))

    print(f"[VIZ] Map points: {len(map_points)}")
    print(f"[VIZ] Drone path: {len(drone_path)} points")
    print(f"[VIZ] UGV path:   {len(ugv_path)} points")
    if len(slam_path):
        valid = int(np.sum(~np.isnan(slam_path[:, 0])))
        print(f"[VIZ] SLAM path:  {len(slam_path)} points "
              f"({valid} valid, {len(slam_path) - valid} lost-tracking gaps)")
    else:
        print("[VIZ] SLAM path:  not present in this file "
              "(saved before slam_path tracking was added, or no SLAM "
              "telemetry was ever received)")

    # ── SLAM scale normalization ──────────────────────────────────────────────
    # Pure monocular SLAM has no metric scale reference — it produces a
    # geometrically correct trajectory at an arbitrary internal scale.
    # Without IMU, the scale varies run to run (typically 3-10x compression
    # relative to GPS ground truth). Normalize SLAM path and map points to
    # match GPS scale and origin so comparisons are meaningful.
    #
    # Method: compute XY bounding-box diagonal for both GPS drone path and
    # SLAM path, use their ratio as the scale factor, then translate SLAM's
    # origin to the GPS origin. Z is scaled but not translated — the vertical
    # offset between SLAM frame and world frame is still dominated by the
    # unverified IMU.T_b_c1 rotation and is left as-is for diagnosis.
    # Show raw SLAM data without normalization — alignment only works
    # reliably when SLAM tracked continuously without reinitializing.
    # Print the scale factor as diagnostic info only.
    if len(slam_path) > 1 and len(drone_path) > 1:
        valid_mask = ~np.isnan(slam_path[:, 0])
        valid_slam = slam_path[valid_mask]
        if len(valid_slam) > 1:
            slam_ext = np.linalg.norm(valid_slam[:,:2].max(axis=0) - valid_slam[:,:2].min(axis=0))
            gps_ext  = np.linalg.norm(drone_path[:,:2].max(axis=0) - drone_path[:,:2].min(axis=0))
            if slam_ext > 0.01:
                print(f"[VIZ] SLAM scale relative to GPS: x{gps_ext/slam_ext:.1f} "                      f"(SLAM path shown at natural scale)")

    return map_points, drone_path, ugv_path, slam_path


def _normalize_slam_to_gps(slam_path, drone_path, map_points):
    """
    Scale and translate SLAM path/map points to match GPS drone path extent.
    Returns (normalized_slam_path, normalized_map_points).
    """
    # Need valid (non-NaN) slam samples and a real drone path to compute scale
    if len(slam_path) == 0 or len(drone_path) == 0:
        return slam_path, map_points

    valid_mask = ~np.isnan(slam_path[:, 0])
    valid_slam = slam_path[valid_mask]
    if len(valid_slam) < 2:
        return slam_path, map_points

    # XY diagonal extent — using XY only avoids Z contamination from
    # the camera tilt / T_b_c1 rotation errors which affect Z differently
    slam_xy_min = valid_slam[:, :2].min(axis=0)
    slam_xy_max = valid_slam[:, :2].max(axis=0)
    slam_extent = np.linalg.norm(slam_xy_max - slam_xy_min)

    gps_xy_min  = drone_path[:, :2].min(axis=0)
    gps_xy_max  = drone_path[:, :2].max(axis=0)
    gps_extent  = np.linalg.norm(gps_xy_max - gps_xy_min)

    if slam_extent < 0.01:   # degenerate — SLAM barely moved
        print("[VIZ] SLAM normalization skipped: SLAM path extent too small")
        return slam_path, map_points

    scale = gps_extent / slam_extent
    print(f"[VIZ] SLAM scale normalization: {slam_extent:.3f}m → {gps_extent:.3f}m "
          f"(×{scale:.2f})")

    # ── Rotation alignment using start→end vector ─────────────────────────────
    # PCA-based alignment fails for lawnmower patterns (roughly equal variance
    # in X and Y). Instead align using the vector from path start to path end,
    # which is reliable for a mission that starts and ends at origin.
    slam_start = valid_slam[0, :2]
    slam_end   = valid_slam[-1, :2]
    slam_vec   = slam_end - slam_start

    gps_start  = drone_path[0, :2]
    gps_end    = drone_path[-1, :2]
    gps_vec    = gps_end - gps_start

    slam_angle = np.arctan2(slam_vec[1], slam_vec[0])
    gps_angle  = np.arctan2(gps_vec[1], gps_vec[0])
    rot_angle  = gps_angle - slam_angle
    print(f"[VIZ] SLAM rotation alignment: start→end "
          f"SLAM={np.degrees(slam_angle):.1f}° GPS={np.degrees(gps_angle):.1f}° "
          f"(rotate {np.degrees(rot_angle):.1f}°)")

    cos_r, sin_r = np.cos(rot_angle), np.sin(rot_angle)

    # Apply scale + rotation + translation (preserve NaN rows)
    slam_origin = valid_slam[:, :2].mean(axis=0)
    gps_origin  = drone_path[:, :2].mean(axis=0)

    normalized = slam_path.copy()
    scaled_xy  = (valid_slam[:, :2] - slam_origin) * scale
    rotated_xy = np.column_stack([
        scaled_xy[:, 0] * cos_r - scaled_xy[:, 1] * sin_r,
        scaled_xy[:, 0] * sin_r + scaled_xy[:, 1] * cos_r,
    ])
    normalized[valid_mask, 0] = rotated_xy[:, 0] + gps_origin[0]
    normalized[valid_mask, 1] = rotated_xy[:, 1] + gps_origin[1]
    normalized[valid_mask, 2] = slam_path[valid_mask, 2]

    if len(map_points) > 0:
        mp = map_points.copy()
        mp_centered = (map_points[:, :2] - slam_origin) * scale
        mp_rotated  = np.column_stack([
            mp_centered[:, 0] * cos_r - mp_centered[:, 1] * sin_r,
            mp_centered[:, 0] * sin_r + mp_centered[:, 1] * cos_r,
        ])
        mp[:, 0] = mp_rotated[:, 0] + gps_origin[0]
        mp[:, 1] = mp_rotated[:, 1] + gps_origin[1]
        mp[:, 2] = map_points[:, 2]
        map_points = mp

    return normalized, map_points



def replay_3d_matplotlib(map_path: str):
    """
    Load saved map and display as an interactive 3D scatter/line plot
    using matplotlib instead of Open3D.

    Use this when Open3D isn't installed/available for your Python
    version — as of this writing, Open3D has no published wheel for
    Python 3.13/3.14 on any platform (pip install open3d fails with
    "No matching distribution found" on those versions; see
    https://github.com/isl-org/Open3D/issues/7427). matplotlib's 3D
    support is far less polished (no smooth orbit/zoom navigation,
    click-and-drag rotation is comparatively janky, no real-time
    rendering of large point clouds) but needs no extra dependency
    beyond what's already required for the live 2D view.
    """
    import matplotlib.pyplot as plt  # local import: only needed for replay
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 — registers 3D projection

    loaded = _load_map_data(map_path)
    if loaded is None:
        return
    map_points, drone_path, ugv_path, slam_path = loaded

    fig = plt.figure(figsize=(12, 9))
    fig.suptitle("SLAM Map — DJI Mini 3 Pro (matplotlib fallback viewer)",
                  color="white", fontsize=13)
    fig.patch.set_facecolor(COLOR_BACKGROUND)

    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(COLOR_BACKGROUND)

    # SLAM map points — light blue, small markers (sparse point cloud,
    # not meant to look dense/solid)
    if len(map_points) > 0:
        ax.scatter(
            map_points[:, 0], map_points[:, 1], map_points[:, 2],
            s=2, c=COLOR_MAP_POINTS, alpha=0.6, label=f"Map points ({len(map_points)})"
        )

    # Drone path — orange line (GPS ground truth)
    if len(drone_path) > 1:
        ax.plot(
            drone_path[:, 0], drone_path[:, 1], drone_path[:, 2],
            color=COLOR_DRONE_PATH, linewidth=1.5, label="Drone path (GPS)"
        )

    # SLAM's own pose path — magenta/pink line. Compare against the
    # orange GPS path above: if GPS looks correct but this diverges
    # (different scale, offset, or shape), that points at IMU.T_b_c1 in
    # camera_config.yaml rather than a general drift/scale problem.
    # NaN rows (recorded when tracking was lost) naturally break the
    # line here — matplotlib skips NaN segments on its own, no special
    # handling needed (unlike Open3D's LineSet in replay_3d()).
    if len(slam_path) > 1:
        ax.plot(
            slam_path[:, 0], slam_path[:, 1], slam_path[:, 2],
            color=COLOR_SLAM_PATH, linewidth=1.5, linestyle="--",
            label="SLAM pose path"
        )

    # UGV path — green line, drawn at Z=0 (UGV has no altitude — same
    # convention as replay_3d()'s Open3D version)
    if len(ugv_path) > 1:
        ugv_z = np.zeros(len(ugv_path))
        ax.plot(
            ugv_path[:, 0], ugv_path[:, 1], ugv_z,
            color=COLOR_UGV_PATH, linewidth=1.5, label="UGV path"
        )

    ax.set_xlabel("X (m)", color="white")
    ax.set_ylabel("Y (m)", color="white")
    ax.set_zlabel("Z (m)", color="white")
    ax.tick_params(colors="white")
    ax.legend(facecolor=COLOR_BACKGROUND, labelcolor="white", loc="upper left")

    print("[VIZ] Opening matplotlib 3D viewer — click and drag to rotate, "
          "scroll to zoom (less smooth than Open3D, but functional)")
    plt.tight_layout()
    plt.show()

    # ── Occupancy grid top-down view ──────────────────────────────────────────
    try:
        npz = np.load(map_path, allow_pickle=True)
        if "occupancy_grid" in npz.files:
            grid_dict = npz["occupancy_grid"].item()
            ugv_det = npz["ugv_detected"].tolist() if "ugv_detected" in npz.files else None
            tgt_det = npz["target_detected"].tolist() if "target_detected" in npz.files else None
            wps     = npz["ugv_waypoints"] if "ugv_waypoints" in npz.files else None
            if grid_dict:
                _plot_occupancy_grid(grid_dict, drone_path, ugv_path,
                                     ugv_det if ugv_det and len(ugv_det) >= 2 else None,
                                     tgt_det if tgt_det and len(tgt_det) >= 2 else None,
                                     ugv_waypoints=wps)
    except Exception as e:
        print(f"[VIZ] Could not load occupancy grid: {e}")


def _plot_occupancy_grid(grid_dict: dict, drone_path: np.ndarray,
                          ugv_path: np.ndarray,
                          ugv_detected=None, target_detected=None,
                          ugv_waypoints=None):
    """
    Plot hybrid map: 2D free space grid + 3D obstacle point cloud.

    ugv_waypoints: (M, 2) planned RRT* waypoints in world frame, drawn as
    numbered yellow stars joined by a dashed line — the planned route, as
    opposed to ugv_path which is where the UGV actually went. Comparing the
    two is how you see whether the UGV followed the plan or veered off.
    """
    import matplotlib.pyplot as plt
    import math

    grid    = np.array(grid_dict["grid"], dtype=np.int8)
    res     = grid_dict["resolution"]
    ox      = grid_dict["origin_x"]
    oy      = grid_dict["origin_y"]
    rows, cols = grid.shape
    obs_pts = grid_dict.get("obstacle_points", [])

    rgb = np.zeros((rows, cols, 3), dtype=np.float32)
    rgb[grid == -1] = [0.2, 0.2, 0.2]
    rgb[grid ==  0] = [0.8, 0.8, 0.8]
    rgb[grid == 100] = [0.9, 0.2, 0.2]

    fig = plt.figure(figsize=(16, 7))
    fig.patch.set_facecolor("#0d1117")

    # ── Left: 2D grid ─────────────────────────────────────────────────────────
    ax = fig.add_subplot(1, 2, 1)
    ax.set_facecolor("#0d1117")
    extent = [ox, ox+cols*res, oy, oy+rows*res]
    ax.imshow(rgb, origin="lower", extent=extent, aspect="equal")

    if len(drone_path) > 1:
        ax.plot(drone_path[:,0], drone_path[:,1],
                color="orange", linewidth=1.5, label="Drone path (GPS)", zorder=3)

    # ── Planned waypoints (RRT*) — dashed yellow route with numbered stars ───
    # Drawn before the driven path so the actual trajectory sits on top.
    if ugv_waypoints is not None and len(ugv_waypoints) > 0:
        wps = np.array(ugv_waypoints, dtype=float)
        # Start the planned route at the UGV's detected position so the first
        # leg is visible — waypoints alone omit where the UGV set off from.
        if ugv_detected is not None and len(ugv_detected) >= 2:
            route = np.vstack([[ugv_detected[0], ugv_detected[1]], wps[:, :2]])
        else:
            route = wps[:, :2]
        ax.plot(route[:, 0], route[:, 1],
                color="#FFC107", linewidth=2.0, linestyle="--",
                alpha=0.9, zorder=5,
                label=f"Planned route ({len(wps)} wp)")
        ax.scatter(wps[:, 0], wps[:, 1],
                   c="#FFC107", s=180, marker="*", zorder=7,
                   edgecolors="black", linewidths=0.6)
        for i, (wx, wy) in enumerate(wps[:, :2]):
            ax.annotate(f"W{i+1} ({wx:.2f},{wy:.2f})", (wx, wy),
                        textcoords="offset points", xytext=(10, -16),
                        color="#FFC107", fontsize=7, fontweight="bold",
                        zorder=9,
                        bbox=dict(boxstyle="round,pad=0.25",
                                  facecolor="#0d1117", edgecolor="#FFC107",
                                  alpha=0.85, linewidth=0.5))

    # ── Driven path — where the UGV actually went ────────────────────────────
    if len(ugv_path) > 1:
        ax.plot(ugv_path[:,0], ugv_path[:,1],
                color="lime", linewidth=2.0, zorder=6,
                label=f"UGV driven path ({len(ugv_path)} pts)")
        # Mark where it started and where it ended up — if the UGV crashed
        # into a wall, the end marker is sitting on the obstacle it hit.
        ax.scatter(ugv_path[0,0], ugv_path[0,1],
                   c="lime", s=90, marker="o", zorder=7,
                   edgecolors="black", linewidths=0.6, label="UGV start")
        ax.scatter(ugv_path[-1,0], ugv_path[-1,1],
                   c="magenta", s=200, marker="X", zorder=8,
                   edgecolors="white", linewidths=1.0,
                   label=f"UGV end ({ugv_path[-1,0]:.2f},{ugv_path[-1,1]:.2f})")
        ax.annotate(f"STOPPED HERE\n({ugv_path[-1,0]:.2f},{ugv_path[-1,1]:.2f})",
                    (ugv_path[-1,0], ugv_path[-1,1]),
                    textcoords="offset points", xytext=(12, 8),
                    color="magenta", fontsize=7, fontweight="bold", zorder=9,
                    bbox=dict(boxstyle="round,pad=0.25",
                              facecolor="#0d1117", edgecolor="magenta",
                              alpha=0.85, linewidth=0.5))
    elif len(ugv_path) == 1:
        ax.scatter(ugv_path[0,0], ugv_path[0,1],
                   c="magenta", s=160, marker="X", zorder=8,
                   edgecolors="black", linewidths=0.8,
                   label="UGV (never moved)")

    # ArUco detected positions
    if ugv_detected is not None and len(ugv_detected) >= 2:
        ax.scatter(ugv_detected[0], ugv_detected[1],
                   c="blue", s=150, zorder=6, marker="o",
                   label=f"UGV detected ({ugv_detected[0]:.2f},{ugv_detected[1]:.2f})")
        hdg = f" {ugv_detected[2]:.0f}°" if len(ugv_detected) > 2 else ""
        ax.annotate(f"UGV{hdg}", (ugv_detected[0], ugv_detected[1]),
                    textcoords="offset points", xytext=(8, 5),
                    color="blue", fontsize=8, fontweight="bold")
    if target_detected is not None and len(target_detected) >= 2:
        ax.scatter(target_detected[0], target_detected[1],
                   c="red", s=200, zorder=6, marker="*",
                   label=f"Target ({target_detected[0]:.2f},{target_detected[1]:.2f})")
        hdg = f" {target_detected[2]:.0f}°" if len(target_detected) > 2 else ""
        ax.annotate(f"Target{hdg}", (target_detected[0], target_detected[1]),
                    textcoords="offset points", xytext=(8, 5),
                    color="red", fontsize=8, fontweight="bold")
    if obs_pts:
        pts = np.array(obs_pts)
        ax.scatter(pts[:,0], pts[:,1], c="cyan", s=15, zorder=4,
                   label=f"Obstacle pts ({len(pts)})", alpha=0.7)

        # ── PCA cluster analysis — find orientation of each obstacle cluster ──
        from sklearn.cluster import DBSCAN
        try:
            clustering = DBSCAN(eps=0.3, min_samples=3).fit(pts[:,:2])
            labels = clustering.labels_
            unique_labels = set(labels) - {-1}
            for label in unique_labels:
                cluster = pts[labels == label, :2]
                if len(cluster) < 4:
                    continue
                center = cluster.mean(axis=0)
                cov = np.cov((cluster - center).T)
                if cov.ndim < 2:
                    continue
                eigenvalues, eigenvectors = np.linalg.eigh(cov)
                # Principal component = orientation direction
                direction = eigenvectors[:, -1]
                length = min(np.sqrt(eigenvalues[-1]) * 2, 1.0)
                # Draw orientation arrow
                ax.annotate("",
                    xy=(center[0] + direction[0]*length, center[1] + direction[1]*length),
                    xytext=(center[0] - direction[0]*length, center[1] - direction[1]*length),
                    arrowprops=dict(arrowstyle="<->", color="yellow", lw=1.5),
                    zorder=5)
                angle_deg = np.degrees(np.arctan2(direction[1], direction[0]))
                ax.text(center[0], center[1]+0.15, f"{angle_deg:.0f}°",
                        color="yellow", fontsize=7, ha="center", zorder=6)
        except Exception:
            pass  # sklearn not available or clustering failed

    ax.set_xlabel("X (m)", color="white")
    ax.set_ylabel("Y (m)", color="white")
    ax.set_title("Free Space Grid + Obstacle Points", color="white")
    ax.tick_params(colors="white")
    ax.legend(facecolor="#0d1117", labelcolor="white", loc="upper left", fontsize=8)

    free_pct = (grid == 0).sum() / grid.size * 100
    occ_pct  = (grid == 100).sum() / grid.size * 100
    ax.text(0.02, 0.02,
            f"Free: {free_pct:.1f}%  Occupied: {occ_pct:.1f}%  Points: {len(obs_pts)}",
            transform=ax.transAxes, color="white", fontsize=8, verticalalignment="bottom")

    for x in np.arange(math.ceil(ox), ox+cols*res, 1.0):
        ax.axvline(x, color="white", alpha=0.1, linewidth=0.5)
    for y in np.arange(math.ceil(oy), oy+rows*res, 1.0):
        ax.axhline(y, color="white", alpha=0.1, linewidth=0.5)

    # ── Right: 3D point cloud ──────────────────────────────────────────────────
    ax3 = fig.add_subplot(1, 2, 2, projection="3d")
    ax3.set_facecolor("#0d1117")

    if obs_pts:
        pts = np.array(obs_pts)
        sc = ax3.scatter(pts[:,0], pts[:,1], pts[:,2],
                         c=pts[:,2], cmap="plasma", s=40, alpha=0.9)
        plt.colorbar(sc, ax=ax3, label="Height (m)", shrink=0.6)
    if len(drone_path) > 1:
        ax3.plot(drone_path[:,0], drone_path[:,1], drone_path[:,2],
                 color="orange", linewidth=1.0, alpha=0.5, label="Drone")

    ax3.set_xlabel("X (m)", color="white")
    ax3.set_ylabel("Y (m)", color="white")
    ax3.set_zlabel("Height (m)", color="white")
    ax3.set_title("3D Obstacle Point Cloud", color="white")
    ax3.tick_params(colors="white")
    ax3.xaxis.pane.fill = False
    ax3.yaxis.pane.fill = False
    ax3.zaxis.pane.fill = False

    print(f"[VIZ] Hybrid map: {len(obs_pts)} obstacle points, {(grid==0).sum()} free cells")
    plt.tight_layout()
    plt.show()


def main():
    import os
    parser = argparse.ArgumentParser(description='Map Visualizer')
    parser.add_argument('--map', default=MAP_SAVE_PATH,
                        help='Path to saved map file')
    args = parser.parse_args()

    if not os.path.exists(args.map):
        print(f"[VIZ] Map file not found: {args.map}")
        print(f"[VIZ] Run a mission first to generate the map")
        return

    loaded = _load_map_data(args.map)
    if loaded is None:
        return

    import os
    map_points, drone_path, ugv_path, slam_path = loaded
    npz = np.load(args.map, allow_pickle=True)
    ugv_det = npz["ugv_detected"].tolist() if "ugv_detected" in npz.files else None
    tgt_det = npz["target_detected"].tolist() if "target_detected" in npz.files else None
    ugv_detected    = ugv_det if ugv_det and len(ugv_det) >= 2 else None
    target_detected = tgt_det if tgt_det and len(tgt_det) >= 2 else None
    ugv_waypoints   = npz["ugv_waypoints"] if "ugv_waypoints" in npz.files else None

    if ugv_waypoints is not None and len(ugv_waypoints):
        print(f"[VIZ] UGV waypoints: {len(ugv_waypoints)} planned")
        for i, w in enumerate(ugv_waypoints):
            print(f"[VIZ]   W{i+1}: ({w[0]:.2f}, {w[1]:.2f})")
    else:
        print("[VIZ] No UGV waypoints in map file")

    if "occupancy_grid" in npz.files:
        grid_dict = npz["occupancy_grid"].item()
        if grid_dict:
            _plot_occupancy_grid(grid_dict, drone_path, ugv_path,
                                 ugv_detected, target_detected,
                                 ugv_waypoints=ugv_waypoints)
        else:
            print("[VIZ] No occupancy grid in map file")
    else:
        print("[VIZ] No occupancy grid in map file")


class StateBroadcaster:
    """
    Receives state updates from orchestrator and saves map data.
    Also maintains path histories for the replay visualizer.
    """
    def __init__(self):
        self._drone_path_history = []
        self._ugv_path_history   = []
        self._slam_path_history  = []
        self._map_saved          = False
        self._mission_started    = False  # True only after orchestrator resets map

    def reset_for_mission(self):
        """Called by orchestrator at mission start — clears stale state."""
        self._map_saved       = False
        self._mission_started = True
        self._drone_path_history = []

    def broadcast(self, state):
        """Called by orchestrator run_broadcaster thread."""
        self.update(state)

    def update(self, state: dict):
        pos = state.get("drone_position")
        if pos and (abs(pos[0]) > 0.001 or abs(pos[1]) > 0.001 or abs(pos[2]) > 0.001):
            self._drone_path_history.append(pos[:3])
        elif len(self._drone_path_history) == 0 and hasattr(self, '_debug_count'):
            self._debug_count = getattr(self, '_debug_count', 0) + 1
            if self._debug_count % 50 == 1:
                print(f"[VIZ] broadcaster: drone_position={pos}")

        ugv = state.get("ugv_position")
        if ugv:
            self._ugv_path_history.append(ugv[:2] + [0.0])

        slam = state.get("slam_position")
        if slam:
            self._slam_path_history.append(slam)
        else:
            if self._slam_path_history:
                self._slam_path_history.append([float("nan")]*3)

    def save_map(self, state):
        import os
        occupancy_grid = state.get("occupancy_grid")

        # Get obstacle points from occupancy grid (replaces old slam_map_points)
        if occupancy_grid and occupancy_grid.get("obstacle_points"):
            obs_pts = occupancy_grid["obstacle_points"]
            map_points = np.array(obs_pts) if obs_pts else np.zeros((0,3))
        else:
            map_points = np.zeros((0, 3))

        # Load drone path saved by vio.py
        drone_path_file = os.path.join(os.path.dirname(MAP_SAVE_PATH), "drone_path.npy")
        if os.path.exists(drone_path_file):
            drone_path = np.load(drone_path_file)
        else:
            drone_path = np.array(self._drone_path_history or [])

        # Load UGV path saved by UGVAgent
        ugv_path_file = os.path.join(os.path.dirname(MAP_SAVE_PATH), "ugv_path.npy")
        if os.path.exists(ugv_path_file):
            ugv_path = np.load(ugv_path_file)
            print(f"[VIZ] Loaded UGV path: {len(ugv_path)} pts from {ugv_path_file}")
        else:
            ugv_path = np.array(self._ugv_path_history or [])
            print(f"[VIZ] No ugv_path.npy at {ugv_path_file} — "
                  f"using broadcaster history ({len(ugv_path)} pts)")
        slam_path = np.array(self._slam_path_history or [])

        # Planned UGV waypoints — from state if the orchestrator passed them,
        # else from the file UGVAgent writes.
        waypoints = state.get("safe_waypoints") or []
        if not len(waypoints):
            wp_file = os.path.join(os.path.dirname(MAP_SAVE_PATH), "ugv_waypoints.npy")
            if os.path.exists(wp_file):
                waypoints = np.load(wp_file)
                print(f"[VIZ] Loaded {len(waypoints)} waypoints from {wp_file}")
        waypoints = np.array(waypoints, dtype=float) if len(waypoints) \
                    else np.zeros((0, 2))

        print(f"[VIZ] Saving map -> {MAP_SAVE_PATH}")
        np.savez(
            MAP_SAVE_PATH,
            map_points     = map_points,
            drone_path     = drone_path,
            ugv_path       = ugv_path,
            ugv_waypoints  = waypoints,
            slam_path      = slam_path,
            occupancy_grid = occupancy_grid,
            ugv_detected   = np.array(state.get("ugv_detected") or []),
            target_detected = np.array(state.get("target_detected") or []),
        )
        print(f"[VIZ] Map saved: {len(map_points)} obstacle points, "
              f"{len(drone_path)} drone positions, "
              f"{len(ugv_path)} UGV path pts, "
              f"{len(waypoints)} waypoints, "
              f"grid={'yes' if occupancy_grid else 'no'}")

if __name__ == "__main__":
    main()