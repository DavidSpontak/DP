"""
aruco_detector.py — ArUco Marker Detection for Drone Camera
============================================================
Detects ArUco markers in drone camera frames and computes
their world positions using drone GPS + camera geometry.

Marker IDs:
    0 — UGV marker (on top of TurtleBot3)
    1 — Target area marker (on floor at inspection point)

Usage:
    detector = ArucoDetector(camera_height=2.0, fov_deg=45.0)
    result = detector.process_frame(bgra_bytes, width, height,
                                    drone_pos, drone_yaw)
    if result["ugv"]:
        ugv_world_x, ugv_world_y = result["ugv"]
    if result["target"]:
        target_world_x, target_world_y = result["target"]
"""

import math
import numpy as np
import cv2
import cv2.aruco as aruco


# ── Marker IDs ────────────────────────────────────────────────────────────────
MARKER_UGV    = 0   # ArUco marker on top of UGV
MARKER_TARGET = 1   # ArUco marker on target area floor

# ── Camera parameters (Webots DJI Mini 3 Pro camera) ─────────────────────────
CAMERA_FOV_DEG = 45.0
CAMERA_W       = 400
CAMERA_H       = 240
FX = FY        = CAMERA_W / (2 * math.tan(math.radians(CAMERA_FOV_DEG / 2)))
CX             = CAMERA_W / 2
CY             = CAMERA_H / 2

# ── Marker heights ────────────────────────────────────────────────────────────
UGV_HEIGHT     = 0.183   # ArUco marker height on TurtleBot3 Burger (m)
TARGET_HEIGHT  = 0.001   # target marker on floor
MARKER_SIZE    = 0.20    # physical marker size in meters (both markers)


class ArucoDetector:
    """Detects ArUco markers and computes world positions."""

    def __init__(self):
        self._dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
        self._params = aruco.DetectorParameters()
        self._params.minMarkerPerimeterRate = 0.02   # detect smaller markers
        self._params.adaptiveThreshWinSizeMin = 3
        self._params.adaptiveThreshWinSizeMax = 23
        self._detector = aruco.ArucoDetector(self._dict, self._params)

        # Camera matrix and distortion (no distortion in simulation)
        self._camera_matrix = np.array([
            [FX,  0, CX],
            [ 0, FY, CY],
            [ 0,  0,  1],
        ], dtype=np.float64)
        self._dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        self._detections   = {}
        self._best         = {}
        self._obstacle_pts = None
        self._locked       = set()   # marker IDs whose position is finalised
        print(f"[ArUco] Detector ready — watching for markers {MARKER_UGV} (UGV) "
              f"and {MARKER_TARGET} (target)")

    def process_frame(self, bgra_bytes: bytes, width: int, height: int,
                      drone_pos: list, drone_yaw: float,
                      drone_roll: float = 0.0, drone_pitch: float = 0.0) -> dict:
        bgra = np.frombuffer(bgra_bytes, dtype=np.uint8).reshape((height, width, 4))
        gray = cv2.cvtColor(bgra, cv2.COLOR_BGRA2GRAY)
        corners, ids, _ = self._detector.detectMarkers(gray)

        result = {"ugv": None, "target": None}
        snapped = None
        if ids is None:
            return result

        for i, marker_id in enumerate(ids.flatten()):
            if marker_id not in (MARKER_UGV, MARKER_TARGET):
                continue
            if marker_id in self._locked:
                continue   # already snapped — position is final

            corner  = corners[i][0]
            cx_px   = corner[:, 0].mean()
            cy_px   = corner[:, 1].mean()

            if drone_pos[2] < 0.1:
                continue

            if drone_pos[2] < 0.1:
                continue

            cos_yaw = math.cos(drone_yaw)
            sin_yaw = math.sin(drone_yaw)

            # Camera origin in world frame
            t_B_C = np.array([0.05, 0.0, -0.018])
            cam_x = drone_pos[0] + cos_yaw * t_B_C[0] - sin_yaw * t_B_C[1]
            cam_y = drone_pos[1] + sin_yaw * t_B_C[0] + cos_yaw * t_B_C[1]
            cam_z = drone_pos[2] + t_B_C[2]

            key = "ugv" if marker_id == MARKER_UGV else "target"

            # Direct projection — nadir camera
            ray_x = (cx_px - CX) / FX
            ray_y = (cy_px - CY) / FY
            marker_height = UGV_HEIGHT if marker_id == MARKER_UGV else TARGET_HEIGHT
            dz       = cam_z - marker_height
            dx_world = cos_yaw * ray_x - sin_yaw * ray_y
            dy_world = sin_yaw * ray_x + cos_yaw * ray_y
            world_x  = cam_x + dx_world * dz
            world_y  = cam_y + dy_world * dz

            # Compute marker heading from corner orientation
            # Corner 0 = top-left, Corner 1 = top-right in marker frame
            # Vector from corner 0 to corner 1 gives marker X axis in image
            c0 = corner[0]  # top-left
            c1 = corner[1]  # top-right
            dx_img = c1[0] - c0[0]
            dy_img = c1[1] - c0[1]
            # Angle in image frame
            marker_angle_img = math.atan2(dy_img, dx_img)
            # Rotate by drone yaw to get world heading
            marker_heading = marker_angle_img + drone_yaw
            marker_heading = math.atan2(math.sin(marker_heading),
                                        math.cos(marker_heading))  # normalize

            # For UGV marker — snap to nearest ToF obstacle cluster, then lock
            if marker_id == MARKER_UGV and self._obstacle_pts:
                snapped = self._snap_to_tof_cluster(world_x, world_y)
                if snapped:
                    world_x, world_y = snapped
                    self._locked.add(marker_id)
                    print(f"[ArUco] UGV snapped+LOCKED at ({world_x:.2f}, {world_y:.2f})")

            # Distance from image center for quality
            cx_offset = cx_px - CX
            cy_offset = cy_px - CY
            dist_from_center = math.sqrt(cx_offset**2 + cy_offset**2)

            if marker_id not in self._detections:
                self._detections[marker_id] = []
            self._detections[marker_id].append((world_x, world_y, dist_from_center, marker_heading))

            # Use single best reading — closest to image center = most accurate
            sorted_det = sorted(self._detections[marker_id], key=lambda r: r[2])
            best = sorted_det[0]
            if snapped:
                pos = (world_x, world_y)
            else:
                pos = (best[0], best[1])
            heading_deg = math.degrees(best[3]) if len(best) > 3 else 0.0

            self._best[marker_id] = pos
            result[key] = (pos[0], pos[1], heading_deg)
            print(f"[ArUco] Marker {marker_id} "
                  f"({'UGV' if marker_id == MARKER_UGV else 'target'}) "
                  f"at ({pos[0]:.2f}, {pos[1]:.2f}) "
                  f"heading={heading_deg:.1f}° "
                  f"[best of {len(self._detections[marker_id])}, "
                  f"dist={best[2]:.1f}px]")

        return result

    def _snap_to_tof_cluster(self, x: float, y: float,
                              search_radius: float = 0.4) -> tuple:
        """
        Find ToF obstacle cluster near (x,y) that matches UGV dimensions.
        Returns cluster centroid (x,y) or None if no match found.

        UGV characteristics:
        - Height: 0.15-0.22m (TurtleBot3 Burger)
        - Footprint: ~0.3x0.3m
        """
        if not self._obstacle_pts:
            return None

        pts = np.array(self._obstacle_pts)  # shape (N, 3): x, y, height

        # Find points near ArUco estimate
        dists = np.sqrt((pts[:, 0] - x)**2 + (pts[:, 1] - y)**2)
        near_mask = dists < search_radius

        if near_mask.sum() < 3:  # need at least 3 points for a cluster
            return None

        near_pts = pts[near_mask]

        # Filter by UGV height range
        height_mask = (near_pts[:, 2] >= 0.12) & (near_pts[:, 2] <= 0.25)
        ugv_pts = near_pts[height_mask]

        if len(ugv_pts) < 3:
            return None

        # Check cluster footprint size — UGV is ~0.3m diameter
        x_range = ugv_pts[:, 0].max() - ugv_pts[:, 0].min()
        y_range = ugv_pts[:, 1].max() - ugv_pts[:, 1].min()
        if x_range > 0.5 or y_range > 0.5:  # too large — not UGV
            return None

        # Return centroid of matching cluster
        cx = float(np.median(ugv_pts[:, 0]))
        cy = float(np.median(ugv_pts[:, 1]))
        return (cx, cy)

    def _triangulate(self, rays: list, marker_height: float) -> tuple:
        """
        Find marker X,Y by intersecting rays with horizontal plane at marker_height.
        Returns (x, y) as median across all ray intersections.
        """
        if len(rays) < 1:
            return None
        xy_pts = []
        for origin, direction in rays:
            if abs(direction[2]) < 1e-6:
                continue
            t = (marker_height - origin[2]) / direction[2]
            if t < 0:
                continue
            x = origin[0] + t * direction[0]
            y = origin[1] + t * direction[1]
            xy_pts.append((x, y))
        if not xy_pts:
            return None
        return (float(np.median([p[0] for p in xy_pts])),
                float(np.median([p[1] for p in xy_pts])))

    def set_obstacle_pts(self, pts: list):
        """Update obstacle points from mapper for UGV height estimation."""
        self._obstacle_pts = pts

    def get_best_detections(self) -> dict:
        """Return best known positions and headings for UGV and target."""
        return {
            "ugv":    self._best.get(MARKER_UGV),
            "target": self._best.get(MARKER_TARGET),
        }


def generate_markers(output_dir: str = "."):
    """Generate ArUco marker images for printing."""
    import os
    d = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
    for marker_id, name in [(MARKER_UGV, "ugv"), (MARKER_TARGET, "target")]:
        img = np.zeros((300, 300), dtype=np.uint8)
        img = aruco.generateImageMarker(d, marker_id, 300, img, 1)
        path = os.path.join(output_dir, f"aruco_marker_{marker_id}_{name}.png")
        cv2.imwrite(path, img)
        print(f"[ArUco] Generated marker {marker_id} -> {path}")


if __name__ == "__main__":
    import os
    generate_markers(os.path.dirname(os.path.abspath(__file__)))
    print("[ArUco] Markers generated — print and attach to UGV and target area")