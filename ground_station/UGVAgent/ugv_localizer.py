"""
ugv_localizer.py — LiDAR-based UGV Localization
=================================================
Uses ICP (Iterative Closest Point) scan matching to localize
the UGV within the drone's occupancy grid map.

The drone builds the occupancy grid during Phase 1.
The UGV loads that grid and uses its LiDAR scans to determine
its precise position within the map — no beacons needed.

Algorithm:
1. Extract obstacle points from occupancy grid as reference map
2. Convert UGV LiDAR scan to 2D point cloud
3. Use ICP to match scan against map → get UGV pose
4. Fuse ICP result with odometry for robust localization

For simulation: odometry is accurate, ICP refines it
For real hardware: ICP corrects odometry drift
"""

import math
import numpy as np
from typing import Optional, Tuple


class UGVLocalizer:
    """
    LiDAR scan matching localizer for TurtleBot3 UGV.
    Uses the drone's occupancy grid as the reference map.
    """

    # ICP parameters
    MAX_ITERATIONS   = 30
    CONVERGENCE_DIST = 0.001   # m — stop when correction < this
    MAX_CORRESPONDENCE = 0.5   # m — max distance for point matching
    MIN_POINTS       = 10      # minimum valid scan points for ICP

    def __init__(self, grid_dict: dict):
        """
        Args:
            grid_dict: occupancy grid from HybridMap.to_dict()
        """
        self.res = grid_dict["resolution"]
        self.ox  = grid_dict["origin_x"]
        self.oy  = grid_dict["origin_y"]
        self.grid = np.array(grid_dict["grid"], dtype=np.int8)
        self.rows, self.cols = self.grid.shape

        # Extract occupied cell centers as reference point cloud
        rows, cols = self.grid.shape
        occ_rows, occ_cols = np.where(self.grid == 100)
        self._map_points = np.column_stack([
            self.ox + (occ_cols + 0.5) * self.res,
            self.oy + (occ_rows + 0.5) * self.res,
        ]).astype(np.float32)

        # Also add obstacle points from point cloud if available
        obs_pts = grid_dict.get("obstacle_points", [])
        if obs_pts:
            obs_arr = np.array(obs_pts)[:, :2].astype(np.float32)
            if len(self._map_points) > 0:
                self._map_points = np.vstack([self._map_points, obs_arr])
            else:
                self._map_points = obs_arr

        print(f"[Localizer] Map: {len(self._map_points)} reference points")

        # Current pose estimate
        self._pose = np.array([0.0, 0.0, 0.0])  # x, y, theta
        self._initialized = False
        self._icp_weight  = 0.7   # blend ICP with odometry

    def global_localize(self, lidar_scan: list,
                        candidates_per_meter: float = 2.0,
                        angle_steps: int = 12,
                        initial_theta: float = None) -> Tuple[float, float, float]:
        """
        Global localization — find UGV position from scratch using scan matching.
        Tries candidate positions across all free cells in the map.

        Args:
            lidar_scan:          360 distances in meters
            candidates_per_meter: how densely to sample candidate positions
            angle_steps:         number of rotation candidates (12 = every 30°)

        Returns:
            (x, y, theta) best matching world pose
        """
        print("[Localizer] Starting global localization...")

        # Sample candidate positions from free cells
        step = max(1, int(1.0 / (self.res * candidates_per_meter)))
        free_rows, free_cols = np.where(self.grid == 0)

        # Subsample free cells
        indices = np.arange(0, len(free_rows), step)
        candidates_r = free_rows[indices]
        candidates_c = free_cols[indices]

        best_score = -1
        best_pose  = (0.0, 0.0, 0.0)
        if initial_theta is not None:
            angles = [initial_theta + i * math.pi / 6 for i in range(-2, 3)]
        else:
            angles = [i * 2 * math.pi / angle_steps for i in range(angle_steps)]

        print(f"[Localizer] Testing {len(candidates_r)} positions x "
              f"{len(angles)} angles = {len(candidates_r)*len(angles)} candidates")

        for i, (r, c) in enumerate(zip(candidates_r, candidates_c)):
            cx, cy = self.cell_to_world(r, c)
            for theta in angles:
                # Convert scan to points at this candidate pose
                pts = self._scan_to_points(lidar_scan, cx, cy, theta)
                if len(pts) < self.MIN_POINTS:
                    continue
                # Score = number of scan points near map points
                score = self._score_pose(pts)
                if score > best_score:
                    best_score = score
                    best_pose  = (cx, cy, theta)

        print(f"[Localizer] Best pose: ({best_pose[0]:.2f}, {best_pose[1]:.2f}, "
              f"θ={math.degrees(best_pose[2]):.1f}°) score={best_score}")

        # Refine X with ICP, then triangulate Y from obstacle edges
        pts = self._scan_to_points(lidar_scan, *best_pose)
        if len(pts) >= self.MIN_POINTS:
            rx, ry, rtheta, ok = self._icp(pts, *best_pose)
            if ok:
                print(f"[Localizer] ICP refined X: ({rx:.2f}, θ={math.degrees(rtheta):.1f}°)")
                # Triangulate Y from obstacle edges
                tri_y = self.triangulate_y(lidar_scan, rx, rtheta)
                if tri_y is not None:
                    best_pose = (rx, tri_y, rtheta)
                    print(f"[Localizer] Final pose: ({rx:.2f}, {tri_y:.2f}, "
                          f"θ={math.degrees(rtheta):.1f}°)")
                else:
                    best_pose = (rx, best_pose[1], rtheta)
                    print(f"[Localizer] Triangulation failed — using candidate Y: "
                          f"({rx:.2f}, {best_pose[1]:.2f})")

        self._pose = np.array(best_pose)
        self._initialized = True
        return best_pose

    def _score_pose(self, scan_pts: np.ndarray) -> int:
        """Count scan points that land near a map point — higher = better match."""
        if len(self._map_points) == 0:
            return 0
        score = 0
        threshold = self.res * 2  # within 2 cells
        for p in scan_pts:
            dists = np.sqrt(((self._map_points - p)**2).sum(axis=1))
            if dists.min() < threshold:
                score += 1
        return score
        """Set initial pose estimate (from UGV spawn position)."""
        self._pose = np.array([x, y, theta])
        self._initialized = True
        print(f"[Localizer] Initialized at ({x:.2f}, {y:.2f}, θ={math.degrees(theta):.1f}°)")

    def cell_to_world(self, row: int, col: int) -> tuple:
        """Convert grid cell to world coordinates (center of cell)."""
        x = self.ox + (col + 0.5) * self.res
        y = self.oy + (row + 0.5) * self.res
        return x, y

    def initialize(self, x: float, y: float, theta: float):
        """Set initial pose estimate manually."""
        self._pose = np.array([x, y, theta])
        self._initialized = True
        print(f"[Localizer] Initialized at ({x:.2f}, {y:.2f}, "
              f"θ={math.degrees(theta):.1f}°)")

    def triangulate_y(self, lidar_scan: list, ugv_x: float,
                       ugv_theta: float) -> Optional[float]:
        """
        Estimate UGV Y position by triangulating obstacle edges in LiDAR scan.

        For each obstacle cluster visible in the scan:
        1. Find left and right edge angles
        2. Compute Y offset to obstacle center from scan geometry
        3. Match obstacle to known map obstacle → get world Y
        4. Average across all matched obstacles

        Args:
            lidar_scan:  360 LiDAR readings
            ugv_x:       known UGV X position (from ICP)
            ugv_theta:   known UGV heading

        Returns:
            Estimated Y position in world frame, or None if not enough features
        """
        if not lidar_scan or len(self._map_points) == 0:
            return None

        n = len(lidar_scan)
        y_estimates = []

        # Convert scan to Cartesian in robot frame (x forward, y left)
        robot_pts = []
        for i, dist in enumerate(lidar_scan):
            if dist <= 0.05 or dist > 3.5:
                continue
            angle = math.radians(i * 360.0 / n)  # robot frame
            px = dist * math.cos(angle)
            py = dist * math.sin(angle)
            robot_pts.append((px, py, dist, angle))

        if not robot_pts:
            return None

        # Find obstacle clusters (groups of consecutive short readings)
        # that are roughly in the forward hemisphere
        clusters = self._find_scan_clusters(robot_pts)

        for cluster in clusters:
            if len(cluster) < 3:
                continue

            # Get left and right edge angles of this cluster
            angles  = [p[3] for p in cluster]
            dists   = [p[2] for p in cluster]
            angle_l = max(angles)  # left edge (positive angle)
            angle_r = min(angles)  # right edge (negative angle)
            dist_c  = sum(dists) / len(dists)  # avg distance to cluster

            # X distance to obstacle (forward component)
            x_dist = dist_c * math.cos((angle_l + angle_r) / 2)
            if x_dist < 0.1:
                continue

            # Y positions of left and right edges in robot frame
            y_left  = x_dist * math.tan(angle_l)
            y_right = x_dist * math.tan(angle_r)
            y_center_robot = (y_left + y_right) / 2.0

            # Convert cluster center to world frame
            world_angle = ugv_theta + (angle_l + angle_r) / 2
            wx = ugv_x + dist_c * math.cos(world_angle)
            wy_estimate = -y_center_robot  # robot frame to world frame

            # Find nearest map obstacle at this X position
            candidates = self._map_points[
                np.abs(self._map_points[:, 0] - wx) < 0.5
            ]
            if len(candidates) == 0:
                continue

            # Nearest map obstacle Y
            nearest_map_y = candidates[
                np.abs(candidates[:, 1] - wy_estimate).argmin(), 1
            ]

            # UGV Y = map_obstacle_Y - robot_frame_Y_offset
            ugv_y_estimate = nearest_map_y - y_center_robot
            y_estimates.append(ugv_y_estimate)

        if not y_estimates:
            return None

        # Average across all obstacle estimates
        ugv_y = float(np.median(y_estimates))
        print(f"[Localizer] Triangulated Y={ugv_y:.3f}m "
              f"from {len(y_estimates)} obstacles")
        return ugv_y

    def _find_scan_clusters(self, robot_pts: list,
                             gap_threshold: float = 0.3) -> list:
        """Group consecutive scan points into obstacle clusters."""
        if not robot_pts:
            return []
        # Sort by angle
        sorted_pts = sorted(robot_pts, key=lambda p: p[3])
        clusters = []
        current = [sorted_pts[0]]
        for pt in sorted_pts[1:]:
            # Check if consecutive points are close (same obstacle)
            prev = current[-1]
            dist_gap = abs(pt[2] - prev[2])
            if dist_gap < gap_threshold:
                current.append(pt)
            else:
                if len(current) >= 3:
                    clusters.append(current)
                current = [pt]
        if len(current) >= 3:
            clusters.append(current)
        return clusters
        """Set initial pose estimate manually."""
        self._pose = np.array([x, y, theta])
        self._initialized = True
        print(f"[Localizer] Initialized at ({x:.2f}, {y:.2f}, "
              f"θ={math.degrees(theta):.1f}°)")

    def update(self, lidar_scan: list, odom_x: float, odom_y: float,
               odom_theta: float) -> Tuple[float, float, float]:
        """
        Update pose estimate using LiDAR scan and odometry.

        Args:
            lidar_scan:  360 distances in meters (1° per reading, 0°=forward)
            odom_x:      odometry x position (m)
            odom_y:      odometry y position (m)
            odom_theta:  odometry heading (radians)

        Returns:
            (x, y, theta) estimated world pose
        """
        if not self._initialized:
            self.initialize(odom_x, odom_y, odom_theta)
            return tuple(self._pose)

        # Convert LiDAR scan to 2D point cloud in world frame
        scan_pts = self._scan_to_points(lidar_scan, odom_x, odom_y, odom_theta)

        if len(scan_pts) < self.MIN_POINTS or len(self._map_points) == 0:
            # Not enough points — trust odometry
            self._pose = np.array([odom_x, odom_y, odom_theta])
            return tuple(self._pose)

        # Run ICP
        icp_x, icp_y, icp_theta, success = self._icp(
            scan_pts, odom_x, odom_y, odom_theta
        )

        if success:
            # Blend ICP result with odometry
            w = self._icp_weight
            self._pose[0] = w * icp_x     + (1-w) * odom_x
            self._pose[1] = w * icp_y     + (1-w) * odom_y
            self._pose[2] = w * icp_theta + (1-w) * odom_theta
        else:
            self._pose = np.array([odom_x, odom_y, odom_theta])

        return (float(self._pose[0]),
                float(self._pose[1]),
                float(self._pose[2]))

    def _scan_to_points(self, scan: list, x: float, y: float,
                         theta: float) -> np.ndarray:
        """Convert polar LiDAR scan to Cartesian world points."""
        points = []
        n = len(scan)
        for i, dist in enumerate(scan):
            if dist <= 0.05 or dist > 3.5:  # filter invalid readings
                continue
            angle = theta + math.radians(i * 360.0 / n)
            px = x + dist * math.cos(angle)
            py = y + dist * math.sin(angle)
            points.append([px, py])
        return np.array(points, dtype=np.float32) if points else np.empty((0,2))

    def _icp(self, scan_pts: np.ndarray, init_x: float, init_y: float,
              init_theta: float) -> Tuple[float, float, float, bool]:
        """
        ICP scan matching. Returns corrected (x, y, theta, success).
        """
        if len(self._map_points) == 0:
            return init_x, init_y, init_theta, False

        # Start from odometry estimate
        tx, ty, ttheta = init_x, init_y, init_theta
        pts = scan_pts.copy()

        for iteration in range(self.MAX_ITERATIONS):
            # Transform scan points by current estimate
            cos_t = math.cos(ttheta - init_theta)
            sin_t = math.sin(ttheta - init_theta)
            dx    = tx - init_x
            dy    = ty - init_y

            transformed = np.column_stack([
                pts[:,0] * cos_t - pts[:,1] * sin_t + dx,
                pts[:,0] * sin_t + pts[:,1] * cos_t + dy,
            ])

            # Find nearest map points
            correspondences = self._find_correspondences(transformed)
            if len(correspondences) < self.MIN_POINTS:
                return init_x, init_y, init_theta, False

            src = transformed[correspondences[:,0].astype(int)]
            dst = self._map_points[correspondences[:,1].astype(int)]

            # Compute optimal transform (SVD)
            src_mean = src.mean(axis=0)
            dst_mean = dst.mean(axis=0)
            H = (src - src_mean).T @ (dst - dst_mean)
            U, S, Vt = np.linalg.svd(H)
            R = Vt.T @ U.T
            t = dst_mean - R @ src_mean

            # Check convergence
            correction = math.sqrt(t[0]**2 + t[1]**2)
            tx += t[0]
            ty += t[1]
            ttheta += math.atan2(R[1,0], R[0,0])

            if correction < self.CONVERGENCE_DIST:
                break

        return tx, ty, ttheta, True

    def _find_correspondences(self, pts: np.ndarray) -> np.ndarray:
        """Find nearest map point for each scan point."""
        correspondences = []
        for i, p in enumerate(pts):
            dists = np.sqrt(((self._map_points - p)**2).sum(axis=1))
            min_idx = dists.argmin()
            if dists[min_idx] < self.MAX_CORRESPONDENCE:
                correspondences.append([i, min_idx])
        return np.array(correspondences) if correspondences else np.empty((0,2))

    @property
    def pose(self) -> Tuple[float, float, float]:
        """Current pose estimate (x, y, theta)."""
        return tuple(self._pose)