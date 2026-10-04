"""
path_planner.py — RRT* Path Planner for UGV Navigation
========================================================
Uses Rapidly-exploring Random Tree Star (RRT*) in continuous world space.
Works directly with obstacle point cloud — no grid needed.

Advantages over A*:
- Smooth paths in continuous space
- Handles thin/diagonal obstacles correctly
- No grid quantization artifacts
"""

import math
import random
import numpy as np
from typing import List, Tuple, Optional


class PathPlanner:
    """
    RRT* path planner using obstacle point cloud directly.
    """

    def __init__(self, grid_dict: dict, ugv_radius: float = 0.105,
                 safety_margin: float = 0.25, ugv_bounds: tuple = None):

        self.res      = grid_dict["resolution"]
        self.ox       = grid_dict["origin_x"]
        self.oy       = grid_dict["origin_y"]
        rows          = grid_dict["rows"]
        cols          = grid_dict["cols"]
        self.rows     = rows
        self.cols     = cols

        self.clearance = ugv_radius + safety_margin  # total obstacle clearance

        # Extract obstacle points from grid and point cloud
        grid = np.array(grid_dict["grid"], dtype=np.int8)
        occ_rows, occ_cols = np.where(grid == 100)
        grid_pts = np.column_stack([
            self.ox + (occ_cols + 0.5) * self.res,
            self.oy + (occ_rows + 0.5) * self.res,
        ]) if len(occ_rows) > 0 else np.empty((0, 2))

        obs_pts = grid_dict.get("obstacle_points", [])
        if obs_pts:
            obs_arr = np.array(obs_pts)[:, :2]
            if len(grid_pts) > 0:
                self._obstacles = np.vstack([grid_pts, obs_arr])
            else:
                self._obstacles = obs_arr
        else:
            self._obstacles = grid_pts

        # World bounds
        if ugv_bounds:
            self.x_min, self.y_min, self.x_max, self.y_max = ugv_bounds
        else:
            self.x_min = self.ox
            self.y_min = self.oy
            self.x_max = self.ox + cols * self.res
            self.y_max = self.oy + rows * self.res

        # RRT* parameters
        self.max_iter   = 2000
        self.step_size  = 0.3    # meters per RRT step
        self.goal_bias  = 0.15   # probability of sampling goal directly
        self.rewire_r   = 0.8    # rewire radius for RRT*

        print(f"[PathPlanner] RRT* ready: {len(self._obstacles)} obstacle pts, "
              f"clearance={self.clearance:.2f}m, "
              f"bounds=({self.x_min:.1f},{self.y_min:.1f})-"
              f"({self.x_max:.1f},{self.y_max:.1f})")

    def _is_free(self, x: float, y: float) -> bool:
        """Check if point is collision-free."""
        if x < self.x_min or x > self.x_max or y < self.y_min or y > self.y_max:
            return False
        if len(self._obstacles) == 0:
            return True
        dists = np.sqrt(((self._obstacles - [x, y])**2).sum(axis=1))
        return dists.min() > self.clearance

    def _is_path_free(self, p1: tuple, p2: tuple, steps: int = 10) -> bool:
        """Check if path between two points is collision-free."""
        for i in range(steps + 1):
            t = i / steps
            x = p1[0] + t * (p2[0] - p1[0])
            y = p1[1] + t * (p2[1] - p1[1])
            if not self._is_free(x, y):
                return False
        return True

    def _dist(self, p1, p2) -> float:
        return math.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

    def _steer(self, from_pt, to_pt) -> tuple:
        """Move from from_pt toward to_pt by step_size."""
        d = self._dist(from_pt, to_pt)
        if d < self.step_size:
            return to_pt
        ratio = self.step_size / d
        return (from_pt[0] + ratio*(to_pt[0]-from_pt[0]),
                from_pt[1] + ratio*(to_pt[1]-from_pt[1]))

    def plan(self, start: tuple, goal: tuple) -> list:
        """
        Plan collision-free path from start to goal using RRT*.
        Returns list of (x,y) world waypoints.
        """
        if not self._is_free(*start):
            # Snap start to nearest free point
            start = self._snap_to_free(start)
            if start is None:
                print(f"[PathPlanner] No free point near start")
                return []

        if not self._is_free(*goal):
            goal = self._snap_to_free(goal)
            if goal is None:
                print(f"[PathPlanner] No free point near goal")
                return []

        # RRT* nodes: list of (x, y)
        nodes  = [start]
        parent = {0: None}
        cost   = {0: 0.0}

        for _ in range(self.max_iter):
            # Sample random point (with goal bias)
            if random.random() < self.goal_bias:
                sample = goal
            else:
                sample = (random.uniform(self.x_min, self.x_max),
                          random.uniform(self.y_min, self.y_max))

            # Find nearest node
            dists  = [self._dist(n, sample) for n in nodes]
            nearest_idx = int(np.argmin(dists))
            nearest = nodes[nearest_idx]

            # Steer toward sample
            new_pt = self._steer(nearest, sample)

            if not self._is_free(*new_pt):
                continue
            if not self._is_path_free(nearest, new_pt):
                continue

            # Find nearby nodes for rewiring
            new_idx = len(nodes)
            nodes.append(new_pt)

            # Choose best parent
            near_indices = [i for i, n in enumerate(nodes[:-1])
                           if self._dist(n, new_pt) < self.rewire_r
                           and self._is_path_free(n, new_pt)]

            best_parent = nearest_idx
            best_cost   = cost[nearest_idx] + self._dist(nearest, new_pt)

            for i in near_indices:
                c = cost[i] + self._dist(nodes[i], new_pt)
                if c < best_cost:
                    best_cost   = c
                    best_parent = i

            parent[new_idx] = best_parent
            cost[new_idx]   = best_cost

            # Rewire nearby nodes through new node if cheaper
            for i in near_indices:
                c = best_cost + self._dist(new_pt, nodes[i])
                if c < cost[i] and self._is_path_free(new_pt, nodes[i]):
                    parent[i] = new_idx
                    cost[i]   = c

            # Check if goal reached
            if self._dist(new_pt, goal) < self.step_size:
                if self._is_path_free(new_pt, goal):
                    # Reconstruct path
                    goal_idx = len(nodes)
                    nodes.append(goal)
                    parent[goal_idx] = new_idx
                    cost[goal_idx]   = best_cost + self._dist(new_pt, goal)

                    path = []
                    idx  = goal_idx
                    while idx is not None:
                        path.append(nodes[idx])
                        idx = parent[idx]
                    path.reverse()

                    # Smooth path
                    path = self._smooth(path)
                    print(f"[PathPlanner] RRT* path found: {len(path)} waypoints")
                    return path

        print(f"[PathPlanner] RRT* failed to find path from {start} to {goal}")
        return []

    def _smooth(self, path: list) -> list:
        """Remove unnecessary waypoints using line-of-sight check."""
        if len(path) <= 2:
            return path
        smoothed = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1:
                if self._is_path_free(path[i], path[j], steps=20):
                    break
                j -= 1
            smoothed.append(path[j])
            i = j
        return smoothed

    def _snap_to_free(self, pt: tuple, radius: float = 1.0,
                       steps: int = 20) -> Optional[tuple]:
        """Find nearest free point to pt."""
        for r in np.linspace(0, radius, steps):
            for angle in np.linspace(0, 2*math.pi, max(1, int(r*20))):
                x = pt[0] + r * math.cos(angle)
                y = pt[1] + r * math.sin(angle)
                if self._is_free(x, y):
                    return (x, y)
        return None

    def plan_tour(self, start: tuple, goals: list) -> list:
        """Plan tour visiting all goals from start using nearest-neighbor."""
        if not goals:
            return []
        all_waypoints = []
        current   = start
        remaining = list(goals)
        while remaining:
            nearest = min(remaining,
                          key=lambda g: math.sqrt((g[0]-current[0])**2 +
                                                   (g[1]-current[1])**2))
            path = self.plan(current, nearest)
            if path:
                all_waypoints.extend(path[1:])
                current = nearest
            remaining.remove(nearest)
        return all_waypoints