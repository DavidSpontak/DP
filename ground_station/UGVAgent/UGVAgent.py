"""
UGVAgent
========
Mission planner for TurtleBot3 UGV.
Receives navigation tasks from orchestrator, plans paths using A*,
localizes using LiDAR scan matching against drone's occupancy grid.

Future: LLM-powered autonomous ground inspection agent.
"""

import json
import time
import math
import threading
import asyncio
import numpy as np
import websockets

from bridge.ugv_interface import UGVInterface
from path_planner import PathPlanner
from ugv_localizer import UGVLocalizer


AGENT_PORT   = 8781
SCAN_AREA_X  = 5.0
SCAN_AREA_Y  = 4.0
DRONE_SPAWN_X = -0.5   # drone world spawn position
DRONE_SPAWN_Y = -0.5
UGV_SPAWN_X  = -0.5    # update from Webots scene tree
UGV_SPAWN_Y  =  0.2    # update from Webots scene tree


class UGVAgent:
    def __init__(self, bridge: UGVInterface):
        self._bridge  = bridge
        self._running = False

    def start(self):
        self._running = True
        threading.Thread(target=self._run_server, daemon=True).start()
        print("[UGVAgent] Started")

    def stop(self):
        self._running = False
        self._bridge.disconnect()

    def _run_server(self):
        asyncio.run(self._start_server())

    async def _start_server(self):
        async with websockets.serve(
            self._handle_task, "0.0.0.0", AGENT_PORT
        ):
            print(f"[UGVAgent] Task server on ws://0.0.0.0:{AGENT_PORT}")
            await asyncio.Future()

    async def _handle_task(self, ws):
        print(f"[UGVAgent] Orchestrator connected: {ws.remote_address}")
        try:
            async for raw in ws:
                task   = json.loads(raw)
                print(f"[UGVAgent] Received task: {task.get('type')}")
                loop   = asyncio.get_event_loop()
                result = await loop.run_in_executor(None, self._execute_task, task)
                await ws.send(json.dumps(result))
        except websockets.exceptions.ConnectionClosed:
            print("[UGVAgent] Orchestrator disconnected")

    def _execute_task(self, task: dict) -> dict:
        ttype = task.get("type")

        if ttype == "goto":
            x, y    = task["x"], task["y"]
            success = self._bridge.goto(x, y)
            return {"success": success, "position": self._bridge.get_position()}

        elif ttype == "navigate":
            # Store ArUco positions for use in _navigate
            self._task_ugv_pos = task.get("ugv_position")
            self._task_target  = task.get("target")
            return self._navigate(task.get("occupancy_grid"))

        elif ttype == "waypoints":
            return self._navigate_waypoints(task.get("waypoints", []))

        elif ttype == "stop":
            self._bridge.stop()
            return {"success": True}

        return {"error": f"Unknown task: {ttype}"}

    def _navigate(self, grid_dict: dict) -> dict:
        """Full autonomous navigation — plan path, localize, navigate."""
        if not grid_dict:
            return {"success": False, "error": "No occupancy grid"}

        # ── Connect to UGV ────────────────────────────────────────────────────
        print("[UGVAgent] Connecting to UGV...")
        try:
            self._bridge.connect()
        except Exception as e:
            return {"success": False, "error": f"UGV connection failed: {e}"}

        # ── Get start and target positions ────────────────────────────────────
        ugv_pos    = self._task_ugv_pos
        target_pos = self._task_target

        # Use ArUco position as path planning start if available
        # But always use hardcoded spawn for odometry offset
        # (odometry 0,0 = physical spawn position, not ArUco detected position)
        if ugv_pos:
            ugv_world_x = ugv_pos[0]
            ugv_world_y = ugv_pos[1]
            ugv_heading = math.radians(ugv_pos[2]) if len(ugv_pos) > 2 else 0.0
            print(f"[UGVAgent] UGV position from ArUco: ({ugv_world_x:.2f}, {ugv_world_y:.2f}) "
                  f"heading={math.degrees(ugv_heading):.1f}°")
        else:
            ugv_world_x = UGV_SPAWN_X
            ugv_world_y = UGV_SPAWN_Y
            ugv_heading = 0.0
            print(f"[UGVAgent] UGV spawn position (hardcoded): ({ugv_world_x:.2f}, {ugv_world_y:.2f})")

        # Odometry offset = ArUco position (odometry 0,0 = physical spawn = ArUco detection)
        odom_offset_x = ugv_world_x
        odom_offset_y = ugv_world_y

        if target_pos:
            target_x = target_pos[0]
            target_y = target_pos[1]
            print(f"[UGVAgent] Target from ArUco: ({target_x:.2f}, {target_y:.2f})")
        else:
            # Default target — center of scan area
            target_x = (DRONE_SPAWN_X + SCAN_AREA_X) / 2
            target_y = (DRONE_SPAWN_Y + SCAN_AREA_Y) / 2
            print(f"[UGVAgent] Target (default center): ({target_x:.2f}, {target_y:.2f})")

        # ── Initialize localizer with ArUco position and heading ──────────────
        localizer = UGVLocalizer(grid_dict)
        localizer.initialize(ugv_world_x, ugv_world_y,
                             ugv_heading if ugv_pos else 0.0)

        # ── Clear UGV position from grid ──────────────────────────────────────
        grid_dict_plan = dict(grid_dict)
        grid_arr = np.array(grid_dict_plan["grid"], dtype=np.int8)
        res = grid_dict_plan["resolution"]
        ox  = grid_dict_plan["origin_x"]
        oy  = grid_dict_plan["origin_y"]
        ugv_col = int((ugv_world_x - ox) / res)
        ugv_row = int((ugv_world_y - oy) / res)
        rows_g, cols_g = grid_arr.shape
        for dr in range(-3, 4):
            for dc in range(-3, 4):
                r, c = ugv_row + dr, ugv_col + dc
                if 0 <= r < rows_g and 0 <= c < cols_g:
                    grid_arr[r, c] = 0
        grid_dict_plan["grid"] = grid_arr.tolist()

        # ── Plan single path from UGV to target ───────────────────────────────
        print("[UGVAgent] Planning path with RRT*...")
        ugv_bounds = (
            DRONE_SPAWN_X + 0.1,
            DRONE_SPAWN_Y + 0.1,
            DRONE_SPAWN_X + SCAN_AREA_X - 0.1,
            DRONE_SPAWN_Y + SCAN_AREA_Y - 0.1,
        )
        planner  = PathPlanner(grid_dict_plan, ugv_radius=0.105,
                               safety_margin=0.25, ugv_bounds=ugv_bounds)
        start    = (ugv_world_x, ugv_world_y)
        goal     = (target_x, target_y)
        path     = planner.plan(start, goal)

        if not path:
            print("[UGVAgent] No path found to target")
            self._bridge.disconnect()
            return {"success": False, "error": "No path to target"}

        print(f"[UGVAgent] Path found: {len(path)} waypoints")
        waypoints = path

        # ── Navigate waypoints ────────────────────────────────────────────────
        return self._navigate_waypoints_internal(
            waypoints, localizer, ugv_world_x, ugv_world_y,
            odom_offset_x, odom_offset_y
        )

    def _navigate_waypoints_internal(self, waypoints, localizer,
                                      ugv_world_x, ugv_world_y,
                                      odom_offset_x=None, odom_offset_y=None) -> dict:
        if odom_offset_x is None:
            odom_offset_x = ugv_world_x
        if odom_offset_y is None:
            odom_offset_y = ugv_world_y
        print(f"[UGVAgent] Navigating {len(waypoints)} waypoints...")
        # Print initial odometry for debugging
        try:
            tel = self._bridge.get_telemetry()
            print(f"[UGVAgent] Initial odom: {tel.get('position', 'N/A')} heading: {tel.get('heading', 0.0):.2f}rad")
        except Exception:
            pass

        ugv_path = []
        for i, (x, y) in enumerate(waypoints):
            # Update localizer
            try:
                tel   = self._bridge.get_telemetry()
                lidar = tel.get("lidar", [])
                if lidar and localizer._initialized:
                    odom_x  = tel["position"][0]
                    odom_y  = tel["position"][1]
                    odom_th = tel["position"][2] if len(tel["position"]) > 2 else 0.0
                    world_x = ugv_world_x + odom_x
                    world_y = ugv_world_y + odom_y
                    localizer.update(lidar, world_x, world_y, odom_th)
            except Exception:
                pass

            wx_odom = x - odom_offset_x
            wy_odom = y - odom_offset_y
            print(f"[UGVAgent] Waypoint {i+1}/{len(waypoints)}: "
                  f"world=({x:.2f},{y:.2f}) odom=({wx_odom:.2f},{wy_odom:.2f})")
            arrived = self._bridge.goto(wx_odom, wy_odom)
            ugv_path.append([x, y])
            if not arrived:
                print(f"[UGVAgent] WARNING: timeout at waypoint {i+1}")

        print("[UGVAgent] Navigation complete")

        # Save UGV path for visualizer
        if ugv_path:
            import os
            path_file = os.path.join(os.path.dirname(__file__),
                                     "..", "mapping", "output", "ugv_path.npy")
            np.save(path_file, np.array(ugv_path))
            print(f"[UGVAgent] Saved {len(ugv_path)} UGV path points")

        return {"success": True}

    def _navigate_waypoints(self, waypoints: list) -> dict:
        """Simple waypoint navigation without localization."""
        visited = []
        for wp in waypoints:
            x, y    = wp["x"], wp["y"]
            success = self._bridge.goto(x, y)
            visited.append({"x": x, "y": y, "success": success})
            if not success:
                print(f"[UGVAgent] Failed to reach ({x:.2f},{y:.2f})")
        return {"success": True, "visited": visited}


def get_ugv_agent(sim: bool = True) -> UGVAgent:
    from bridge.ugv_bridge import get_ugv_bridge
    bridge = get_ugv_bridge(sim_mode=sim)
    return UGVAgent(bridge)


if __name__ == "__main__":
    try:
        agent = get_ugv_agent(sim=True)
        agent.start()
        print("[UGVAgent] Running — press Ctrl+C to stop")
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            print("[UGVAgent] Shutting down...")
            agent.stop()
    except Exception as e:
        import traceback
        print(f"[UGVAgent] Startup error: {e}")
        traceback.print_exc()
        input("Press Enter to exit...")