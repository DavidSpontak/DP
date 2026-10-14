"""
UGVAgent  (ugv_agent.py)
=========================
Mission executor for TurtleBot3 Burger UGV.

Receives navigation tasks from OrchestratorAgent over WebSocket and drives
the UGV through UGVInterface calls.

Architecture
------------
  orchestrator_agent.py  →  [WebSocket :8781]  →  ugv_agent.py (this file)
  ugv_agent.py           →  [UGVInterface]     →  WebotsBridge / RealBridge
  bridge                 →  [WebSocket/ROS2]   →  burger_controller.py / hardware

Task protocol (what orchestrator sends)
---------------------------------------
  {"type": "navigate", "waypoints": [{"x": 1.2, "y": 0.8}, ...]}
      → drives through waypoints in order, returns
        {"success": bool, "visited": [{"x", "y", "success"}, ...]}

  {"type": "goto", "x": 1.0, "y": 2.0}
      → single absolute waypoint (direct testing / manual control)
        returns {"success": bool, "position": [...]}

  {"type": "stop"}
      → halt immediately, returns {"success": bool}

Autonomous navigation (legacy / future)
----------------------------------------
  The old "navigate" handler did full on-board path planning (RRT* + LiDAR
  localisation). That responsibility now belongs to OrchestratorAgent which
  uses PathPlanner before dispatching ready-made waypoints here.
  The internal _navigate_autonomous() method is kept for possible future
  re-use (e.g. when the UGV gets its own LLM brain), but is NOT called
  by the default task handler.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import sys
import threading
import time

import websockets

# ── Path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from bridge.ugv_interface import UGVInterface
except ImportError:
    try:
        from .bridge.ugv_interface import UGVInterface
    except ImportError:
        UGVInterface = None  # type: ignore[assignment,misc]

# ── Constants ─────────────────────────────────────────────────────────────────
AGENT_PORT    = 8781      # OrchestratorAgent connects here
READY_TIMEOUT = 30.0      # seconds to wait for UGV ready state

# Spawn position defaults (update to match your Webots scene tree)
UGV_SPAWN_X   = -0.5
UGV_SPAWN_Y   =  0.2
DRONE_SPAWN_X = -0.5
DRONE_SPAWN_Y = -0.5
SCAN_AREA_X   =  5.0
SCAN_AREA_Y   =  4.0


# ══════════════════════════════════════════════════════════════════════════════
# UGVAgent
# ══════════════════════════════════════════════════════════════════════════════

class UGVAgent:
    """
    Mission executor for the TurtleBot3.
    Receives waypoint lists from OrchestratorAgent, drives to each in order.
    """

    def __init__(self, bridge: "UGVInterface"):
        self._bridge  = bridge
        self._running = False

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self):
        """Connect bridge and start WebSocket task server (blocking)."""
        try:
            self._bridge.connect()
        except Exception as e:
            raise RuntimeError(f"[UGVAgent] Bridge connection failed: {e}")
        self._running = True
        print(f"[UGVAgent] Bridge connected — starting task server on :{AGENT_PORT}")
        asyncio.run(self._start_server())

    def stop(self):
        self._running = False
        try:
            self._bridge.disconnect()
        except Exception:
            pass
        print("[UGVAgent] Stopped")

    # ── WebSocket server ──────────────────────────────────────────────────────

    async def _start_server(self):
        async with websockets.serve(
            self._handle_connection, "0.0.0.0", AGENT_PORT
        ):
            print(f"[UGVAgent] Task server ready  ws://0.0.0.0:{AGENT_PORT}")
            await asyncio.Future()   # run forever

    async def _handle_connection(self, ws):
        addr = getattr(ws, "remote_address", "?")
        print(f"[UGVAgent] Orchestrator connected: {addr}")
        try:
            async for raw in ws:
                task  = json.loads(raw)
                ttype = task.get("type", "?")
                print(f"[UGVAgent] Task received: {ttype}")
                loop   = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    None, self._execute_task, task
                )
                await ws.send(json.dumps(result))
                print(f"[UGVAgent] Task complete ({ttype}): success={result.get('success')}")
        except websockets.exceptions.ConnectionClosed:
            print(f"[UGVAgent] Orchestrator disconnected: {addr}")

    # ── Task dispatch ─────────────────────────────────────────────────────────

    def _execute_task(self, task: dict) -> dict:
        """
        Route task to correct handler.

        Supported types:
          navigate  — drive through a pre-planned waypoint list (main path)
          goto      — single absolute waypoint
          stop      — halt immediately
        """
        ttype = task.get("type")

        if ttype == "navigate":
            waypoints = task.get("waypoints", [])
            # Frame offset lets us save the driven path in world frame so it
            # overlays correctly on the obstacle map. Defaults to (0,0) for
            # callers that navigate directly in odometry frame.
            offset = task.get("odom_offset", [0.0, 0.0])
            return self._navigate_waypoints(waypoints,
                                            offset_x=float(offset[0]),
                                            offset_y=float(offset[1]))

        elif ttype == "goto":
            x, y    = float(task.get("x", 0.0)), float(task.get("y", 0.0))
            success = self._bridge.goto(x, y)
            pos     = self._safe_position()
            return {"success": success, "position": pos}

        elif ttype == "stop":
            try:
                self._bridge.stop()
                return {"success": True}
            except Exception as e:
                return {"success": False, "error": str(e)}

        else:
            msg = f"Unknown task type: {ttype!r}"
            print(f"[UGVAgent] {msg}")
            return {"success": False, "error": msg}

    # ── navigate — primary handler ────────────────────────────────────────────

    def _navigate_waypoints(self, waypoints: list,
                            offset_x: float = 0.0,
                            offset_y: float = 0.0) -> dict:
        """
        Drive through a pre-planned waypoint list.

        Waypoints come from OrchestratorAgent's PathPlanner (RRT*), already
        collision-free and already converted to the UGV's odometry frame.

        Each waypoint: {"x": float, "y": float}  (odometry frame)

        offset_x/offset_y is the world→odometry frame offset
        (offset = ugv_world_pos - ugv_odom_pos). Adding it back to odometry
        coordinates gives world frame, which is what gets saved for the
        visualizer so the path lines up with the obstacle map.

        Returns {"success": bool, "visited": [{"x", "y", "success"}, ...]}
        """
        if not waypoints:
            print("[UGVAgent] No waypoints — nothing to do")
            return {"success": True, "visited": []}

        print(f"[UGVAgent] Navigating {len(waypoints)} waypoints...")
        if offset_x or offset_y:
            print(f"[UGVAgent] Frame offset for path save: "
                  f"({offset_x:.2f}, {offset_y:.2f})")

        self._bridge.clear_path_trace()
        visited = []

        for i, wp in enumerate(waypoints):
            x = float(wp["x"])
            y = float(wp["y"])
            print(f"[UGVAgent] Waypoint {i+1}/{len(waypoints)}: "
                  f"odom=({x:.2f}, {y:.2f})  "
                  f"world=({x + offset_x:.2f}, {y + offset_y:.2f})")
            arrived = bool(self._bridge.goto(x, y))
            visited.append({"x": x, "y": y, "success": arrived})
            if not arrived:
                print(f"[UGVAgent] WARNING: failed to reach waypoint {i+1} — continuing")

        success = all(v["success"] for v in visited)
        print(f"[UGVAgent] Navigation complete — "
              f"{sum(v['success'] for v in visited)}/{len(visited)} waypoints reached")

        self._save_path(waypoints, offset_x, offset_y)

        return {"success": success, "visited": visited}

    # ── Path persistence ──────────────────────────────────────────────────────

    def _save_path(self, waypoints: list,
                   offset_x: float = 0.0, offset_y: float = 0.0) -> None:
        """
        Save the actual driven trajectory and the planned waypoints to
        mapping/output/ for the visualizer, both in WORLD frame.

        Writes:
          ugv_path.npy       (N, 2) driven trajectory
          ugv_waypoints.npy  (M, 2) planned waypoints

        Errors are reported, not swallowed — a silent failure here is why
        the path appeared to never save.
        """
        import numpy as np

        out_dir = self._resolve_output_dir()
        if out_dir is None:
            print("[UGVAgent] Could not locate mapping/output — path NOT saved")
            return

        try:
            trace = self._bridge.get_path_trace()
            # Odometry frame → world frame
            world_trace = [[p[0] + offset_x, p[1] + offset_y] for p in trace]
            world_wps   = [[float(w["x"]) + offset_x, float(w["y"]) + offset_y]
                           for w in waypoints]

            path_arr = np.array(world_trace, dtype=float) if world_trace \
                       else np.zeros((0, 2))
            wp_arr   = np.array(world_wps, dtype=float) if world_wps \
                       else np.zeros((0, 2))

            path_file = os.path.join(out_dir, "ugv_path.npy")
            wp_file   = os.path.join(out_dir, "ugv_waypoints.npy")
            np.save(path_file, path_arr)
            np.save(wp_file,   wp_arr)

            print(f"[UGVAgent] Saved UGV path: {len(path_arr)} trajectory points "
                  f"-> {path_file}")
            print(f"[UGVAgent] Saved waypoints: {len(wp_arr)} points "
                  f"-> {wp_file}")
            if len(path_arr):
                print(f"[UGVAgent] Path world range: "
                      f"x {path_arr[:,0].min():.2f}..{path_arr[:,0].max():.2f}  "
                      f"y {path_arr[:,1].min():.2f}..{path_arr[:,1].max():.2f}")
        except Exception as e:
            print(f"[UGVAgent] ERROR saving UGV path: {type(e).__name__}: {e}")

    @staticmethod
    def _resolve_output_dir() -> "str | None":
        """
        Find mapping/output/, creating it if its parent exists.

        UGVAgent may live in UGVAgent/ next to mapping/, or alongside it,
        so try both rather than assuming one layout.
        """
        here = os.path.dirname(os.path.abspath(__file__))
        candidates = [
            os.path.join(here, "mapping", "output"),
            os.path.join(here, "..", "mapping", "output"),
            os.path.join(here, "..", "..", "mapping", "output"),
        ]
        for c in candidates:
            c = os.path.normpath(c)
            if os.path.isdir(c):
                return c
        # Not found — create it under the first candidate whose parent exists
        for c in candidates:
            c = os.path.normpath(c)
            if os.path.isdir(os.path.dirname(os.path.dirname(c))):
                try:
                    os.makedirs(c, exist_ok=True)
                    print(f"[UGVAgent] Created output dir: {c}")
                    return c
                except OSError:
                    continue
        return None

    # ── Autonomous navigation (legacy — not called by default) ────────────────

    def _navigate_autonomous(self, task: dict) -> dict:
        """
        Full on-board path planning: RRT* + LiDAR localisation.

        NOT called by the default task handler — OrchestratorAgent now plans
        the path itself and sends ready-made waypoints via "navigate".

        Kept for future use when UGV gets its own LLM brain or operates
        without a real-time link to the orchestrator.

        Requires task keys:
          ugv_position    — [x, y] or [x, y, heading_deg] from ArUco
          target          — [x, y] target marker world position
          occupancy_grid  — grid dict from mapper (for RRT*)
        """
        grid_dict  = task.get("occupancy_grid")
        ugv_pos    = task.get("ugv_position")
        target_pos = task.get("target")

        if not grid_dict:
            return {"success": False, "error": "No occupancy grid provided"}

        # Resolve start position
        if ugv_pos:
            ugv_world_x = float(ugv_pos[0])
            ugv_world_y = float(ugv_pos[1])
            ugv_heading = math.radians(float(ugv_pos[2])) if len(ugv_pos) > 2 else 0.0
            print(f"[UGVAgent] UGV position from ArUco: ({ugv_world_x:.2f}, {ugv_world_y:.2f}) "
                  f"heading={math.degrees(ugv_heading):.1f}°")
        else:
            ugv_world_x = UGV_SPAWN_X
            ugv_world_y = UGV_SPAWN_Y
            ugv_heading = 0.0
            print(f"[UGVAgent] UGV spawn position (fallback): ({ugv_world_x:.2f}, {ugv_world_y:.2f})")

        # Resolve target
        if target_pos:
            target_x = float(target_pos[0])
            target_y = float(target_pos[1])
        else:
            target_x = (DRONE_SPAWN_X + SCAN_AREA_X) / 2
            target_y = (DRONE_SPAWN_Y + SCAN_AREA_Y) / 2
            print(f"[UGVAgent] Target (default center): ({target_x:.2f}, {target_y:.2f})")

        # Clear UGV footprint from grid before planning
        import numpy as np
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

        # Plan path with RRT*
        try:
            from path_planner import PathPlanner
            ugv_bounds = (
                DRONE_SPAWN_X + 0.1, DRONE_SPAWN_Y + 0.1,
                DRONE_SPAWN_X + SCAN_AREA_X - 0.1,
                DRONE_SPAWN_Y + SCAN_AREA_Y - 0.1,
            )
            planner = PathPlanner(grid_dict_plan, ugv_radius=0.105,
                                  safety_margin=0.25, ugv_bounds=ugv_bounds)
            path = planner.plan((ugv_world_x, ugv_world_y), (target_x, target_y))
        except ImportError:
            print("[UGVAgent] PathPlanner not available — direct line")
            path = [(target_x, target_y)]
        except Exception as e:
            print(f"[UGVAgent] Path planning error: {e} — direct line")
            path = [(target_x, target_y)]

        if not path:
            return {"success": False, "error": "No path found to target"}

        print(f"[UGVAgent] Path found: {len(path)} waypoints")

        # Initialize localizer if available
        localizer = None
        try:
            from ugv_localizer import UGVLocalizer
            localizer = UGVLocalizer(grid_dict)
            localizer.initialize(ugv_world_x, ugv_world_y, ugv_heading)
        except (ImportError, Exception) as e:
            print(f"[UGVAgent] Localizer unavailable: {e}")

        # Navigate
        odom_offset_x = ugv_world_x
        odom_offset_y = ugv_world_y
        visited = []

        for i, (x, y) in enumerate(path):
            if localizer is not None:
                try:
                    tel   = self._bridge.get_telemetry()
                    lidar = tel.get("lidar", [])
                    if lidar:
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
            print(f"[UGVAgent] Waypoint {i+1}/{len(path)}: "
                  f"world=({x:.2f},{y:.2f}) odom=({wx_odom:.2f},{wy_odom:.2f})")
            arrived = bool(self._bridge.goto(wx_odom, wy_odom))
            visited.append({"x": x, "y": y, "success": arrived})
            if not arrived:
                print(f"[UGVAgent] WARNING: timeout at waypoint {i+1}")

        print("[UGVAgent] Autonomous navigation complete")

        # Save path for visualizer
        try:
            import numpy as np
            path_file = os.path.join(os.path.dirname(__file__),
                                     "..", "mapping", "output", "ugv_path.npy")
            np.save(path_file, np.array([[p["x"], p["y"]] for p in visited]))
            print(f"[UGVAgent] Saved {len(visited)} UGV path points")
        except Exception:
            pass

        return {"success": True, "visited": visited}

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _safe_position(self) -> list:
        """Return current position as [x, y] or [x, y, heading], or [] on error."""
        try:
            pos = self._bridge.get_position()
            return list(pos) if pos else []
        except Exception:
            return []


# ══════════════════════════════════════════════════════════════════════════════
# Factory
# ══════════════════════════════════════════════════════════════════════════════

def get_ugv_agent(sim: bool = True) -> UGVAgent:
    """Create UGVAgent with the appropriate bridge (sim or real)."""
    try:
        from bridge.ugv_bridge import get_ugv_bridge
    except ImportError:
        try:
            from .bridge.ugv_bridge import get_ugv_bridge
        except ImportError:
            raise ImportError(
                "bridge.ugv_bridge not found — ensure UGVAgent/bridge/ is on sys.path"
            )
    bridge = get_ugv_bridge(sim_mode=sim)
    return UGVAgent(bridge)


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="UGVAgent — TurtleBot3 mission executor for OrchestratorAgent"
    )
    parser.add_argument(
        "--real", action="store_true",
        help="Use real ROS2/hardware bridge instead of simulation"
    )
    args = parser.parse_args()

    agent = get_ugv_agent(sim=not args.real)

    try:
        agent.start()           # blocks (runs asyncio event loop)
    except KeyboardInterrupt:
        print("\n[UGVAgent] Interrupted — shutting down")
    finally:
        agent.stop()