"""
DroneAgent
==========
Mission planner that sits above the DroneInterface bridge.

Current implementation: rule-based mission execution
Future implementation: LLM-powered autonomous planning

The agent receives high-level task commands from orchestrator.py
and translates them into DroneInterface calls.

Architecture:
  orchestrator.py → [WebSocket: task commands] → agent.py
  agent.py        → [DroneInterface]            → SimBridge / RealBridge
  bridge          → [WebSocket/SDK]             → mini3pro.py / DJI SDK

Future LLM integration:
  orchestrator sends: {"task": "map area", "bounds": [[0,0],[4,3]]}
  agent uses LLM to generate optimal mission plan
  agent executes plan via DroneInterface
  agent reports results back to orchestrator
"""

import json
import math
import time
import threading
import asyncio
import websockets

import sys as _sys
import os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))

try:
    from bridge.drone_interface import DroneInterface
except ImportError:
    from .bridge.drone_interface import DroneInterface


AGENT_PORT = 8780  # orchestrator connects here for task commands


class DroneAgent:
    """
    Mission planner and executor.
    Receives task commands, generates and executes missions.
    """

    def __init__(self, bridge: DroneInterface):
        self._bridge           = bridge
        self._running          = False
        self._task_queue       = []
        self._lock             = threading.Lock()
        self._refined_markers  = set()  # tracks which markers have been refined

    def start(self):
        """Connect bridge and start task server."""
        if not self._bridge.connect():
            raise RuntimeError("Bridge connection failed")
        self._running = True
        threading.Thread(target=self._run_server, daemon=True).start()
        print("[Agent] Started — waiting for tasks")

    def stop(self):
        self._running = False
        self._bridge.disconnect()

    # ── Task server ───────────────────────────────────────────────────────────

    def _poll_aruco(self):
        """Poll mapper telemetry for ArUco detections and update bridge."""
        import websocket as _ws
        import json as _json
        MAPPER_TEL_URI = "ws://127.0.0.1:8771"
        while self._running:
            try:
                ws = _ws.WebSocket()
                ws.connect(MAPPER_TEL_URI)
                ws.settimeout(2.0)
                while self._running:
                    try:
                        data = _json.loads(ws.recv())
                        ugv = data.get("ugv_detected")
                        tgt = data.get("target_detected")
                        if ugv or tgt:
                            self._bridge.update_aruco(ugv=ugv, target=tgt)
                    except Exception:
                        break
            except Exception:
                import time as _t
                _t.sleep(3.0)

    def _run_server(self):
        """Run WebSocket server for orchestrator task commands."""
        asyncio.run(self._start_server())

    async def _start_server(self):
        async with websockets.serve(
            self._handle_task, "0.0.0.0", AGENT_PORT
        ):
            print(f"[Agent] Task server on ws://0.0.0.0:{AGENT_PORT}")
            await asyncio.Future()

    async def _handle_task(self, ws):
        print(f"[Agent] Orchestrator connected: {ws.remote_address}")
        try:
            async for raw in ws:
                task = json.loads(raw)
                print(f"[Agent] Received task: {task.get("type")}")
                # Run in executor to avoid blocking async event loop
                loop   = asyncio.get_event_loop()
                result = await loop.run_in_executor(None, self._execute_task, task)
                await ws.send(json.dumps(result))
        except websockets.exceptions.ConnectionClosed:
            print("[Agent] Orchestrator disconnected")

    # ── Task execution ────────────────────────────────────────────────────────

    def _execute_task(self, task: dict) -> dict:
        """
        Execute a task command from orchestrator.

        Current task types:
          {"type": "mission", "items": [...]}  — pre-built mission list
          {"type": "scan",    "bounds": [...]} — scan area (rule-based)
          {"type": "goto",    "x": x, "y": y} — single waypoint
          {"type": "land"}                      — land now

        Future task types (LLM-generated):
          {"type": "explore", "objective": "find all obstacles > 0.3m"}
          {"type": "verify",  "clusters": [...]}
          {"type": "follow",  "target_id": 1}
        """
        task_type = task.get("type")
        print(f"[Agent] Executing task: {task_type}")

        if task_type == "mission":
            return self._execute_mission(task.get("items", []))

        elif task_type == "scan":
            area_x     = task.get("area_x", 5.0)
            area_y     = task.get("area_y", 4.0)
            altitude   = task.get("altitude", 2.0)
            strip_width = task.get("strip_width", 1.5)
            return self._execute_scan(area_x, area_y, altitude, strip_width)

        elif task_type == "goto":
            x, y = task.get("x", 0.0), task.get("y", 0.0)
            success = self._bridge.goto(x, y)
            return {"success": success, "position": self._bridge.get_position()}

        elif task_type == "land":
            success = self._bridge.land()
            return {"success": success}

        elif task_type == "takeoff":
            alt = task.get("altitude", 2.0)
            success = self._bridge.takeoff(alt)
            return {"success": success}

        else:
            return {"error": f"Unknown task type: {task_type}"}

    def _execute_mission(self, items: list) -> dict:
        """Execute a pre-built mission list item by item via DroneInterface."""
        success = self._execute_items(items)
        return {"success": success}

    def _execute_items(self, items: list) -> bool:
        """Execute mission items one by one via DroneInterface."""
        print(f"[Agent] Executing {len(items)} mission items...")

        # Wait for drone to be in idle state before starting
        print("[Agent] Waiting for drone ready...")
        deadline = time.time() + 60.0
        while time.time() < deadline:
            state = self._bridge.get_state().state
            if state in ("idle", "done"):
                break
            time.sleep(0.5)
        else:
            print("[Agent] Timeout waiting for drone ready")
            return False
        print("[Agent] Drone ready — starting mission")

        for item in items:
            itype = item.get("type")
            print(f"[Agent] Executing item: {itype}")

            if itype == "takeoff":
                print(f"[Agent] Sending takeoff to bridge...")
                result = self._bridge.takeoff(item.get("altitude", 2.0))
                print(f"[Agent] takeoff result: {result}")
                if not result:
                    return False

            elif itype == "land":
                if not self._bridge.land():
                    return False

            elif itype == "goto_relative":
                if not self._bridge.goto_relative(item["dx"], item["dy"]):
                    return False
                # Marker refinement disabled — ArUco best-reading approach is sufficient

            elif itype == "goto":
                if not self._bridge.goto(item["x"], item["y"]):
                    return False

            elif itype == "turn":
                if not self._bridge.turn(item["heading"]):
                    return False
                # Print position after turn (= end of previous strip)
                tel = self._bridge.get_telemetry()
                pos = tel.get("position", [0, 0, 0])
                print(f"[Agent] Strip end — actual=({pos[0]:.2f},{pos[1]:.2f})")

            elif itype == "map_start":
                self._bridge.set_mapping_active(True)

            elif itype == "map_stop":
                self._bridge.set_mapping_active(False)

        return True

    def _refine_markers(self):
        """Fly over newly detected markers, actively center them, then return."""
        import time as _time
        import math as _math
        tel = self._bridge.get_telemetry()
        detections = tel.get("aruco_detections", {})
        for key in ("ugv", "target"):
            pos = detections.get(key)
            if pos and key not in self._refined_markers:
                cur_pos = tel.get("position", [0, 0, 0])
                cur_heading = _math.degrees(tel.get("yaw", 0.0))

                x, y = pos[0], pos[1]
                print(f"[Agent] Refining {key} marker — flying to ({x:.2f}, {y:.2f})")
                # Convert relative marker position to offset from current position
                dx = x - cur_pos[0]
                dy = y - cur_pos[1]
                self._bridge.goto_relative(dx, dy)

                # Active centering — move toward marker until centered
                for _ in range(5):
                    _time.sleep(1.0)
                    new_tel = self._bridge.get_telemetry()
                    new_det = new_tel.get("aruco_detections", {}).get(key)
                    if new_det and len(new_det) >= 2:
                        err_x = new_det[0] - new_tel["position"][0]
                        err_y = new_det[1] - new_tel["position"][1]
                        err = _math.sqrt(err_x**2 + err_y**2)
                        if err < 0.05:
                            print(f"[Agent] {key} marker centered (err={err:.3f}m)")
                            break
                        self._bridge.goto_relative(err_x, err_y)

                self._refined_markers.add(key)
                print(f"[Agent] {key} refined — returning to ({cur_pos[0]:.2f}, {cur_pos[1]:.2f})")
                # Return to original position using relative move
                ret_tel = self._bridge.get_telemetry()
                ret_pos = ret_tel.get("position", [0, 0, 0])
                self._bridge.goto_relative(cur_pos[0] - ret_pos[0],
                                           cur_pos[1] - ret_pos[1])
                self._bridge.turn(cur_heading)

    def _execute_scan(self, area_x: float, area_y: float,
                      altitude: float, strip_width: float) -> dict:
        """
        Generate and execute a lawnmower scan mission.
        Uses relative moves — no absolute GPS needed.
        area_x, area_y: scan area dimensions in meters from drone start position.
        """
        import math as _math

        items = [
            {"type": "takeoff", "altitude": altitude},
            {"type": "turn", "heading": 0.0},   # stabilize heading after takeoff
            {"type": "map_start"},
        ]

        num_strips = int(area_y / strip_width) + 1
        cur_dx = 0.0
        cur_dy = 0.0

        for i in range(num_strips):
            if i > 0:
                items.append({"type": "turn", "heading": 90.0})
                items.append({"type": "goto_relative", "dx": 0.0, "dy": strip_width})
                cur_dy += strip_width
            strip_dx = area_x if i % 2 == 0 else -area_x
            heading  = 0.0 if i % 2 == 0 else 180.0
            items.append({"type": "turn", "heading": heading})
            items.append({"type": "goto_relative", "dx": strip_dx, "dy": 0.0})
            cur_dx += strip_dx

        ret_heading = _math.degrees(_math.atan2(-cur_dy, -cur_dx)) if (cur_dx or cur_dy) else 180.0
        items += [
            {"type": "map_stop"},
            {"type": "turn", "heading": ret_heading},
            {"type": "goto_relative", "dx": -cur_dx, "dy": -cur_dy},
            {"type": "turn", "heading": 0.0},  # final position report
        ]

        print(f"[Agent] Generated scan mission: {len(items)} items")
        for cmd in items:
            print(f"  {cmd}")
        success = self._execute_items(items)
        return {"success": success, "mission_items": len(items)}


# ── Factory ───────────────────────────────────────────────────────────────────

def get_agent(sim: bool = True) -> DroneAgent:
    """Create agent with appropriate bridge."""
    from bridge.real_bridge import get_bridge
    bridge = get_bridge(sim=sim)
    return DroneAgent(bridge)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Drone Agent")
    parser.add_argument("--real", action="store_true",
                        help="Use real DJI SDK bridge instead of simulation")
    args = parser.parse_args()

    agent = get_agent(sim=not args.real)
    agent.start()

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("[Agent] Shutting down...")
        agent.stop()