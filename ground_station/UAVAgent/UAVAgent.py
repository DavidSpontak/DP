"""
DroneAgent  (UAVAgent/agent.py)
================================
Mission executor that sits above the DroneInterface bridge.

Receives task commands from OrchestratorAgent over WebSocket and translates
them into DroneInterface calls.

Architecture
------------
  orchestrator_agent.py  →  [WebSocket :8780]  →  agent.py (this file)
  agent.py               →  [DroneInterface]   →  SimBridge / RealBridge
  bridge                 →  [WebSocket/SDK]    →  mini3pro.py / DJI SDK

Task protocol (what orchestrator sends)
---------------------------------------
  {"type": "scan",    "area_x": 5.0, "area_y": 4.0,
                      "altitude": 2.0, "strip_width": 1.5}
      → generates lawnmower mission, executes it, returns {"success": bool}

  {"type": "goto",    "x": 1.0, "y": 2.0}
      → single waypoint, returns {"success": bool, "position": [...]}

  {"type": "takeoff", "altitude": 2.0}
      → arm + takeoff, returns {"success": bool}

  {"type": "land"}
      → land now, returns {"success": bool}

  {"type": "mission", "items": [...]}
      → pre-built item list (for direct testing), returns {"success": bool}

Future
------
  LLM-powered planning: agent uses qwen2.5:3b to generate optimal mission plan
  from high-level objectives (deferred).
"""

from __future__ import annotations

import asyncio
import json
import math
import sys
import os
import threading
import time

import websockets

# ── path setup ────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from bridge.drone_interface import DroneInterface
except ImportError:
    try:
        from .bridge.drone_interface import DroneInterface
    except ImportError:
        DroneInterface = None  # type: ignore[assignment,misc]


# ── Constants ─────────────────────────────────────────────────────────────────
AGENT_PORT     = 8780     # orchestrator connects here
READY_TIMEOUT  = 60.0     # seconds to wait for drone to reach idle/done state
ITEM_LOG_LIMIT = 6        # max mission items to print individually


# ══════════════════════════════════════════════════════════════════════════════
# DroneAgent
# ══════════════════════════════════════════════════════════════════════════════

class DroneAgent:
    """
    Mission planner and executor.
    Receives task commands via WebSocket, executes them through DroneInterface.
    """

    def __init__(self, bridge: "DroneInterface"):
        self._bridge  = bridge
        self._running = False
        self._lock    = threading.Lock()

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def start(self):
        """Connect bridge and start WebSocket task server (blocking)."""
        if not self._bridge.connect():
            raise RuntimeError("[Agent] Bridge connection failed")
        self._running = True
        print(f"[Agent] Bridge connected — starting task server on :{AGENT_PORT}")
        asyncio.run(self._start_server())

    def stop(self):
        self._running = False
        self._bridge.disconnect()
        print("[Agent] Stopped")

    # ── WebSocket server ──────────────────────────────────────────────────────

    async def _start_server(self):
        async with websockets.serve(
            self._handle_connection, "0.0.0.0", AGENT_PORT
        ):
            print(f"[Agent] Task server ready  ws://0.0.0.0:{AGENT_PORT}")
            await asyncio.Future()   # run forever

    async def _handle_connection(self, ws):
        addr = getattr(ws, "remote_address", "?")
        print(f"[Agent] Orchestrator connected: {addr}")
        try:
            async for raw in ws:
                task = json.loads(raw)
                ttype = task.get("type", "?")
                print(f"[Agent] Task received: {ttype}")
                loop   = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    None, self._execute_task, task
                )
                await ws.send(json.dumps(result))
                print(f"[Agent] Task complete ({ttype}): {result}")
        except websockets.exceptions.ConnectionClosed:
            print(f"[Agent] Orchestrator disconnected: {addr}")

    # ── Task dispatch ─────────────────────────────────────────────────────────

    def _execute_task(self, task: dict) -> dict:
        """
        Route incoming task to the correct handler.

        Supported types:
          scan     — lawnmower area scan (most common, sent by orchestrator)
          goto     — single absolute waypoint
          takeoff  — arm + takeoff to altitude
          land     — land immediately
          mission  — pre-built item list (testing / direct use)
        """
        ttype = task.get("type")

        if ttype == "scan":
            return self._task_scan(task)

        elif ttype == "goto":
            x, y    = float(task.get("x", 0.0)), float(task.get("y", 0.0))
            success = self._bridge.goto(x, y)
            pos     = self._safe_position()
            return {"success": success, "position": pos}

        elif ttype == "takeoff":
            alt     = float(task.get("altitude", 2.0))
            success = self._bridge.takeoff(alt)
            return {"success": success}

        elif ttype == "land":
            success = self._bridge.land()
            return {"success": success}

        elif ttype == "mission":
            items   = task.get("items", [])
            success = self._execute_items(items)
            return {"success": success}

        else:
            msg = f"Unknown task type: {ttype!r}"
            print(f"[Agent] {msg}")
            return {"success": False, "error": msg}

    # ── scan ─────────────────────────────────────────────────────────────────

    def _task_scan(self, task: dict) -> dict:
        """
        Generate and execute a lawnmower scan.

        Parameters come directly from OrchestratorAgent:
          area_x, area_y   — scan dimensions in metres
          altitude         — flight altitude in metres
          strip_width      — spacing between parallel strips in metres
          already_flying   — if True, skip takeoff at start (drone already airborne)
          keep_flying      — if True, skip land at end (more bands will follow)
        """
        area_x        = float(task.get("area_x",      5.0))
        area_y        = float(task.get("area_y",      4.0))
        altitude      = float(task.get("altitude",    2.0))
        strip_width   = float(task.get("strip_width", 1.5))
        already_flying = bool(task.get("already_flying", False))
        keep_flying    = bool(task.get("keep_flying",   False))
        start_left     = bool(task.get("start_left",    False))
        print(f"[Agent] Task keys: already_flying={already_flying} keep_flying={keep_flying} start_left={start_left}")

        num_strips = max(1, math.ceil(area_y / strip_width))
        # After num_strips one-way passes, the drone ends on the opposite side
        # if num_strips is odd (started right → ends left, and vice versa)
        ends_left = (not start_left) if (num_strips % 2 == 1) else start_left

        print(f"[Agent] Scan: {area_x}×{area_y} m  alt={altitude} m  "
              f"strip={strip_width} m  dir={'←' if start_left else '→'}"
              + ("  [mid-band, no takeoff]" if already_flying else "")
              + ("  [keep airborne]"         if keep_flying    else ""))

        items = self._build_scan_items(
            area_x, area_y, altitude, strip_width,
            skip_takeoff=already_flying,
            skip_land=keep_flying,
            task=task,
        )

        print(f"[Agent] Generated {len(items)} mission items")
        if len(items) <= ITEM_LOG_LIMIT:
            for it in items:
                print(f"  {it}")

        success = self._execute_items(items)
        return {"success": success, "mission_items": len(items), "ends_left": ends_left}

    def _build_scan_items(self, area_x: float, area_y: float,
                          altitude: float, strip_width: float,
                          skip_takeoff: bool = False,
                          skip_land:    bool = False,
                          task:         dict = None) -> list[dict]:
        """
        Build a lawnmower mission item list using relative moves.

        Pattern:
          [takeoff] → heading:0 → map_start →
          [strip N: turn heading, goto_relative dx] × num_strips →
          map_stop → return to band-origin → [land]

        skip_takeoff — omit takeoff (drone already airborne, mid-mission)
        skip_land    — omit land at end (more bands follow)
        """
        items: list[dict] = []
        if not skip_takeoff:
            items.append({"type": "takeoff", "altitude": altitude})

        # If this is a continuation band, step north into the new slice BEFORE scanning
        if skip_takeoff and strip_width > 0:
            items.append({"type": "turn",          "heading": 90.0})
            items.append({"type": "goto_relative", "dx": 0.0, "dy": strip_width})

        num_strips  = max(1, math.ceil(area_y / strip_width))
        going_right = not bool(task.get("start_left", False))
        first_heading = 0.0 if going_right else 180.0

        items += [
            {"type": "turn",     "heading": first_heading},   # turn directly to first strip direction
            {"type": "map_start"},
        ]

        for i in range(num_strips):
            # Step north BEFORE each strip except the very first
            # (first strip of a continuation band already stepped north above)
            if i > 0:
                items.append({"type": "turn",          "heading": 90.0})
                items.append({"type": "goto_relative", "dx": 0.0, "dy": strip_width})

            # One-way pass across area_x
            strip_dx = area_x if going_right else -area_x
            heading  = 0.0    if going_right else  180.0
            items.append({"type": "turn",          "heading": heading})
            items.append({"type": "goto_relative", "dx": strip_dx, "dy": 0.0})

            going_right = not going_right

        items.append({"type": "map_stop"})

        if skip_land:
            # More bands follow — stay at current position, just face forward
            items.append({"type": "turn", "heading": 0.0})
        else:
            # Last band (or single scan) — land in place
            items.append({"type": "land"})

        return items

    # ── mission item executor ─────────────────────────────────────────────────

    def _execute_items(self, items: list[dict]) -> bool:
        """
        Execute a mission item list one-by-one via DroneInterface.

        Waits for the drone to be idle before starting; returns False on any
        failure or timeout.
        """
        if not self._wait_for_ready():
            return False

        print(f"[Agent] Executing {len(items)} items...")

        for item in items:
            itype = item.get("type")
            ok    = self._execute_item(item)
            if not ok:
                print(f"[Agent] Item failed: {itype} — aborting mission")
                return False

        print("[Agent] Mission complete")
        return True

    def _execute_item(self, item: dict) -> bool:
        """Execute one mission item. Returns True on success."""
        itype = item.get("type")

        if itype == "takeoff":
            alt = float(item.get("altitude", 2.0))
            print(f"[Agent] ↑ takeoff → {alt} m")
            return bool(self._bridge.takeoff(alt))

        elif itype == "land":
            print("[Agent] ↓ land")
            return bool(self._bridge.land())

        elif itype == "goto":
            x, y = float(item["x"]), float(item["y"])
            print(f"[Agent] → goto ({x:.2f}, {y:.2f})")
            return bool(self._bridge.goto(x, y))

        elif itype == "goto_relative":
            dx, dy = float(item["dx"]), float(item["dy"])
            print(f"[Agent] → goto_relative Δ({dx:+.2f}, {dy:+.2f})")
            ok = bool(self._bridge.goto_relative(dx, dy))
            if ok:
                pos = self._safe_position()
                print(f"[Agent]   position now: {pos}")
            return ok

        elif itype == "turn":
            hdg = float(item["heading"])
            print(f"[Agent] ↻ turn → {hdg:.1f}°")
            return bool(self._bridge.turn(hdg))

        elif itype == "map_start":
            print("[Agent] ▶ mapping ON")
            self._safe_set_mapping(True)
            return True

        elif itype == "map_stop":
            print("[Agent] ■ mapping OFF")
            self._safe_set_mapping(False)
            return True

        else:
            print(f"[Agent] Unknown item type: {itype!r} — skipping")
            return True   # unknown items are non-fatal

    # ── helpers ───────────────────────────────────────────────────────────────

    def _wait_for_ready(self) -> bool:
        """Block until drone reports idle/done, or timeout."""
        print("[Agent] Waiting for drone ready...")
        deadline = time.time() + READY_TIMEOUT
        while time.time() < deadline:
            try:
                state = self._bridge.get_state().state
            except Exception:
                state = "unknown"
            if state in ("idle", "done"):
                print("[Agent] Drone ready")
                return True
            time.sleep(0.5)
        print(f"[Agent] Timeout ({READY_TIMEOUT:.0f}s) waiting for drone ready")
        return False

    def _safe_position(self) -> list:
        """Return current position as [x, y, z], or [0, 0, 0] on error."""
        try:
            pos = self._bridge.get_position()
            return list(pos) if pos else [0.0, 0.0, 0.0]
        except Exception:
            return [0.0, 0.0, 0.0]

    def _safe_set_mapping(self, active: bool):
        """Call set_mapping_active if bridge supports it; silently skip otherwise."""
        try:
            self._bridge.set_mapping_active(active)
        except AttributeError:
            pass   # bridge doesn't support mapping control — that's fine


# ══════════════════════════════════════════════════════════════════════════════
# Factory
# ══════════════════════════════════════════════════════════════════════════════

def get_agent(sim: bool = True) -> DroneAgent:
    """Create DroneAgent with the appropriate bridge (sim or real)."""
    try:
        from bridge.real_bridge import get_bridge
    except ImportError:
        try:
            from .bridge.real_bridge import get_bridge
        except ImportError:
            raise ImportError(
                "bridge.real_bridge not found — ensure UAVAgent/bridge/ is on sys.path"
            )
    bridge = get_bridge(sim=sim)
    return DroneAgent(bridge)


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="UAVAgent — drone mission executor for OrchestratorAgent"
    )
    parser.add_argument(
        "--real", action="store_true",
        help="Use real DJI SDK bridge instead of simulation"
    )
    args = parser.parse_args()

    agent = get_agent(sim=not args.real)

    try:
        agent.start()           # blocks (runs asyncio event loop)
    except KeyboardInterrupt:
        print("\n[Agent] Interrupted — shutting down")
    finally:
        agent.stop()