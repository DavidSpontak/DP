"""
orchestrator_agent.py
=====================
Ollama-powered mission orchestrator.

Receives one combined natural-language mission command, splits it into
sub-tasks, and dispatches each to the right agent:

  UAVAgent  (ws://127.0.0.1:8780) — aerial scan / localise markers
  UGVAgent  (ws://127.0.0.1:8781) — ground navigation to target

Flow
----
  User: "find the robot and the target, then send the robot to the target"

  1. OrchestratorAgent parses the command with Ollama → extracts:
       uav_task:  {type: scan, area_x, area_y, altitude, strip_width}
       ugv_task:  {type: navigate_to_target | navigate_to_ugv | patrol | wait}

  2. UAVAgent executes scan (strips expand until markers found in goal_driven mode)

  3. OrchestratorAgent receives detections from mapper telemetry (port 8771)

  4. PathPlanner (RRT*) computes collision-free waypoints for UGV

  5. UGVAgent receives {"type": "navigate", "waypoints": [...]}

Two scan modes (LLM decides which):
  parametric   — fixed scan area given by user ("scan 6x5 metres")
  goal_driven  — strips expand until UGV + target both localised

Usage
-----
  python orchestrator_agent.py                           # interactive CLI
  python orchestrator_agent.py --command "find both"     # one shot
  python orchestrator_agent.py --server                  # WS server :8790
  python orchestrator_agent.py --no-llm                  # default scan, no LLM
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import requests
import websocket
import websockets

# path_planner.py lives in UGVAgent/
_HERE        = os.path.dirname(os.path.abspath(__file__))
_UGV_DIR     = os.path.join(_HERE, "UGVAgent")
for _p in (_HERE, _UGV_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from path_planner import PathPlanner
    _PATH_PLANNER_AVAILABLE = True
except ImportError:
    _PATH_PLANNER_AVAILABLE = False
    PathPlanner = None  # type: ignore[assignment,misc]
    print("[ORCH] WARNING: path_planner not found — UGV waypoints will be direct line")

try:
    import sys as _sys, os as _os
    _sys.path.insert(0, _os.path.join(_HERE, "mapping"))
    from visualizer import StateBroadcaster as _StateBroadcaster
    _visualizer_available = True
except ImportError:
    _visualizer_available = False
    class _StateBroadcaster:
        def save_map(self, *a, **kw): pass

# Minimal shared-state shim used only by _save_map
class _SharedState:
    def __init__(self):
        self._data = {}
    def get(self, key, default=None):
        return self._data.get(key, default)
    def set(self, key, value):
        self._data[key] = value


# ── Ports / endpoints ─────────────────────────────────────────────────────────
OLLAMA_URL        = "http://localhost:11434/api/chat"
OLLAMA_MODEL      = "qwen2.5:3b"
UAV_AGENT_URI     = "ws://127.0.0.1:8780"
UGV_AGENT_URI     = "ws://127.0.0.1:8781"
MAPPER_TEL_URI    = "ws://127.0.0.1:8771"
AGENT_SERVER_PORT = 8790

# ── Scan defaults ─────────────────────────────────────────────────────────────
DEFAULT_ALTITUDE    = 2.0
DEFAULT_AREA_X      = 5.0
DEFAULT_AREA_Y      = 4.0
DEFAULT_STRIP_WIDTH = 1.5
MAX_AREA_X          = 7.0
MAX_AREA_Y          = 7.0


# ══════════════════════════════════════════════════════════════════════════════
# Ollama client
# ══════════════════════════════════════════════════════════════════════════════

class OllamaClient:
    def __init__(self, model: str = OLLAMA_MODEL, url: str = OLLAMA_URL):
        self._model = model
        self._url   = url

    def chat(self, messages: list[dict], temperature: float = 0.0) -> str:
        payload = {
            "model":    self._model,
            "messages": messages,
            "stream":   False,
            "options":  {"temperature": temperature},
        }
        try:
            resp = requests.post(self._url, json=payload, timeout=300)
            resp.raise_for_status()
            return resp.json()["message"]["content"].strip()
        except requests.exceptions.ConnectionError:
            raise RuntimeError(
                "Cannot reach Ollama — run:  ollama serve && ollama pull qwen2.5:3b"
            )
        except Exception as e:
            raise RuntimeError(f"Ollama error: {e}")

    def is_available(self) -> bool:
        try:
            r = requests.get(
                self._url.replace("/api/chat", "/api/tags"), timeout=3
            )
            return r.status_code == 200
        except Exception:
            return False


# ══════════════════════════════════════════════════════════════════════════════
# LLM intent parser — extracts BOTH UAV and UGV tasks from one NL command
# ══════════════════════════════════════════════════════════════════════════════

_SYSTEM_PROMPT = """\
You are the mission planner for an autonomous drone (UAV) + ground robot (UGV) search system.
Parse the operator's command and return EXACTLY ONE JSON object — no markdown, no prose.

The JSON must contain two keys: "uav_task" and "ugv_task".

════════════════════════════════════════════════════════
UAV TASK — controls the drone scan:

Option A — parametric (operator specifies dimensions):
  "uav_task": {
    "mode": "parametric",
    "area_x": <float, metres>,
    "area_y": <float, metres>,
    "altitude": <float, metres>,
    "strip_width": <float, metres>
  }

Option B — goal_driven (scan until markers found):
  "uav_task": {
    "mode": "goal_driven",
    "find_ugv": <true|false>,
    "find_target": <true|false>,
    "altitude": <float or omit>,
    "strip_width": <float or omit>,
    "max_area_x": <float or omit>,
    "max_area_y": <float or omit>
  }

════════════════════════════════════════════════════════
UGV TASK — what the ground robot does after the drone localises everything:

  "ugv_task": {
    "type": <one of: "navigate_to_target" | "navigate_to_ugv" | "patrol" | "wait">,
    "description": <short string explaining what you chose and why>
  }

  navigate_to_target — UGV drives to the ArUco target marker
  navigate_to_ugv    — UGV drives to the other UGV position (rendezvous)
  patrol             — UGV visits both markers
  wait               — UGV stays in place (no navigation needed)

════════════════════════════════════════════════════════
RULES:
- Return ONLY the JSON. No explanation outside it.
- Omit numeric fields the operator did NOT specify (system uses safe defaults).
- If dimensions are given → parametric. If "find/locate/search" → goal_driven.
- Default UGV task when not specified: "navigate_to_target".

════════════════════════════════════════════════════════
EXAMPLES:

Input: "scan 6 by 5 metres at 2 m altitude, then send the robot to the target"
Output: {
  "uav_task": {"mode":"parametric","area_x":6,"area_y":5,"altitude":2},
  "ugv_task": {"type":"navigate_to_target","description":"operator asked UGV to go to target"}
}

Input: "find the UGV and the target marker"
Output: {
  "uav_task": {"mode":"goal_driven","find_ugv":true,"find_target":true},
  "ugv_task": {"type":"navigate_to_target","description":"default — drive to target once found"}
}

Input: "search for both markers at 2.5 m height, have the robot patrol between them"
Output: {
  "uav_task": {"mode":"goal_driven","find_ugv":true,"find_target":true,"altitude":2.5},
  "ugv_task": {"type":"patrol","description":"operator asked for patrol between both markers"}
}

Input: "scan the area, I don't need the UGV to move"
Output: {
  "uav_task": {"mode":"parametric"},
  "ugv_task": {"type":"wait","description":"operator said UGV should not move"}
}
"""


@dataclass
class UAVIntent:
    mode:        str   = "parametric"
    area_x:      float = DEFAULT_AREA_X
    area_y:      float = DEFAULT_AREA_Y
    altitude:    float = DEFAULT_ALTITUDE
    strip_width: float = DEFAULT_STRIP_WIDTH
    find_ugv:    bool  = True
    find_target: bool  = True
    max_area_x:  float = MAX_AREA_X
    max_area_y:  float = MAX_AREA_Y


@dataclass
class UGVIntent:
    # navigate_to_target | navigate_to_ugv | patrol | wait
    type:        str = "navigate_to_target"
    description: str = ""


@dataclass
class MissionIntent:
    uav: UAVIntent = field(default_factory=UAVIntent)
    ugv: UGVIntent = field(default_factory=UGVIntent)


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _fget(data: dict, key: str, default: float) -> float:
    v = data.get(key)
    return float(v) if v is not None else default


def parse_mission_intent(ollama: OllamaClient, user_text: str) -> MissionIntent:
    """Ask LLM to parse the combined mission command. Returns MissionIntent."""
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user",   "content": user_text},
    ]
    raw = ollama.chat(messages, temperature=0.0)
    print(f"[LLM] Raw: {raw}")

    # Strip markdown fences if model ignores instructions
    stripped = raw.strip()
    if stripped.startswith("```"):
        stripped = "\n".join(
            l for l in stripped.splitlines() if not l.startswith("```")
        ).strip()

    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        print(f"[LLM] JSON parse failed — using defaults. Raw: {raw!r}")
        return MissionIntent()

    # ── UAV intent ─────────────────────────────────────────────────────────
    uav_data = data.get("uav_task", {})
    uav = UAVIntent()
    uav.mode        = uav_data.get("mode", "parametric")
    uav.altitude    = _clamp(_fget(uav_data, "altitude",    DEFAULT_ALTITUDE),   0.5, 10.0)
    uav.strip_width = _clamp(_fget(uav_data, "strip_width", DEFAULT_STRIP_WIDTH), 0.3,  5.0)

    if uav.mode == "parametric":
        uav.area_x = _clamp(_fget(uav_data, "area_x", DEFAULT_AREA_X), 1.0, MAX_AREA_X)
        uav.area_y = _clamp(_fget(uav_data, "area_y", DEFAULT_AREA_Y), 1.0, MAX_AREA_Y)
    else:
        uav.find_ugv    = bool(uav_data.get("find_ugv",    True))
        uav.find_target = bool(uav_data.get("find_target", True))
        uav.max_area_x  = _clamp(_fget(uav_data, "max_area_x", MAX_AREA_X), 1.0, MAX_AREA_X)
        uav.max_area_y  = _clamp(_fget(uav_data, "max_area_y", MAX_AREA_Y), 1.0, MAX_AREA_Y)

    # ── UGV intent ─────────────────────────────────────────────────────────
    ugv_data = data.get("ugv_task", {})
    ugv = UGVIntent()
    ugv.type        = ugv_data.get("type",        "navigate_to_target")
    ugv.description = ugv_data.get("description", "")

    return MissionIntent(uav=uav, ugv=ugv)


# ══════════════════════════════════════════════════════════════════════════════
# Shared detection state — updated by background SLAM poller
# ══════════════════════════════════════════════════════════════════════════════

class DetectionState:
    def __init__(self):
        self._lock     = threading.Lock()
        self._ugv      = None    # [x, y]
        self._target   = None    # [x, y]
        self._occ_grid = None    # occupancy grid dict

    def update(self, tel: dict):
        with self._lock:
            if tel.get("ugv_detected"):
                self._ugv = tel["ugv_detected"]
            if tel.get("target_detected"):
                self._target = tel["target_detected"]
            if "occupancy_grid" in tel and tel["occupancy_grid"] is not None:
                self._occ_grid = tel["occupancy_grid"]

    @property
    def ugv(self):
        with self._lock:
            return list(self._ugv) if self._ugv else None

    @property
    def target(self):
        with self._lock:
            return list(self._target) if self._target else None

    @property
    def occupancy_grid(self):
        with self._lock:
            return self._occ_grid

    def found_all(self, need_ugv: bool, need_target: bool) -> bool:
        with self._lock:
            if need_ugv    and self._ugv    is None: return False
            if need_target and self._target is None: return False
        return True

    def summary(self) -> str:
        with self._lock:
            u = f"({self._ugv[0]:.2f},{self._ugv[1]:.2f})"    if self._ugv    else "not found"
            t = f"({self._target[0]:.2f},{self._target[1]:.2f})" if self._target else "not found"
        return f"UGV={u}  target={t}"


def _mapper_poller(det: DetectionState, stop: threading.Event):
    """Background thread: keeps DetectionState up-to-date from mapper telemetry."""
    while not stop.is_set():
        try:
            ws = websocket.WebSocket()
            ws.connect(MAPPER_TEL_URI)
            ws.settimeout(2.0)
            print("[MAP] Telemetry connected")
            while not stop.is_set():
                try:
                    raw = ws.recv()
                    if raw:
                        det.update(json.loads(raw))
                except websocket.WebSocketTimeoutException:
                    continue
                except Exception:
                    break
            ws.close()
        except Exception as e:
            if not stop.is_set():
                print(f"[MAP] Reconnecting in 3 s ({e})")
                stop.wait(3.0)


# ══════════════════════════════════════════════════════════════════════════════
# Transport helpers
# ══════════════════════════════════════════════════════════════════════════════

def _connect_ws(uri: str, label: str, retries: int = 10) -> websocket.WebSocket:
    ws = websocket.WebSocket()
    for attempt in range(1, retries + 1):
        try:
            ws.connect(uri)
            print(f"[{label}] Connected")
            return ws
        except Exception as e:
            print(f"[{label}] Not ready ({e}) — retry {attempt}/{retries}")
            time.sleep(2.0)
    raise RuntimeError(f"Could not connect to {uri} after {retries} tries")


# ══════════════════════════════════════════════════════════════════════════════
# UAV task dispatch
# ══════════════════════════════════════════════════════════════════════════════

def _uav_scan(uav: UAVIntent, area_x: float, area_y: float,
              timeout: float = 1800.0,
              already_flying: bool = False,
              keep_flying: bool = False,
              start_left: bool = False) -> dict:
    """Send one scan task to UAVAgent and wait for result."""
    task = {
        "type":           "scan",
        "area_x":         area_x,
        "area_y":         area_y,
        "altitude":       uav.altitude,
        "strip_width":    uav.strip_width,
        "already_flying": already_flying,
        "keep_flying":    keep_flying,
        "start_left":     start_left,
    }
    ws = _connect_ws(UAV_AGENT_URI, "UAV")
    ws.settimeout(timeout)
    ws.send(json.dumps(task))
    print(f"[UAV] Scan sent — area={area_x}×{area_y} m  "
          f"alt={uav.altitude} m  strip={uav.strip_width} m")
    result = json.loads(ws.recv())
    ws.close()
    print(f"[UAV] Done: {result}")
    return result


def run_uav_parametric(uav: UAVIntent, det: DetectionState) -> dict:
    """Mode: fixed-size scan."""
    print(f"\n[UAV] Parametric scan — {uav.area_x}×{uav.area_y} m")
    result = _uav_scan(uav, uav.area_x, uav.area_y)
    print(f"[UAV] Detections: {det.summary()}")
    return result


def run_uav_goal_driven(uav: UAVIntent, det: DetectionState) -> list[dict]:
    """
    Mode: scan incrementally expanding bands until find_ugv and find_target
    are both satisfied.  Each pass covers only the NEW slice of area_y so the
    drone never re-covers ground it has already scanned.
    Returns list of per-band results.
    """
    print(f"\n[UAV] Goal-driven — find_ugv={uav.find_ugv} find_target={uav.find_target} "
          f"max={uav.max_area_x}×{uav.max_area_y} m  strip={uav.strip_width} m")

    num_bands    = max(1, math.ceil(uav.max_area_y / uav.strip_width))
    scan_results = []
    prev_y       = 0.0    # y already covered
    start_left   = False  # first band always starts flying right (+X)

    for band_idx in range(1, num_bands + 1):
        if det.found_all(uav.find_ugv, uav.find_target):
            print(f"[UAV] All targets found before band {band_idx} — done")
            break

        current_y  = min(band_idx * uav.strip_width, uav.max_area_y)
        band_depth = current_y - prev_y          # height of this new slice
        print(f"\n[UAV] Band {band_idx}/{num_bands} — "
              f"y {prev_y:.1f}→{current_y:.1f} m  "
              f"({'←' if start_left else '→'} first)")

        is_last = (band_idx == num_bands)
        try:
            result = _uav_scan(
                uav, uav.max_area_x, band_depth,
                already_flying=(band_idx > 1),
                keep_flying=not is_last,
                start_left=start_left,
            )
            # Next band starts in whatever direction this one ended
            print(f"[UAV] Band {band_idx} result: {result}")
            start_left = result.get("ends_left", not start_left)
            print(f"[UAV] Next band start_left={start_left}")
            scan_results.append({
                "band":    band_idx,
                "y_from":  prev_y,
                "y_to":    current_y,
                "result":  result,
            })
        except Exception as e:
            print(f"[UAV] Band {band_idx} failed: {e}")
            scan_results.append({"band": band_idx, "error": str(e)})
            break

        prev_y = current_y
        print(f"[UAV] After band {band_idx}: {det.summary()}")

        if det.found_all(uav.find_ugv, uav.find_target):
            print("[UAV] All targets found — stopping scan")
            break
    else:
        print("[UAV] Max area covered — scan complete")

    return scan_results


# ══════════════════════════════════════════════════════════════════════════════
# UGV task dispatch
# ══════════════════════════════════════════════════════════════════════════════

def _plan_waypoints(start: Optional[list], goals: list[list],
                    occ_grid: Optional[dict],
                    offset_x: float = 0.0, offset_y: float = 0.0) -> list[dict]:
    """
    Use PathPlanner (RRT*) to compute collision-free waypoints for each goal.
    Falls back to direct line if planner unavailable or start unknown.

    All inputs (start, goals) are in world frame.
    Output waypoints are converted to UGV odometry frame via offset_x/offset_y.
    offset = ugv_world_pos - ugv_odom_pos, computed before calling this.
    """
    if not goals:
        return []

    def to_odom(pt):
        return {"x": float(pt[0]) - offset_x, "y": float(pt[1]) - offset_y}

    # Waypoint format UGVAgent expects: [{"x": float, "y": float}, ...]
    if not _PATH_PLANNER_AVAILABLE or occ_grid is None:
        print("[UGV] Path planner unavailable — using direct waypoints")
        return [to_odom(g) for g in goals]

    if start is None:
        print("[UGV] UGV start position unknown — using direct waypoints")
        return [to_odom(g) for g in goals]

    try:
        planner = PathPlanner(occ_grid)
        start_t  = (float(start[0]), float(start[1]))
        goal_pts = [(float(g[0]), float(g[1])) for g in goals]

        raw_path = planner.plan_tour(start_t, goal_pts)
        if raw_path:
            return [to_odom(p) for p in raw_path]
        else:
            print("[UGV] RRT* returned empty path — using direct waypoints")
            return [to_odom(g) for g in goals]
    except Exception as e:
        print(f"[UGV] Path planning error: {e} — using direct waypoints")
        return [to_odom(g) for g in goals]


def _get_ugv_odom_offset(ugv_world_pos: list) -> tuple:
    """
    Compute (offset_x, offset_y) to convert world-frame coords to UGV odometry frame.

    ArUco detections are in Webots world frame.
    UGV goto() navigates in odometry frame (starts at 0,0 at boot).
    We resolve this by:
      1. Fetching the UGV's current odometry position from burger_controller
      2. We know the UGV's world position from ArUco
      3. offset = world_pos - odom_pos  →  odom_target = world_target - offset
    """
    try:
        import websocket as _ws
        w = _ws.WebSocket()
        w.connect("ws://127.0.0.1:8766")
        w.settimeout(2.0)
        w.send(json.dumps({"type": "telemetry"}))
        tel = json.loads(w.recv())
        w.close()
        odom = tel.get("position", [0.0, 0.0, 0.0])
        ox, oy = odom[0], odom[1]
        wx, wy = float(ugv_world_pos[0]), float(ugv_world_pos[1])
        offset_x = wx - ox
        offset_y = wy - oy
        print(f"[UGV] Frame offset: world({wx:.2f},{wy:.2f}) - odom({ox:.2f},{oy:.2f})"
              f" = ({offset_x:.2f},{offset_y:.2f})")
        return offset_x, offset_y
    except Exception as e:
        print(f"[UGV] Could not fetch UGV odometry for frame offset: {e} — using (0,0)")
        return 0.0, 0.0


def _world_to_odom(world_pt: list, offset_x: float, offset_y: float) -> dict:
    """Convert a world-frame [x, y, ...] point to UGV odometry frame waypoint."""
    return {"x": float(world_pt[0]) - offset_x, "y": float(world_pt[1]) - offset_y}


def run_ugv(ugv: UGVIntent, det: DetectionState) -> dict:
    """Compute UGV waypoints from detections and dispatch to UGVAgent."""
    ugv_pos   = det.ugv
    target_pos = det.target
    occ_grid  = det.occupancy_grid

    print(f"\n[UGV] Task: {ugv.type}  ({ugv.description})")
    print(f"[UGV] UGV at {ugv_pos}  target at {target_pos}")

    # Compute world→odometry frame offset using ArUco UGV position + live odometry
    if ugv_pos is not None:
        _odom_offset_x, _odom_offset_y = _get_ugv_odom_offset(ugv_pos)
    else:
        _odom_offset_x, _odom_offset_y = 0.0, 0.0
        print("[UGV] UGV world position unknown — frame offset cannot be computed")

    if ugv.type == "wait":
        print("[UGV] Task type 'wait' — UGV stays in place")
        return {"skipped": True, "reason": "wait"}

    # Determine which goals to visit
    goals: list[list] = []

    if ugv.type == "navigate_to_target":
        if target_pos is None:
            print("[UGV] Target not found — UGV cannot navigate to it")
            return {"skipped": True, "reason": "target_not_found"}
        goals = [target_pos]

    elif ugv.type == "navigate_to_ugv":
        # Rendezvous: another UGV/robot drives to the UGV's detected position.
        # In a single-UGV setup this is a no-op; kept for multi-robot extension.
        if ugv_pos is None:
            print("[UGV] UGV position not found")
            return {"skipped": True, "reason": "ugv_not_found"}
        goals = [ugv_pos]

    elif ugv.type == "patrol":
        for pos in [ugv_pos, target_pos]:
            if pos is not None:
                goals.append(pos)
        if not goals:
            print("[UGV] No positions found — cannot patrol")
            return {"skipped": True, "reason": "no_positions"}

    else:
        # Unknown type — fall back to navigate_to_target
        print(f"[UGV] Unknown ugv task type '{ugv.type}' — trying navigate_to_target")
        if target_pos:
            goals = [target_pos]
        else:
            return {"skipped": True, "reason": "unknown_task_and_no_target"}

    waypoints = _plan_waypoints(ugv_pos, goals, occ_grid,
                                offset_x=_odom_offset_x, offset_y=_odom_offset_y)
    print(f"[UGV] {len(waypoints)} waypoints planned")

    if not waypoints:
        return {"success": False, "reason": "no_path"}

    # Send the frame offset too, so UGVAgent can save the driven path in
    # world frame (odom + offset) and it lines up with the obstacle map.
    task = {
        "type":        "navigate",
        "waypoints":   waypoints,
        "odom_offset": [_odom_offset_x, _odom_offset_y],
    }
    try:
        ws = _connect_ws(UGV_AGENT_URI, "UGV", retries=5)
        ws.settimeout(3600.0)
        ws.send(json.dumps(task))
        result = json.loads(ws.recv())
        ws.close()
        print(f"[UGV] Done: {result}")
        # Hand the planned waypoints back in world frame so the caller can
        # draw them on the map (waypoints themselves are in odom frame).
        result["waypoints_world"] = [
            [w["x"] + _odom_offset_x, w["y"] + _odom_offset_y] for w in waypoints
        ]
        return result
    except Exception as e:
        print(f"[UGV] Not available: {e}")
        return {
            "error": str(e),
            "waypoints_world": [
                [w["x"] + _odom_offset_x, w["y"] + _odom_offset_y] for w in waypoints
            ],
        }


# ══════════════════════════════════════════════════════════════════════════════
# OrchestratorAgent
# ══════════════════════════════════════════════════════════════════════════════

class OrchestratorAgent:
    """
    Receives one natural-language mission command.
    Splits it into UAV + UGV sub-tasks and dispatches them sequentially:
      1. UAVAgent scans and localises markers
      2. UGVAgent navigates using discovered positions
    """

    def __init__(self, ollama_model: str = OLLAMA_MODEL):
        self._ollama = OllamaClient(model=ollama_model)
        self._det    = DetectionState()
        self._stop   = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self):
        """Start background mapper telemetry poller."""
        self._thread = threading.Thread(
            target=_mapper_poller, args=(self._det, self._stop), daemon=True
        )
        self._thread.start()
        print("[ORCH] Mapper poller started")

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5.0)

    # ── Core: handle one combined command ────────────────────────────────────

    def handle_command(self, user_text: str) -> dict:
        print(f"\n[ORCH] Command: {user_text!r}")

        # Parse intent
        if not self._ollama.is_available():
            print("[ORCH] Ollama unavailable — using defaults")
            intent = MissionIntent()
        else:
            print(f"[ORCH] Parsing with {OLLAMA_MODEL}...")
            intent = parse_mission_intent(self._ollama, user_text)

        print(
            f"[ORCH] UAV: mode={intent.uav.mode}  "
            f"area={intent.uav.area_x}×{intent.uav.area_y}  "
            f"alt={intent.uav.altitude}  strip={intent.uav.strip_width}"
        )
        print(
            f"[ORCH] UGV: type={intent.ugv.type}  "
            f"({intent.ugv.description})"
        )

        # ── Phase 1: UAV scan ────────────────────────────────────────────────
        uav_result: dict | list
        if intent.uav.mode == "parametric":
            uav_result = run_uav_parametric(intent.uav, self._det)
        else:
            uav_result = run_uav_goal_driven(intent.uav, self._det)

        print(f"\n[ORCH] UAV phase complete. Detections: {self._det.summary()}")

        # ── Save map after UAV scan ──────────────────────────────────────────
        self._save_map()

        # ── Phase 2: UGV navigation ──────────────────────────────────────────
        ugv_result = run_ugv(intent.ugv, self._det)

        # ── Re-save map AFTER the UGV has driven ─────────────────────────────
        # The first save above happens before the UGV moves, so it can't
        # contain the driven path or the waypoints. Saving again here picks up
        # ugv_path.npy / ugv_waypoints.npy written by UGVAgent.
        self._save_map(waypoints=ugv_result.get("waypoints_world") if
                       isinstance(ugv_result, dict) else None)

        return {
            "command":    user_text,
            "uav_task":   vars(intent.uav),
            "ugv_task":   vars(intent.ugv),
            "uav_result": uav_result,
            "ugv_result": ugv_result,
            "detections": self._det.summary(),
        }

    # ── Map save ─────────────────────────────────────────────────────────────

    def _save_map(self, waypoints: Optional[list] = None):
        """
        Save occupancy grid + detections to map_data.npz.

        Called twice per mission: once after the UAV scan (no UGV path yet),
        and again after the UGV has driven, which is when ugv_path.npy and
        ugv_waypoints.npy exist and the driven path can be included.

        waypoints: planned waypoints in WORLD frame, drawn on the map plot.
        """
        if not _visualizer_available:
            print("[ORCH] visualizer not available — skipping map save")
            return

        occ_grid   = self._det.occupancy_grid
        ugv_pos    = self._det.ugv
        target_pos = self._det.target

        state = _SharedState()
        state.set("occupancy_grid",  occ_grid)
        state.set("ugv_detected",    ugv_pos)
        state.set("target_detected", target_pos)
        if waypoints:
            state.set("safe_waypoints", waypoints)
            print(f"[ORCH] Saving map with {len(waypoints)} UGV waypoints")

        broadcaster = _StateBroadcaster()
        broadcaster.save_map(state)

    # ── Interactive CLI ───────────────────────────────────────────────────────

    def run_cli(self):
        print("\n" + "═" * 62)
        print("  OrchestratorAgent — UAV + UGV mission planner")
        print(f"  Model: {OLLAMA_MODEL}   ('quit' to exit)")
        print("═" * 62 + "\n")
        while True:
            try:
                text = input("Mission> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n[ORCH] Exiting.")
                break
            if not text:
                continue
            if text.lower() in ("quit", "exit", "q"):
                break
            try:
                result = self.handle_command(text)
                print(f"\n[ORCH] Result:\n{json.dumps(result, indent=2)}")
            except Exception as e:
                print(f"[ORCH] Error: {e}")

    # ── WebSocket server ──────────────────────────────────────────────────────

    def run_server(self):
        asyncio.run(self._start_ws_server())

    async def _start_ws_server(self):
        async with websockets.serve(
            self._ws_handler, "0.0.0.0", AGENT_SERVER_PORT
        ):
            print(f"[ORCH] WS server on ws://0.0.0.0:{AGENT_SERVER_PORT}")
            await asyncio.Future()

    async def _ws_handler(self, ws):
        addr = ws.remote_address
        print(f"[ORCH] Client connected: {addr}")
        try:
            async for raw in ws:
                try:
                    payload = json.loads(raw)
                    text    = payload.get("command", raw)
                except Exception:
                    text = raw
                loop   = asyncio.get_event_loop()
                result = await loop.run_in_executor(None, self.handle_command, text)
                await ws.send(json.dumps(result))
        except websockets.exceptions.ConnectionClosed:
            print(f"[ORCH] Client disconnected: {addr}")


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="UAV+UGV mission orchestrator with LLM")
    parser.add_argument("--server",  action="store_true",
                        help=f"WS server on port {AGENT_SERVER_PORT}")
    parser.add_argument("--command", "-c", metavar="TEXT",
                        help="Run single command and exit")
    parser.add_argument("--model",   default=OLLAMA_MODEL,
                        help=f"Ollama model (default: {OLLAMA_MODEL})")
    parser.add_argument("--no-llm",  action="store_true",
                        help="Skip LLM — run default parametric scan, UGV to target")
    args = parser.parse_args()

    agent = OrchestratorAgent(ollama_model=args.model)
    agent.start()

    try:
        if args.no_llm:
            print("[ORCH] --no-llm: default parametric scan + navigate_to_target")
            intent = MissionIntent()   # all defaults
            uav_result = run_uav_parametric(intent.uav, agent._det)
            ugv_result = run_ugv(intent.ugv, agent._det)
            print(json.dumps({"uav": uav_result, "ugv": ugv_result}, indent=2))

        elif args.command:
            result = agent.handle_command(args.command)
            print(f"\n[ORCH] Result:\n{json.dumps(result, indent=2)}")

        elif args.server:
            agent.run_server()

        else:
            agent.run_cli()

    except KeyboardInterrupt:
        print("\n[ORCH] Interrupted.")
    finally:
        agent.stop()


if __name__ == "__main__":
    main()