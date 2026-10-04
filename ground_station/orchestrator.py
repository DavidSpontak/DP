"""
orchestrator.py
===============
Mission coordinator for the UAV+UGV mapping system.

Sends mission tasks to UAVAgent via WebSocket.
Sends occupancy grid to UGVAgent for autonomous navigation.
"""

import os
import sys
import json
import time
import argparse
import threading
import websocket
import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

try:
    import sys as _sys, os as _os
    _sys.path.insert(0, _os.path.join(_os.path.dirname(__file__), "mapping"))
    from visualizer import StateBroadcaster
    _visualizer_available = True
except ImportError:
    _visualizer_available = False
    class StateBroadcaster:
        def __init__(self, *a, **kw): pass
        def broadcast(self, *a, **kw): pass
        def save_map(self, *a, **kw): pass
        def reset_for_mission(self, *a, **kw): pass

# ── Config ────────────────────────────────────────────────────────────────────
SLAM_TELEMETRY_URI  = "ws://127.0.0.1:8771"
SCAN_ALTITUDE    = 2.0
SCAN_AREA_X      = 5.0
SCAN_AREA_Y      = 4.0
SCAN_STRIP_WIDTH = 1.5

# ── SLAM Client ───────────────────────────────────────────────────────────────
class SLAMClient:
    def __init__(self):
        self._tel_ws = None

    def connect(self):
        self._tel_ws = websocket.WebSocket()
        self._tel_ws.connect(SLAM_TELEMETRY_URI)
        self._tel_ws.settimeout(2.0)
        print("[SLAM] Connected")

    def disconnect(self):
        if self._tel_ws:
            self._tel_ws.close()
        print("[SLAM] Disconnected")

    def get_telemetry(self) -> dict:
        try:
            raw = self._tel_ws.recv()
            if not raw:
                return {}
            return json.loads(raw)
        except websocket.WebSocketTimeoutException:
            return {}
        except Exception as e:
            print(f"[SLAM] Telemetry error: {e}")
            return {}


def run_slam_poller(slam_client, state, running_flag):
    while running_flag[0]:
        t = slam_client.get_telemetry()
        if t:
            if t.get("occupancy_grid"):
                state.set("occupancy_grid", t["occupancy_grid"])
            elif "occupancy_grid" in t and t["occupancy_grid"] is None:
                state.set("occupancy_grid", None)
            if t.get("ugv_detected"):
                state.set("ugv_detected", t["ugv_detected"])
            if t.get("target_detected"):
                state.set("target_detected", t["target_detected"])


def run_broadcaster(broadcaster, state, running_flag, interval=0.2):
    while running_flag[0]:
        broadcaster.broadcast(state)
        time.sleep(interval)


# ── Shared state ──────────────────────────────────────────────────────────────
class SharedState:
    def __init__(self):
        self._lock = threading.Lock()
        self._data = {
            "slam_position":   [0.0, 0.0, 0.0],
            "slam_map_points": [],
            "slam_tracking":   False,
            "occupancy_grid":  None,
            "ugv_detected":    None,
            "target_detected": None,
            "drone_position":  [0.0, 0.0, 0.0],
            "drone_altitude":  0.0,
            "drone_status":    "idle",
            "ugv_position":    [0.0, 0.0, 0.0],
            "ugv_status":      "idle",
        }

    def get(self, key, default=None):
        with self._lock:
            val = self._data.get(key, default)
            return val.copy() if isinstance(val, (list, dict)) else val

    def set(self, key, value):
        with self._lock:
            self._data[key] = value


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Drone/UGV/SLAM orchestrator")
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--ugv-only", action="store_true")
    args = parser.parse_args()

    state = SharedState()
    slam  = SLAMClient()

    broadcaster = StateBroadcaster()
    broadcaster_running = [True]
    if args.visualize:
        threading.Thread(target=run_broadcaster,
                         args=(broadcaster, state, broadcaster_running),
                         daemon=True).start()

    slam_poller_running = [False]
    slam_poller_thread  = None
    try:
        slam.connect()
        slam_poller_running[0] = True
        slam_poller_thread = threading.Thread(
            target=run_slam_poller,
            args=(slam, state, slam_poller_running),
            daemon=True,
        )
        slam_poller_thread.start()
    except (ConnectionRefusedError, OSError) as e:
        print(f"[SLAM] Not available ({e}) — continuing without SLAM.")

    map_path = os.path.join(os.path.dirname(__file__),
                            "mapping", "output", "map_data.npz")

    if args.ugv_only:
        # ── Load existing map ─────────────────────────────────────────────────
        print(f"[ORCH] UGV-only mode — loading map from {map_path}")
        broadcaster.reset_for_mission()
        try:
            npz = np.load(map_path, allow_pickle=True)
            if "occupancy_grid" in npz.files:
                state.set("occupancy_grid", npz["occupancy_grid"].item())
                print("[ORCH] Map loaded successfully")
            else:
                print("[ORCH] ERROR: No occupancy_grid in map file")
                sys.exit(1)
        except FileNotFoundError:
            print(f"[ORCH] ERROR: Map file not found: {map_path}")
            sys.exit(1)

        # Load ArUco detections from map file
        try:
            ugv_det = npz["ugv_detected"].tolist() if "ugv_detected" in npz.files else []
            tgt_det = npz["target_detected"].tolist() if "target_detected" in npz.files else []
            ugv_world_pos    = ugv_det if len(ugv_det) >= 2 else None
            target_world_pos = tgt_det if len(tgt_det) >= 2 else None
        except Exception:
            ugv_world_pos    = None
            target_world_pos = None

    else:
        # ── Full mission ──────────────────────────────────────────────────────
        state.set("occupancy_grid", None)
        broadcaster.reset_for_mission()

        print("[ORCH] Sending scan task to UAVAgent...")
        scan_task = {
            "type":        "scan",
            "area_x":      SCAN_AREA_X,
            "area_y":      SCAN_AREA_Y,
            "altitude":    SCAN_ALTITUDE,
            "strip_width": SCAN_STRIP_WIDTH,
        }

        UAV_AGENT_PORT = 8780
        print(f"[ORCH] Connecting to UAVAgent on port {UAV_AGENT_PORT}...")
        ws = websocket.WebSocket()
        for attempt in range(10):
            try:
                ws.connect(f"ws://127.0.0.1:{UAV_AGENT_PORT}")
                break
            except Exception as e:
                print(f"[ORCH] UAVAgent not ready ({e}) — retrying in 2s...")
                time.sleep(2.0)
        else:
            print("[ORCH] ERROR: Could not connect to UAVAgent")
            sys.exit(1)

        ws.send(json.dumps(scan_task))
        print("[ORCH] Scan task sent — waiting for completion...")
        ws.settimeout(1800.0)
        result = json.loads(ws.recv())
        ws.close()
        print(f"[ORCH] Mission complete: {result}")

        ugv_world_pos    = state.get("ugv_detected")
        target_world_pos = state.get("target_detected")

    # ── ArUco results ─────────────────────────────────────────────────────────
    if ugv_world_pos:
        print(f"[ORCH] ArUco UGV: ({ugv_world_pos[0]:.2f}, {ugv_world_pos[1]:.2f})")
    else:
        print("[ORCH] No ArUco UGV detection")
    if target_world_pos:
        print(f"[ORCH] ArUco target: ({target_world_pos[0]:.2f}, {target_world_pos[1]:.2f})")
    else:
        print("[ORCH] No ArUco target detection")

    # ── Send navigate task to UGVAgent ────────────────────────────────────────
    grid_dict = state.get("occupancy_grid")
    if grid_dict:
        UGV_AGENT_PORT = 8781
        print(f"[ORCH] Connecting to UGVAgent on port {UGV_AGENT_PORT}...")
        try:
            ugv_ws = websocket.WebSocket()
            ugv_ws.connect(f"ws://127.0.0.1:{UGV_AGENT_PORT}")
            ugv_ws.send(json.dumps({
                "type":           "navigate",
                "occupancy_grid": grid_dict,
                "ugv_position":   ugv_world_pos,
                "target":         target_world_pos,
            }))
            print("[ORCH] Navigate task sent — waiting for UGV to complete...")
            ugv_ws.settimeout(3600.0)
            ugv_result = json.loads(ugv_ws.recv())
            ugv_ws.close()
            print(f"[ORCH] UGV navigation complete: {ugv_result}")
        except Exception as e:
            print(f"[ORCH] UGVAgent not available ({e}) — skipping UGV phase")
    else:
        print("[ORCH] No occupancy grid — UGV will not move")

    # ── Done ──────────────────────────────────────────────────────────────────
    slam_poller_running[0] = False
    if slam_poller_thread:
        slam_poller_thread.join(timeout=3.0)
        slam.disconnect()

    if args.visualize:
        broadcaster_running[0] = False

    if not args.ugv_only:
        broadcaster.save_map(state)

    print("[ORCH] Mission complete.")