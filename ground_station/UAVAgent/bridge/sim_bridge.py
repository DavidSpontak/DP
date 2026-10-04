"""
SimBridge
=========
Implements DroneInterface for Webots simulation.
Communicates with mini3pro.py via WebSocket (existing bridge protocol).

The mini3pro.py controller handles:
  - Low-level PID loops (altitude, attitude, position)
  - Sensor reading (GPS, IMU, ToF, camera)
  - Motor mixing

SimBridge handles:
  - Mission command encoding/decoding
  - State polling
  - Blocking until actions complete
"""

import json
import math
import time
import threading
import websocket

from .drone_interface import DroneInterface, DroneState

CMD_URI = "ws://127.0.0.1:8765"
TEL_URI = "ws://127.0.0.1:8768"

ARRIVED_DIST   = 0.15   # m — close enough to waypoint
ARRIVED_ALT    = 0.10   # m — close enough to target altitude
YAW_TOL        = 0.05   # rad — close enough to target heading
POLL_INTERVAL  = 0.05   # s — telemetry poll rate


class SimBridge(DroneInterface):
    """
    Webots simulation bridge.
    Sends mission items one at a time and polls telemetry for completion.
    """

    def __init__(self):
        self._cmd_ws           = None
        self._tel_ws           = None
        self._state            = DroneState()
        self._lock             = threading.Lock()
        self._running          = False
        self._poller           = None
        self._aruco_detections = {}  # ugv/target positions from ArUco

    def connect(self) -> bool:
        print("[SimBridge] Connecting to Webots...")
        deadline = time.time() + 120.0
        while time.time() < deadline:
            try:
                self._cmd_ws = websocket.WebSocket()
                self._cmd_ws.connect(CMD_URI)
                self._tel_ws = websocket.WebSocket()
                self._tel_ws.connect(TEL_URI)
                self._tel_ws.settimeout(0.5)
                self._running = True
                self._poller = threading.Thread(
                    target=self._poll_telemetry, daemon=True)
                self._poller.start()
                print("[SimBridge] Connected")
                return True
            except Exception as e:
                self._running = False
                print(f"[SimBridge] Waiting for Webots... ({e})")
                time.sleep(3.0)
        print("[SimBridge] Connection failed")
        return False


    def _send(self, payload: dict) -> None:
        with self._lock:
            try:
                self._cmd_ws.send(json.dumps(payload))
            except Exception:
                # Reconnect and retry
                print("[SimBridge] Command channel lost — reconnecting...")
                try:
                    self._cmd_ws = websocket.WebSocket()
                    self._cmd_ws.connect(CMD_URI)
                    self._cmd_ws.send(json.dumps(payload))
                    print("[SimBridge] Reconnected")
                except Exception as e:
                    print(f"[SimBridge] Reconnect failed: {e}")

    def _poll_telemetry(self):
        """Background thread — keeps DroneState fresh."""
        while self._running:
            try:
                raw = self._tel_ws.recv()
                t   = json.loads(raw)
                pos = t.get("position", [0, 0, 0])
                with self._lock:
                    self._state.x        = pos[0]
                    self._state.y        = pos[1]
                    self._state.z        = pos[2]
                    self._state.altitude = t.get("altitude", pos[2])
                    self._state.yaw      = t.get("yaw", 0.0)
                    self._state.state    = t.get("state", "idle")
                    self._state.airborne = pos[2] > 0.15
            except websocket.WebSocketTimeoutException:
                continue
            except Exception:
                time.sleep(0.1)

    def get_state(self) -> DroneState:
        with self._lock:
            s = self._state
            return DroneState(
                x=s.x, y=s.y, z=s.z, yaw=s.yaw,
                altitude=s.altitude, state=s.state, airborne=s.airborne
            )

    def _wait_done(self, timeout: float) -> bool:
        """Wait until drone reports done state."""
        deadline = time.time() + timeout
        # First wait for state to leave done/idle (command accepted)
        while time.time() < deadline:
            state = self.get_state().state
            if state not in ("done", "idle"):
                break
            time.sleep(POLL_INTERVAL)
        else:
            print(f"[SimBridge] Timeout waiting for command acceptance")
            return False
        # Then wait for done
        while time.time() < deadline:
            if self.get_state().state == "done":
                return True
            time.sleep(POLL_INTERVAL)
        print(f"[SimBridge] Timeout waiting for done")
        return False

    def takeoff(self, altitude: float = 1.5, timeout: float = 60.0) -> bool:
        self._send({"type": "takeoff", "altitude": altitude})
        return self._wait_done(timeout)

    def land(self, timeout: float = 30.0) -> bool:
        self._send({"type": "land"})
        return self._wait_done(timeout)

    def goto(self, x: float, y: float, timeout: float = 60.0) -> bool:
        self._send({"type": "goto", "x": x, "y": y})
        return self._wait_done(timeout)

    def goto_relative(self, dx: float, dy: float, timeout: float = 60.0) -> bool:
        self._send({"type": "goto_relative", "dx": dx, "dy": dy})
        return self._wait_done(timeout)

    def get_telemetry(self) -> dict:
        with self._lock:
            tel = {
                "position": [self._state.x, self._state.y, self._state.z],
                "altitude": self._state.altitude,
                "yaw":      self._state.yaw,
                "state":    self._state.state,
                "aruco_detections": dict(self._aruco_detections),
            }
        return tel

    def update_aruco(self, ugv=None, target=None):
        """Called by UAVAgent when mapper reports new ArUco detections."""
        with self._lock:
            if ugv:
                self._aruco_detections["ugv"] = ugv
            if target:
                self._aruco_detections["target"] = target

    def turn(self, heading_deg: float, timeout: float = 15.0) -> bool:
        self._send({"type": "turn", "heading": heading_deg})
        return self._wait_done(timeout)

    def set_altitude(self, altitude: float, timeout: float = 15.0) -> bool:
        self._send({"type": "takeoff", "altitude": altitude})
        return self._wait_done(timeout)

    def set_mapping_active(self, active: bool) -> None:
        self._send({"type": "map_start" if active else "map_stop"})
        time.sleep(0.2)


    def disconnect(self) -> None:
        self._running = False
        if self._cmd_ws:
            try: self._cmd_ws.close()
            except: pass
        if self._tel_ws:
            try: self._tel_ws.close()
            except: pass
        print("[SimBridge] Disconnected")