"""
RealBridge
==========
Implements DroneInterface for a real DJI Mini 3 Pro, via the UAV Bridge
Android app running on a tablet/phone cabled to the RC.

Architecture
------------
    orchestrator / agent.py
            │  DroneInterface
    RealBridge  (this file)
            │  WebSocket over WiFi
    UAV Bridge app  (Kotlin, on the tablet)
            │  USB
    DJI RC-N1  ──radio──  Mini 3 Pro

The app is deliberately thin. It exposes velocity primitives and telemetry;
all waypoint logic lives here, the same way ugv_bridge.goto() is built on
burger_controller's move()/stop(). That is not an accident of convenience:
the Mini 3 Pro has no usable indoor position of its own, so whatever does
know where the drone is (ArUco markers, UWB beacons) lives on this machine,
and the control loop has to be here too.

Ports mirror mini3pro.py so this class stays close to SimBridge:
    8765  commands
    8768  telemetry

Position
--------
MSDK gives attitude, altitude, velocity and battery, but NOT a world-frame
XY position indoors — there is no GPS and no exposed VPS estimate. Before
goto() will work you must supply a position source:

    bridge.set_position_source(my_localiser)   # -> (x, y) or None

where my_localiser() returns the drone's current world position in metres.
Without it goto() refuses to run rather than flying blind.
"""

import json
import math
import threading
import time

import websocket

from .drone_interface import DroneInterface, DroneState


# ── Tuning ───────────────────────────────────────────────────────────────────

ARRIVED_DIST   = 0.25   # m   — close enough to a waypoint
ARRIVED_ALT    = 0.15   # m   — close enough to target altitude
YAW_TOL        = 3.0    # deg — close enough to target heading

MAX_SPEED      = 1.0    # m/s — horizontal cap
MAX_CLIMB      = 0.5    # m/s — vertical cap
MAX_YAW_RATE   = 45.0   # deg/s

KP_XY          = 0.8    # proportional gain, position error -> velocity
KP_Z           = 0.8
KP_YAW         = 1.5

# The app zeroes the setpoint if it hears nothing for 500 ms, so the loop
# must tick comfortably faster than that.
POLL_INTERVAL  = 0.1    # s  — 10 Hz


class RealBridge(DroneInterface):
    """Real DJI Mini 3 Pro bridge, talking to the UAV Bridge Android app."""

    def __init__(self, host: str = "192.168.1.50",
                 cmd_port: int = 8765, tel_port: int = 8768):
        self._host     = host
        self._cmd_uri  = f"ws://{host}:{cmd_port}"
        self._tel_uri  = f"ws://{host}:{tel_port}"
        self._cmd_ws   = None
        self._tel_ws   = None
        self._state    = DroneState()
        self._tel_raw  = {}
        self._lock     = threading.Lock()
        self._running  = False
        self._poller   = None
        self._position_source = None
        self._aruco_detections = {}

    # ── Position source ───────────────────────────────────────────────────────

    def set_position_source(self, fn) -> None:
        """
        Register the thing that knows where the drone is.

        fn() must return (x, y) in world metres, or None when it has no fix
        (no marker in view, beacon dropout). goto() treats None as "hold" and
        will time out rather than guess.
        """
        self._position_source = fn

    def telemetry_position(self):
        """
        Position taken from the telemetry stream itself.

        Works as a position source when whatever is on the other end already
        knows where the drone is. Webots does, so this is how you drive the
        simulation through the real-hardware code path. The Android bridge
        deliberately reports nulls, so against real hardware this returns
        None and you must supply beacon localisation instead.
        """
        with self._lock:
            pos = self._tel_raw.get("position")
        if pos and len(pos) >= 2 and pos[0] is not None and pos[1] is not None:
            return (float(pos[0]), float(pos[1]))
        return None

    def _position(self):
        if self._position_source is None:
            return None
        try:
            return self._position_source()
        except Exception as e:
            print(f"[RealBridge] Position source raised: {e}")
            return None

    # ── Connection ────────────────────────────────────────────────────────────

    def connect(self) -> bool:
        print(f"[RealBridge] Connecting to bridge app at {self._host}...")
        deadline = time.time() + 60.0
        while time.time() < deadline:
            try:
                self._cmd_ws = websocket.WebSocket()
                self._cmd_ws.connect(self._cmd_uri)
                self._cmd_ws.settimeout(5.0)

                self._tel_ws = websocket.WebSocket()
                self._tel_ws.connect(self._tel_uri)
                self._tel_ws.settimeout(0.5)

                self._running = True
                self._poller = threading.Thread(
                    target=self._poll_telemetry, daemon=True)
                self._poller.start()

                reply = self._send({"type": "ping"})
                if not reply.get("ok"):
                    print(f"[RealBridge] Bridge responded but not ready: {reply}")
                print("[RealBridge] Connected")
                return True
            except Exception as e:
                self._running = False
                print(f"[RealBridge] Waiting for bridge app... ({e})")
                time.sleep(3.0)
        print("[RealBridge] Connection failed — is the app running and on the same network?")
        return False

    def disconnect(self) -> None:
        try:
            self.stop()
        except Exception:
            pass
        self._running = False
        for ws in (self._cmd_ws, self._tel_ws):
            if ws:
                try:
                    ws.close()
                except Exception:
                    pass
        print("[RealBridge] Disconnected")

    # ── Transport ─────────────────────────────────────────────────────────────

    def _send(self, payload: dict) -> dict:
        """Send a command and return the app's reply."""
        with self._lock:
            try:
                self._cmd_ws.send(json.dumps(payload))
                return json.loads(self._cmd_ws.recv())
            except Exception as e:
                print(f"[RealBridge] Command channel lost ({e}) — reconnecting...")
                try:
                    self._cmd_ws = websocket.WebSocket()
                    self._cmd_ws.connect(self._cmd_uri)
                    self._cmd_ws.settimeout(5.0)
                    self._cmd_ws.send(json.dumps(payload))
                    return json.loads(self._cmd_ws.recv())
                except Exception as e2:
                    print(f"[RealBridge] Reconnect failed: {e2}")
                    return {"ok": False, "error": str(e2)}

    def _poll_telemetry(self):
        """Background thread — keeps DroneState fresh from the push stream."""
        while self._running:
            try:
                t = json.loads(self._tel_ws.recv())
                pos = self._position()
                with self._lock:
                    self._tel_raw = t
                    self._state.z        = t.get("altitude", 0.0)
                    self._state.altitude = t.get("altitude", 0.0)
                    self._state.yaw      = t.get("yaw", 0.0)
                    self._state.state    = t.get("state", "idle")
                    self._state.airborne = bool(t.get("airborne", False))
                    vel = t.get("velocity", [0.0, 0.0, 0.0])
                    self._state.vx, self._state.vy = vel[0], vel[1]
                    if pos is not None:
                        self._state.x, self._state.y = pos[0], pos[1]
            except websocket.WebSocketTimeoutException:
                continue
            except Exception:
                time.sleep(0.1)

    def get_state(self) -> DroneState:
        with self._lock:
            s = self._state
            return DroneState(
                x=s.x, y=s.y, z=s.z, yaw=s.yaw, vx=s.vx, vy=s.vy,
                altitude=s.altitude, state=s.state, airborne=s.airborne,
            )

    def get_telemetry(self) -> dict:
        with self._lock:
            tel = dict(self._tel_raw)
            tel["aruco_detections"] = dict(self._aruco_detections)
            return tel

    def update_aruco(self, ugv=None, target=None) -> None:
        with self._lock:
            if ugv:
                self._aruco_detections["ugv"] = ugv
            if target:
                self._aruco_detections["target"] = target

    # ── Primitives ────────────────────────────────────────────────────────────

    def move(self, vx: float = 0.0, vy: float = 0.0,
             vz: float = 0.0, yaw_rate: float = 0.0) -> dict:
        """Raw velocity command. World frame, m/s, yaw_rate in deg/s."""
        return self._send({
            "type": "move", "vx": vx, "vy": vy, "vz": vz, "yaw_rate": yaw_rate,
        })

    def stop(self) -> dict:
        return self._send({"type": "stop"})

    def enable_virtual_stick(self) -> bool:
        r = self._send({"type": "enable_vs"})
        if not r.get("ok"):
            print(f"[RealBridge] Virtual stick enable failed: {r.get('error')}")
        return bool(r.get("ok"))

    def disable_virtual_stick(self) -> bool:
        return bool(self._send({"type": "disable_vs"}).get("ok"))

    # ── Flight ────────────────────────────────────────────────────────────────

    def takeoff(self, altitude: float = 1.5, timeout: float = 60.0) -> bool:
        r = self._send({"type": "takeoff"})
        if not r.get("ok"):
            print(f"[RealBridge] Takeoff rejected: {r.get('error')}")
            return False

        # DJI's auto-takeoff climbs to its own default height; close the rest
        # of the gap ourselves once airborne.
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.get_state().airborne:
                break
            time.sleep(POLL_INTERVAL)
        else:
            print("[RealBridge] Timed out waiting for airborne")
            return False

        if not self.enable_virtual_stick():
            return False
        return self.set_altitude(altitude, timeout=max(10.0, deadline - time.time()))

    def land(self, timeout: float = 60.0) -> bool:
        self.stop()
        self.disable_virtual_stick()
        r = self._send({"type": "land"})
        if not r.get("ok"):
            print(f"[RealBridge] Land rejected: {r.get('error')}")
            return False

        deadline = time.time() + timeout
        while time.time() < deadline:
            if not self.get_state().airborne:
                return True
            time.sleep(POLL_INTERVAL)
        print("[RealBridge] Timed out waiting for landing")
        return False

    def set_altitude(self, altitude: float, timeout: float = 30.0) -> bool:
        """Climb or descend to altitude, holding XY."""
        deadline = time.time() + timeout
        try:
            while time.time() < deadline:
                err = altitude - self.get_state().altitude
                if abs(err) < ARRIVED_ALT:
                    self.move()           # zero setpoint, hold
                    return True
                vz = _clamp(KP_Z * err, -MAX_CLIMB, MAX_CLIMB)
                self.move(vz=vz)
                time.sleep(POLL_INTERVAL)
        finally:
            self.move()
        print(f"[RealBridge] Altitude timeout (wanted {altitude:.2f} m)")
        return False

    def goto(self, x: float, y: float, timeout: float = 60.0) -> bool:
        """
        Fly to world (x, y), holding altitude.

        Closed loop on this machine: read position, compute a velocity, send
        it, repeat at 10 Hz. Identical in shape to ugv_bridge.goto(), and for
        the same reason — the aircraft only accepts velocities.
        """
        if self._position_source is None:
            print("[RealBridge] goto() needs a position source — "
                  "call set_position_source() first. Refusing to fly blind.")
            return False

        deadline  = time.time() + timeout
        lost_since = None

        try:
            while time.time() < deadline:
                pos = self._position()

                if pos is None:
                    # No fix. Hold position rather than coasting on a stale
                    # estimate; give up if it doesn't come back.
                    self.move()
                    if lost_since is None:
                        lost_since = time.time()
                    elif time.time() - lost_since > 5.0:
                        print("[RealBridge] Position lost for 5 s — aborting goto")
                        return False
                    time.sleep(POLL_INTERVAL)
                    continue
                lost_since = None

                dx = x - pos[0]
                dy = y - pos[1]
                dist = math.hypot(dx, dy)

                if dist < ARRIVED_DIST:
                    self.move()
                    return True

                # Proportional, capped, and scaled so the direction is
                # preserved when the cap bites.
                speed = min(KP_XY * dist, MAX_SPEED)
                vx = speed * dx / dist
                vy = speed * dy / dist
                self.move(vx=vx, vy=vy)
                time.sleep(POLL_INTERVAL)
        finally:
            self.move()

        print(f"[RealBridge] goto timeout at ({x:.2f}, {y:.2f})")
        return False

    def goto_relative(self, dx: float, dy: float, timeout: float = 60.0) -> bool:
        pos = self._position()
        if pos is None:
            print("[RealBridge] goto_relative() needs a position fix")
            return False
        return self.goto(pos[0] + dx, pos[1] + dy, timeout)

    def turn(self, heading_deg: float, timeout: float = 20.0) -> bool:
        """Yaw to a world heading, in degrees."""
        deadline = time.time() + timeout
        try:
            while time.time() < deadline:
                current = self.get_telemetry().get("heading_deg", 0.0)
                err = _wrap180(heading_deg - current)
                if abs(err) < YAW_TOL:
                    self.move()
                    return True
                rate = _clamp(KP_YAW * err, -MAX_YAW_RATE, MAX_YAW_RATE)
                self.move(yaw_rate=rate)
                time.sleep(POLL_INTERVAL)
        finally:
            self.move()
        print(f"[RealBridge] Turn timeout (wanted {heading_deg:.1f} deg)")
        return False

    # ── Mapping ───────────────────────────────────────────────────────────────

    def set_mapping_active(self, active: bool) -> None:
        """
        On real hardware the ToF array is its own ESP32 streaming straight to
        the ground station, so this does not go through the drone at all.
        Wire it to whatever gates mapper.py.
        """
        print(f"[RealBridge] Mapping {'started' if active else 'stopped'}")


# ── Helpers ──────────────────────────────────────────────────────────────────

def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _wrap180(deg: float) -> float:
    """Wrap to [-180, 180] so the drone turns the short way round."""
    return (deg + 180.0) % 360.0 - 180.0


def get_bridge(sim: bool = True, **kwargs) -> DroneInterface:
    """Factory — returns the appropriate bridge for sim or real deployment."""
    if sim:
        from .sim_bridge import SimBridge
        return SimBridge()
    return RealBridge(**kwargs)