"""
mini3pro.py — Pure UAV Controller
===================================
Handles low-level drone control only:
  - Motor PID loops (altitude, position, attitude, yaw)
  - Sensor reading
  - Camera streaming
  - Mission commands (one at a time from SimBridge/UAVAgent)
  - Streaming velocity commands (from RealBridge, mirroring DJI virtual stick)

Two command styles share the socket.

MISSION commands are one-at-a-time and blocking. SimBridge sends one, waits
for state "done", sends the next:
  {"type": "takeoff", "altitude": 1.5}
  {"type": "goto",    "x": 2.0, "y": 1.5}
  {"type": "turn",    "heading": 90.0}
  {"type": "land"}
  {"type": "map_start"} / {"type": "map_stop"}

STREAMING commands are continuous and non-blocking, and exist so RealBridge
can drive this simulation exactly as it drives the real aircraft through the
Android bridge — same closed loop, same code path, real physics underneath:
  {"type": "move", "vx": 0.5, "vy": 0.0, "vz": 0.0, "yaw_rate": 0.0}
  {"type": "stop"}
  {"type": "ping"} / {"type": "enable_vs"} / {"type": "disable_vs"}

Velocities are world-frame m/s; yaw_rate is deg/s, positive clockwise.
Like DJI's virtual stick, `move` has a watchdog: stop sending and the drone
reverts to holding position rather than coasting on the last command.

Every command receives a JSON reply, matching the Android bridge's protocol.

Reports state via telemetry:
  {"state": "idle"}      — ready for next mission command
  {"state": "flying"}    — executing a mission command
  {"state": "done"}      — mission command complete
  {"state": "velocity"}  — under streaming velocity control

Position estimation is GPS-only. The accelerometer-based velocity prediction
that used to be fused in here has been removed: it had no counterpart on the
real aircraft, where position comes from external localisation (ultrasonic
beacons) and velocity comes from MSDK. The inertial unit is still used for
attitude, which MSDK does provide.
"""

import math
import json
import threading
import asyncio
import numpy as np

try:
    import websockets
    _ws_available = True
except ImportError:
    _ws_available = False

try:
    from controller import Robot
    _webots_available = True
except ImportError:
    _webots_available = False

try:
    from camera_stream import (start_camera_stream, update_camera_frame,
                               set_mapping_active, set_mission_step,
                               set_downward_distance, set_tof_array)
    _camera_stream_available = True
except ImportError as _e:
    print(f"[Webots] camera_stream import failed: {_e}")
    _camera_stream_available = False
    def start_camera_stream(): pass
    def update_camera_frame(*a, **kw): pass
    def set_mapping_active(*a, **kw): pass
    def set_mission_step(*a, **kw): pass
    def set_downward_distance(*a, **kw): pass
    def set_tof_array(*a, **kw): pass

# ── WebSocket ports ───────────────────────────────────────────────────────────
WS_HOST          = "127.0.0.1"
WS_CMD_PORT      = 8765
WS_TELEMETRY_PORT = 8768

# ── Flight constants ─────────────────────────────────────────────────────────
K_VERTICAL_THRUST = 85.64
ALT_VEL_KP        = 4
ALT_VEL_MAX       = 1
ALT_THRUST_K      = 3
K_ROLL_P          = 10.0
K_PITCH_P         = 6.0
K_YAW_P           = -2.0
K_YAW_D           = 2.0
YAW_SETTLED_TOL   = 0.05
YAW_SETTLED_STEPS = 80
GRAVITY           = 9.81

# ── Velocity estimator ────────────────────────────────────────────────────────
# GPS-only. Webots GPS is exact, so differentiating it gives exact velocity;
# the smoothing below only guards against single-frame jitter if GPS noise is
# ever enabled in the world file.
VEL_SMOOTH = 0.2        # 0 = raw differentiation, ->1 = heavier smoothing

# ── Position controller ───────────────────────────────────────────────────────
POS_KP      = 1.5
POS_KI      = 0.04
POS_MAX_VEL = 0.6
VEL_KP      = 0.15
MAX_TILT    = 0.20

# ── Streaming velocity control (RealBridge / virtual stick equivalent) ────────
VEL_CMD_MAX      = 1.0   # m/s horizontal cap, matches RealBridge MAX_SPEED
VEL_CMD_MAX_Z    = 0.5   # m/s vertical cap,  matches RealBridge MAX_CLIMB
VEL_CMD_TIMEOUT  = 0.5   # s without a move command -> hover (DJI does this too)
# Velocity commands advance a position setpoint rather than being tracked
# directly. That matters: a zero command must mean "hold station", not merely
# "damp velocity to zero" — with no position reference, drift is never
# corrected and the aircraft wanders. DJI's virtual stick holds position via
# the flight controller's own loop, so this models what the real aircraft does.
VEL_LEAD_MAX     = 0.4   # m — how far the setpoint may run ahead of the drone
ALT_LEAD_MAX     = 0.2   # m — same, vertically. Without this the altitude
                         # target races away from a climbing aircraft and you
                         # get overshoot followed by oscillation.

# ── Settled detection ─────────────────────────────────────────────────────────
SETTLED_ALT_TOL = 0.05
SETTLED_POS_TOL = 0.10
SETTLED_STEPS   = 250

# ── Arrival ───────────────────────────────────────────────────────────────────
ARRIVAL_DIST = 0.15

# ── Obstacle thresholds ───────────────────────────────────────────────────────
FORWARD_THRESHOLD  = 1.5
BACKWARD_THRESHOLD = 1.0
LANDING_THRESHOLD  = 0.08


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


# ── Shared state ──────────────────────────────────────────────────────────────
_lock             = threading.Lock()
_current_command  = {"type": "idle"}
_current_telemetry = {"state": "idle", "position": [0,0,0], "altitude": 0,
                      "yaw": 0, "obstacles": {}}

# Streaming velocity setpoint. Deliberately separate from _current_command:
# move commands arrive continuously at ~10 Hz and must never queue behind, or
# be consumed by, the one-at-a-time mission dispatch.
_velocity_command = {"vx": 0.0, "vy": 0.0, "vz": 0.0, "yaw_rate": 0.0,
                     "stamp": 0.0, "seq": 0}
_vs_enabled = False


def get_command():
    with _lock:
        cmd = dict(_current_command)
        if cmd.get("type") not in ("idle",):
            print(f"[CTRL] Command received: {cmd.get('type')}")
            _current_command["type"] = "idle"
        return cmd


def set_velocity_command(vx, vy, vz, yaw_rate):
    with _lock:
        _velocity_command.update(
            vx=vx, vy=vy, vz=vz, yaw_rate=yaw_rate,
            stamp=_now(), seq=_velocity_command["seq"] + 1,
        )


def get_velocity_command():
    with _lock:
        return dict(_velocity_command)


def _now():
    """Wall-clock seconds. Used only for the move watchdog, which compares
    against the same clock in the websocket thread."""
    import time as _t
    return _t.monotonic()


def set_telemetry(t: dict):
    with _lock:
        _current_telemetry.update(t)


def get_telemetry():
    with _lock:
        return dict(_current_telemetry)


# ── WebSocket servers ─────────────────────────────────────────────────────────

async def cmd_handler(websocket):
    global _current_command, _vs_enabled
    print("[Webots] Command channel connected")
    try:
        async for message in websocket:
            reply = {"ok": True}
            try:
                cmd   = json.loads(message)
                itype = cmd.get("type")

                if itype == "move":
                    # Streaming — bypasses the mission queue entirely.
                    set_velocity_command(
                        float(cmd.get("vx", 0.0)),
                        float(cmd.get("vy", 0.0)),
                        float(cmd.get("vz", 0.0)),
                        float(cmd.get("yaw_rate", 0.0)),
                    )

                elif itype == "stop":
                    set_velocity_command(0.0, 0.0, 0.0, 0.0)

                elif itype == "ping":
                    pass

                elif itype == "enable_vs":
                    # No real equivalent in sim; tracked so RealBridge's
                    # takeoff sequence behaves identically either side.
                    _vs_enabled = True

                elif itype == "disable_vs":
                    _vs_enabled = False
                    set_velocity_command(0.0, 0.0, 0.0, 0.0)

                elif itype == "telemetry":
                    reply = get_telemetry()

                else:
                    # Mission command — one at a time, consumed by the
                    # controller when it is ready for the next one.
                    with _lock:
                        _current_command = cmd

            except json.JSONDecodeError:
                reply = {"ok": False, "error": "malformed json"}
            except Exception as e:
                reply = {"ok": False, "error": str(e)}

            # Reply to every command, matching the Android bridge's protocol.
            # SimBridge never reads these, which is harmless.
            try:
                await websocket.send(json.dumps(reply))
            except Exception:
                pass
    except Exception:
        print("[Webots] Command channel disconnected")
        # Ground station gone — do not keep flying on its last instruction.
        set_velocity_command(0.0, 0.0, 0.0, 0.0)


async def telemetry_handler(websocket):
    print("[Webots] Telemetry channel connected")
    try:
        while True:
            await websocket.send(json.dumps(get_telemetry()))
            await asyncio.sleep(1.0 / 20)
    except Exception:
        print("[Webots] Telemetry channel disconnected")


def start_ws_server():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    async def _serve():
        async with websockets.serve(cmd_handler, WS_HOST, WS_CMD_PORT,
                                    ping_interval=None, ping_timeout=None):
            async with websockets.serve(telemetry_handler, WS_HOST, WS_TELEMETRY_PORT,
                                        ping_interval=None, ping_timeout=None):
                print(f"[Webots] Command   server on ws://{WS_HOST}:{WS_CMD_PORT}")
                print(f"[Webots] Telemetry server on ws://{WS_HOST}:{WS_TELEMETRY_PORT}")
                await asyncio.Future()

    loop.run_until_complete(_serve())


# ── Main controller ───────────────────────────────────────────────────────────

def main():
    ws_thread = threading.Thread(target=start_ws_server, daemon=True)
    ws_thread.start()

    robot    = Robot()
    timestep = int(robot.getBasicTimeStep())

    # ── Devices ───────────────────────────────────────────────────────────────
    camera = robot.getDevice("camera")
    camera.enable(timestep)
    if _camera_stream_available:
        start_camera_stream()

    front_left_led  = robot.getDevice("front left led")
    front_right_led = robot.getDevice("front right led")
    imu             = robot.getDevice("inertial unit"); imu.enable(timestep)
    gps             = robot.getDevice("gps");           gps.enable(timestep)
    gyro            = robot.getDevice("gyro");          gyro.enable(timestep)
    camera_roll_motor  = robot.getDevice("camera roll")
    camera_pitch_motor = robot.getDevice("camera pitch")
    sensor_forward  = robot.getDevice("forward distance sensor");  sensor_forward.enable(timestep)
    sensor_backward = robot.getDevice("backward distance sensor"); sensor_backward.enable(timestep)
    sensor_downward = robot.getDevice("downward distance sensor"); sensor_downward.enable(timestep)

    from vl53l5cx import VL53L5CX
    tof = VL53L5CX(robot, timestep)

    front_left_motor  = robot.getDevice("front left propeller")
    front_right_motor = robot.getDevice("front right propeller")
    rear_left_motor   = robot.getDevice("rear left propeller")
    rear_right_motor  = robot.getDevice("rear right propeller")
    for m in [front_left_motor, front_right_motor, rear_left_motor, rear_right_motor]:
        m.setPosition(float("inf"))
        m.setVelocity(1.0)

    print("[Webots] Controller started — waiting for spinup")

    # ── Sensor warmup ─────────────────────────────────────────────────────────
    t = 0.0
    while robot.step(timestep) != -1:
        t += timestep / 1000.0
        if t >= 1.0:
            break

    # ── Motor spinup ──────────────────────────────────────────────────────────
    t = 0.0
    while robot.step(timestep) != -1:
        t += timestep / 1000.0
        r    = min(1.0, t / 3.0)
        idle = K_VERTICAL_THRUST * 0.5 * r
        front_left_motor.setVelocity( idle)
        front_right_motor.setVelocity(-idle)
        rear_left_motor.setVelocity(-idle)
        rear_right_motor.setVelocity( idle)
        if t >= 10.0:
            print("[Webots] Spinup done — ready")
            break

    robot.step(timestep)
    position = list(gps.getValues())
    spawn_x  = position[0]
    spawn_y  = position[1]
    spawn_z  = position[2]
    print(f"[Webots] Spawn position: ({spawn_x:.3f}, {spawn_y:.3f})")

    # ── Flight state ──────────────────────────────────────────────────────────
    drone_state      = "idle"
    armed            = False     # True after first takeoff command received
    map_active_state = False      # set by map_start/map_stop commands
    _frame_parity    = 0
    target_altitude  = 0.07
    prev_altitude    = 0.07
    vx_est = vy_est = 0.0
    prev_x = prev_y = None
    rel_x  = rel_y  = 0.0
    rel_z  = 0.0
    pos_history      = []
    spawn_zeroed     = False  # True after first goto_relative resets spawn
    hover_x = hover_y = None
    goto_x  = goto_y  = None
    pos_i_x = pos_i_y = 0.0
    settled_counter  = 0
    yaw_settled_ctr  = 0
    target_yaw       = 0.0
    active_cmd       = {}   # currently executing command
    vel_mode         = False  # under streaming velocity control
    vel_hold_x = vel_hold_y = 0.0   # position setpoint while in velocity mode
    prev_vel_mode    = False

    # ── Main loop ─────────────────────────────────────────────────────────────
    while robot.step(timestep) != -1:
        dt       = timestep / 1000.0
        time_now = robot.getTime()
        _frame_parity += 1

        # ── Sensors ───────────────────────────────────────────────────────────
        rpy              = imu.getRollPitchYaw()
        roll, pitch, yaw = rpy[0], rpy[1], rpy[2]
        position         = list(gps.getValues())
        altitude         = position[2]
        gyro_vals        = gyro.getValues()
        roll_velocity    = gyro_vals[0]
        pitch_velocity   = gyro_vals[1]
        dist_forward     = sensor_forward.getValue()
        dist_backward    = sensor_backward.getValue()
        dist_downward    = sensor_downward.getValue()

        set_downward_distance(dist_downward)
        set_tof_array(tof.get_distances_flat())
        if int(time_now * 60) != int((time_now - timestep/1000.0) * 60):
            update_camera_frame(camera, [rel_x, rel_y, altitude], yaw, time_now, roll, pitch)

        airborne = altitude > 0.15

        # ── Velocity estimator — GPS only ─────────────────────────────────────
        # Differentiate position. No accelerometer fusion: on the real
        # aircraft velocity comes from MSDK, not from integrating our own
        # IMU, so predicting it here would only model something that will
        # not exist.
        if prev_x is not None and dt > 0.0:
            vx_raw = (position[0] - prev_x) / dt
            vy_raw = (position[1] - prev_y) / dt
            vx_est = VEL_SMOOTH * vx_est + (1.0 - VEL_SMOOTH) * vx_raw
            vy_est = VEL_SMOOTH * vy_est + (1.0 - VEL_SMOOTH) * vy_raw
        prev_x, prev_y = position[0], position[1]

        # Rolling position average (last 20 frames = ~0.4s at 50Hz)
        pos_history.append((position[0], position[1]))
        if len(pos_history) > 20:
            pos_history.pop(0)

        # Position relative to spawn. Named for what it is: GPS minus the
        # origin we started from, standing in for whatever external
        # localisation provides on the real aircraft.
        rel_x = position[0] - spawn_x
        rel_y = position[1] - spawn_y
        rel_z = altitude

        # ── Streaming velocity setpoint ───────────────────────────────────────
        # Read every frame, independent of the mission state machine. Active
        # only while commands are fresh — the same watchdog DJI's virtual
        # stick applies, so a dropped connection hovers instead of coasting.
        vcmd      = get_velocity_command()
        vel_fresh = (_now() - vcmd["stamp"]) < VEL_CMD_TIMEOUT and vcmd["seq"] > 0
        vel_mode  = vel_fresh and armed and airborne

        if vel_mode and not prev_vel_mode:
            # Entering velocity control. Anchor the setpoint to where we are
            # now, so a zero command holds this spot rather than drifting.
            goto_x  = goto_y  = None
            pos_i_x = pos_i_y = 0.0
            vel_hold_x, vel_hold_y = position[0], position[1]
            target_yaw = yaw
            print("[CTRL] Velocity control engaged")
        elif prev_vel_mode and not vel_mode:
            # Leaving it — hold wherever we ended up.
            hover_x, hover_y = position[0], position[1]
            print("[CTRL] Velocity control released — holding position")
        prev_vel_mode = vel_mode

        if vel_mode:
            # Advance the position setpoint by the commanded velocity. Zero
            # command therefore means "stay here", which is what a released
            # stick does on the real aircraft.
            vel_hold_x += clamp(vcmd["vx"], -VEL_CMD_MAX, VEL_CMD_MAX) * dt
            vel_hold_y += clamp(vcmd["vy"], -VEL_CMD_MAX, VEL_CMD_MAX) * dt
            # Don't let the setpoint run away from the aircraft when it can't
            # keep up — otherwise the error grows without bound and the
            # response turns into a lurch.
            vel_hold_x = clamp(vel_hold_x, position[0] - VEL_LEAD_MAX,
                                           position[0] + VEL_LEAD_MAX)
            vel_hold_y = clamp(vel_hold_y, position[1] - VEL_LEAD_MAX,
                                           position[1] + VEL_LEAD_MAX)

            target_altitude += clamp(vcmd["vz"], -VEL_CMD_MAX_Z, VEL_CMD_MAX_Z) * dt
            # Lead-clamp exactly as the horizontal setpoint is clamped. The
            # ground station closes its own altitude loop, so while it is
            # climbing it keeps commanding a positive vz — without this the
            # target outruns the aircraft and overshoots badly.
            target_altitude = clamp(target_altitude,
                                    altitude - ALT_LEAD_MAX,
                                    altitude + ALT_LEAD_MAX)
            target_altitude = clamp(target_altitude, 0.07, 10.0)
            target_yaw += math.radians(vcmd["yaw_rate"]) * dt
            target_yaw = math.atan2(math.sin(target_yaw), math.cos(target_yaw))

        # ── Receive single command ────────────────────────────────────────────
        if drone_state in ("idle", "done"):
            cmd = get_command()
            if cmd.get("type") not in ("idle",):
                active_cmd      = cmd
                itype           = cmd.get("type")
                settled_counter = 0
                yaw_settled_ctr = 0
                hover_x = hover_y = None
                goto_x  = goto_y  = None
                pos_i_x = pos_i_y = 0.0

                if itype == "takeoff":
                    target_altitude  = float(cmd.get("altitude", 1.5))
                    armed            = True
                    drone_state      = "flying"
                    print(f"[CTRL] Takeoff to {target_altitude}m")
                elif itype == "goto":
                    goto_x      = float(cmd.get("x", 0))
                    goto_y      = float(cmd.get("y", 0))
                    drone_state = "moving"
                    dx_new = goto_x - position[0]
                    dy_new = goto_y - position[1]
                    if math.sqrt(dx_new**2 + dy_new**2) > 0.1:
                        target_yaw = math.atan2(dy_new, dx_new)
                    print(f"[CTRL] Goto ({goto_x:.2f}, {goto_y:.2f})")

                elif itype == "goto_relative":
                    dx_rel  = float(cmd.get("dx", 0))
                    dy_rel  = float(cmd.get("dy", 0))
                    avg_x = float(np.mean([p[0] for p in pos_history])) if pos_history else position[0]
                    avg_y = float(np.mean([p[1] for p in pos_history])) if pos_history else position[1]
                    # On first goto_relative, reset spawn reference to actual position
                    if not spawn_zeroed:
                        spawn_x = avg_x
                        spawn_y = avg_y
                        spawn_z = position[2]
                        spawn_zeroed = True
                        print(f"[CTRL] Spawn zeroed at ({spawn_x:.3f}, {spawn_y:.3f})")
                    goto_x  = avg_x + dx_rel
                    goto_y  = avg_y + dy_rel
                    drone_state = "moving"
                    if math.sqrt(dx_rel**2 + dy_rel**2) > 0.1:
                        target_yaw = math.atan2(dy_rel, dx_rel)
                    print(f"[CTRL] Goto relative ({dx_rel:.2f}, {dy_rel:.2f}) → ({goto_x:.2f}, {goto_y:.2f})")

                elif itype == "turn":
                    target_yaw  = math.radians(float(cmd.get("heading", 0.0)))
                    hover_x     = position[0]
                    hover_y     = position[1]
                    drone_state = "turning"
                    pos_history.clear()  # reset average after turn
                    print(f"[CTRL] Turn to {cmd.get('heading', 0)}°")

                elif itype == "land":
                    target_altitude = 0.07
                    hover_x = hover_y = None
                    drone_state = "landing"
                    print("[CTRL] Landing...")

                elif itype == "map_start":
                    map_active_state = True
                    set_mapping_active(True)
                    drone_state = "done"
                    print("[CTRL] Mapping started")

                elif itype == "map_stop":
                    map_active_state = False
                    set_mapping_active(False)
                    drone_state = "done"
                    print("[CTRL] Mapping stopped")

        # ── Command completion checks ─────────────────────────────────────────
        if drone_state == "flying":
            alt_ok = abs(altitude - target_altitude) < SETTLED_ALT_TOL
            settled_counter = settled_counter + 1 if alt_ok else 0
            if settled_counter >= SETTLED_STEPS:
                hover_x = position[0]
                hover_y = position[1]
                drone_state = "done"
                print("[CTRL] Takeoff complete")

        elif drone_state == "moving" and goto_x is not None:
            dx   = goto_x - position[0]
            dy   = goto_y - position[1]
            dist = math.sqrt(dx*dx + dy*dy)
            if dist < ARRIVAL_DIST:
                hover_x = goto_x
                hover_y = goto_y
                goto_x  = goto_y = None
                settled_counter = 0
                drone_state = "settling"
                print(f"[CTRL] Arrived — settling")

        elif drone_state == "settling":
            dx     = hover_x - position[0]
            dy     = hover_y - position[1]
            alt_ok = abs(altitude - target_altitude) < SETTLED_ALT_TOL
            pos_ok = abs(dx) < SETTLED_POS_TOL and abs(dy) < SETTLED_POS_TOL
            settled_counter = settled_counter + 1 if (pos_ok and alt_ok) else 0
            if settled_counter >= SETTLED_STEPS:
                drone_state = "done"
                print("[CTRL] Goto complete")

        elif drone_state == "turning":
            yaw_err = math.atan2(math.sin(target_yaw - yaw),
                                 math.cos(target_yaw - yaw))
            yaw_settled_ctr = yaw_settled_ctr + 1 if abs(yaw_err) < YAW_SETTLED_TOL else 0
            if yaw_settled_ctr >= YAW_SETTLED_STEPS:
                # Keep hover_x/hover_y so drone holds position after turn
                hover_x = position[0]
                hover_y = position[1]
                drone_state = "done"
                print(f"[CTRL] Turn complete")

        elif drone_state == "landing":
            if altitude < 0.12:
                drone_state = "done"
                armed = False  # disarm — cuts motor thrust
                print("[CTRL] Landed")

        set_mission_step(0, drone_state)

        # ── Position + velocity cascade ───────────────────────────────────────
        pitch_disturbance = roll_disturbance = 0.0

        if vel_mode:
            # Same cascade the hover branch uses — position error to desired
            # velocity, velocity error to tilt — but chasing a setpoint that
            # the commanded velocity drags along. Reusing the tuned structure
            # rather than inventing a second one keeps the behaviour
            # predictable, and gives genuine position hold at zero command.
            dx = vel_hold_x - position[0]
            dy = vel_hold_y - position[1]
            pos_i_x = clamp(pos_i_x + dx * dt, -1.5, 1.5)
            pos_i_y = clamp(pos_i_y + dy * dt, -1.5, 1.5)
            desired_vx = clamp(POS_KP * dx + POS_KI * pos_i_x, -VEL_CMD_MAX, VEL_CMD_MAX)
            desired_vy = clamp(POS_KP * dy + POS_KI * pos_i_y, -VEL_CMD_MAX, VEL_CMD_MAX)
            tilt_x = clamp(VEL_KP * (desired_vx - vx_est), -MAX_TILT, MAX_TILT)
            tilt_y = clamp(VEL_KP * (desired_vy - vy_est), -MAX_TILT, MAX_TILT)
            body_fwd =  math.cos(yaw) * tilt_x + math.sin(yaw) * tilt_y
            body_rgt = -math.sin(yaw) * tilt_x + math.cos(yaw) * tilt_y
            pitch_disturbance = -body_fwd
            roll_disturbance  =  body_rgt

        elif airborne and hover_x is not None and drone_state not in ("turning", "moving"):
            dx = hover_x - position[0]
            dy = hover_y - position[1]
            pos_i_x = clamp(pos_i_x + dx * dt, -1.5, 1.5)
            pos_i_y = clamp(pos_i_y + dy * dt, -1.5, 1.5)
            desired_vx = clamp(POS_KP * dx + POS_KI * pos_i_x, -POS_MAX_VEL, POS_MAX_VEL)
            desired_vy = clamp(POS_KP * dy + POS_KI * pos_i_y, -POS_MAX_VEL, POS_MAX_VEL)
            tilt_x = clamp(VEL_KP * (desired_vx - vx_est), -MAX_TILT, MAX_TILT)
            tilt_y = clamp(VEL_KP * (desired_vy - vy_est), -MAX_TILT, MAX_TILT)
            body_fwd =  math.cos(yaw) * tilt_x + math.sin(yaw) * tilt_y
            body_rgt = -math.sin(yaw) * tilt_x + math.cos(yaw) * tilt_y
            pitch_disturbance = -body_fwd
            roll_disturbance  =  body_rgt

        elif airborne and drone_state == "moving" and goto_x is not None:
            dx   = goto_x - position[0]
            dy   = goto_y - position[1]
            dist = math.sqrt(dx*dx + dy*dy)
            pos_i_x = clamp(pos_i_x + dx * dt, -2.0, 2.0)
            pos_i_y = clamp(pos_i_y + dy * dt, -2.0, 2.0)
            max_vel    = clamp(dist * 0.25, 0.05, POS_MAX_VEL)
            desired_vx = clamp(POS_KP * dx + POS_KI * pos_i_x, -max_vel, max_vel)
            desired_vy = clamp(POS_KP * dy + POS_KI * pos_i_y, -max_vel, max_vel)
            tilt_x = clamp(VEL_KP * (desired_vx - vx_est), -MAX_TILT, MAX_TILT)
            tilt_y = clamp(VEL_KP * (desired_vy - vy_est), -MAX_TILT, MAX_TILT)
            body_fwd =  math.cos(yaw) * tilt_x + math.sin(yaw) * tilt_y
            body_rgt = -math.sin(yaw) * tilt_x + math.cos(yaw) * tilt_y
            pitch_disturbance = -body_fwd
            roll_disturbance  =  body_rgt

        # ── Safety ────────────────────────────────────────────────────────────
        if dist_forward  < FORWARD_THRESHOLD  and pitch_disturbance < 0.0: pitch_disturbance = 0.0
        if dist_backward < BACKWARD_THRESHOLD and pitch_disturbance > 0.0: pitch_disturbance = 0.0
        if dist_downward < LANDING_THRESHOLD  and target_altitude < altitude and drone_state != "landing":
            target_altitude = altitude

        # ── LEDs ──────────────────────────────────────────────────────────────
        led_state = int(time_now) % 2
        front_left_led.set(led_state)
        front_right_led.set(1 - led_state)

        # ── Camera gimbal ─────────────────────────────────────────────────────
        gimbal_target = 1.5708    # true nadir — straight down (90°)
        camera_roll_motor.setPosition(clamp(-0.115 * roll_velocity, -0.5, 0.5))
        camera_pitch_motor.setPosition(gimbal_target)

        # ── Altitude PID ──────────────────────────────────────────────────────
        vertical_speed = (altitude - prev_altitude) / dt
        prev_altitude  = altitude
        if armed:
            alt_error      = target_altitude - altitude
            vz_max         = 0.3 if drone_state == "landing" else ALT_VEL_MAX
            desired_vz     = clamp(alt_error * ALT_VEL_KP, -vz_max, vz_max)
            vertical_input = clamp((desired_vz - vertical_speed) * ALT_THRUST_K, -3.0, 3.0)
        else:
            vertical_input = 0.0

        # ── Attitude PID ──────────────────────────────────────────────────────
        roll_input  = (K_ROLL_P  * clamp(roll,  -1.0, 1.0) + roll_velocity  + roll_disturbance)  * (1.0 if airborne else 0.0)
        pitch_input = (K_PITCH_P * clamp(pitch, -1.0, 1.0) + pitch_velocity + pitch_disturbance) * (1.0 if airborne else 0.0)
        if airborne:
            yaw_rate  = gyro_vals[2]
            yaw_err   = math.atan2(math.sin(target_yaw - yaw), math.cos(target_yaw - yaw))
            max_yaw   = 0.3 if (drone_state == "turning" or vel_mode) else 0.08
            yaw_input = clamp(K_YAW_P * yaw_err + K_YAW_D * yaw_rate, -max_yaw, max_yaw)
        else:
            yaw_input = 0.0

        # ── Tilt compensation + motor mixing ──────────────────────────────────
        tilt_comp     = min(1.03, 1.0 / max(0.97, math.cos(roll) * math.cos(pitch)))
        tilted_thrust = K_VERTICAL_THRUST * tilt_comp
        fl = tilted_thrust + vertical_input - roll_input + pitch_input + yaw_input
        fr = tilted_thrust + vertical_input + roll_input + pitch_input - yaw_input
        rl = tilted_thrust + vertical_input - roll_input - pitch_input - yaw_input
        rr = tilted_thrust + vertical_input + roll_input - pitch_input + yaw_input
        front_left_motor.setVelocity( fl)
        front_right_motor.setVelocity(-fr)
        rear_left_motor.setVelocity(-rl)
        rear_right_motor.setVelocity( rr)

        # ── Telemetry ─────────────────────────────────────────────────────────
        map_active_val = map_active_state

        # Shape deliberately matches the Android bridge's telemetry so
        # RealBridge can parse either without branching. Fields that only
        # make sense on the real aircraft (battery, registration) are
        # reported with sane stand-ins.
        set_telemetry({
            "position":     [rel_x, rel_y, rel_z],
            "altitude":     altitude,
            "yaw":          yaw,
            "heading_deg":  math.degrees(yaw),
            "attitude":     {"pitch": pitch, "roll": roll, "yaw": yaw},
            "velocity":     [vx_est, vy_est, vertical_speed],
            "state":        "velocity" if vel_mode else drone_state,
            "mission_state": drone_state,
            "airborne":     airborne,
            "armed":        armed,
            "connected":    True,     # sim stands in for a connected aircraft
            "registered":   True,
            "virtual_stick": vel_mode,
            "battery":      100,
            "tof_array":    tof.get_distances_flat(),
            "map_active":   map_active_val,
            "mission_item": drone_state,
            "obstacles": {
                "forward":  dist_forward,
                "backward": dist_backward,
                "downward": dist_downward,
            },
        })


if __name__ == "__main__":
    main()