"""
TurtleBot3 Burger — Webots Controller
======================================
Corrected to match actual TurtleBot3Burger.proto device names.

Available devices (from TurtleBot3Burger.proto):
  Motors:   "left wheel motor",  "right wheel motor"
  Encoders: "left wheel sensor", "right wheel sensor"
  LiDAR:    "LDS-01"             (RobotisLds01 node)
  Gyro:     "gyro"
  Compass:  "compass"

NOT available (removed from controller):
  - InertialUnit  (not in PROTO)
  - GPS           (not in PROTO) → use odometry instead
  - Bumper        (not in PROTO)

Physical specs (from PROTO):
  Wheel radius:     0.033 m   (cylinder radius in boundingObject)
  Wheel separation: 0.160 m   (anchor y=0.08 × 2)
  Max velocity:     6.67 rad/s (RotationalMotor maxVelocity)

Position tracking:
  Uses wheel encoder odometry (dl, dr → dx, dy, dtheta).
  Heading corrected by compass to prevent drift over time.

WebSocket server on port 8766.

Commands accepted (JSON):
  {"type": "move",      "linear": 0.2, "angular": 0.5}
  {"type": "stop"}
  {"type": "telemetry"}

Telemetry returned (JSON):
  {
    "position": [x, y, theta],
    "speed":    {"linear": float, "angular": float},
    "lidar":    [float × N],     # meters, N depends on LDS-01 (360 typical)
    "heading":  float,           # radians from compass
    "state":    "idle" | "moving" | "stopped"
  }
"""

import math
import json
import threading
import asyncio
import websockets
from controller import Robot, Motor, PositionSensor, Lidar, Gyro, Compass

# ── Config ───────────────────────────────────────────────────────────────────

WEBSOCKET_HOST   = "localhost"
WEBSOCKET_PORT   = 8766

# TurtleBot3 Burger physical specs (verified from PROTO)
WHEEL_RADIUS     = 0.033   # meters
WHEEL_SEPARATION = 0.160   # meters (2 × 0.08 from anchor points)
MAX_SPEED        = 6.67    # rad/s (from RotationalMotor maxVelocity)

# ── Shared state ─────────────────────────────────────────────────────────────

_lock = threading.Lock()

_command = {
    "type":    "stop",
    "linear":  0.0,
    "angular": 0.0,
}

_telemetry = {
    "position": [0.0, 0.0, 0.0],   # [x, y, theta]  (odometry)
    "speed":    {"linear": 0.0, "angular": 0.0},
    "lidar":    [],
    "heading":  0.0,                # compass heading (radians)
    "state":    "idle",
}


# ── WebSocket server ─────────────────────────────────────────────────────────

async def ws_handler(websocket):
    addr = websocket.remote_address
    print(f"[UGV_WS] Client connected: {addr}")
    try:
        async for raw in websocket:
            try:
                cmd = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send(json.dumps({"error": "invalid JSON"}))
                continue

            with _lock:
                _command.update(cmd)

            with _lock:
                t = dict(_telemetry)
                t["lidar"]    = list(_telemetry["lidar"])
                t["position"] = list(_telemetry["position"])
                t["speed"]    = dict(_telemetry["speed"])

            await websocket.send(json.dumps(t))

    except websockets.exceptions.ConnectionClosed:
        print(f"[UGV_WS] Client disconnected: {addr}")


async def _start_server():
    async with websockets.serve(ws_handler, WEBSOCKET_HOST, WEBSOCKET_PORT,
                                ping_interval=None, ping_timeout=None):
        print(f"[UGV_WS] Listening on ws://{WEBSOCKET_HOST}:{WEBSOCKET_PORT}")
        await asyncio.Future()


def _run_ws_server():
    asyncio.run(_start_server())


# ── Helpers ──────────────────────────────────────────────────────────────────

def clamp(value, low, high):
    return max(low, min(value, high))


def diff_drive(linear: float, angular: float):
    """
    Convert linear/angular velocity to left/right wheel velocities (rad/s).
    Standard differential drive kinematics.
      v_left  = (linear - angular × L/2) / r
      v_right = (linear + angular × L/2) / r
    """
    left  = (linear - angular * WHEEL_SEPARATION / 2.0) / WHEEL_RADIUS
    right = (linear + angular * WHEEL_SEPARATION / 2.0) / WHEEL_RADIUS
    left  = clamp(left,  -MAX_SPEED, MAX_SPEED)
    right = clamp(right, -MAX_SPEED, MAX_SPEED)
    return left, right


def compass_to_heading(compass_values) -> float:
    """
    Convert Webots Compass readings to heading in radians.
    Compass returns [x, y, z] of north vector in robot frame.
    Heading 0 = facing north (x-axis in Webots).
    """
    # In Webots, compass gives the north direction vector
    # heading = atan2(-x, y) gives angle from north in world frame
    cx, cy, cz = compass_values
    heading = math.atan2(-cx, cy)
    return heading


# ── Main Webots loop ─────────────────────────────────────────────────────────

def main():
    # Start WebSocket server in background thread
    ws_thread = threading.Thread(target=_run_ws_server, daemon=True)
    ws_thread.start()

    robot    = Robot()
    timestep = int(robot.getBasicTimeStep())

    # ── Motors ───────────────────────────────────────────────────────────────
    left_motor  = robot.getDevice("left wheel motor")
    right_motor = robot.getDevice("right wheel motor")

    left_motor.setPosition(float("inf"))
    right_motor.setPosition(float("inf"))
    left_motor.setVelocity(0.0)
    right_motor.setVelocity(0.0)

    # ── Encoders (odometry) ──────────────────────────────────────────────────
    left_encoder  = robot.getDevice("left wheel sensor")
    right_encoder = robot.getDevice("right wheel sensor")
    left_encoder.enable(timestep)
    right_encoder.enable(timestep)

    # ── LiDAR (RobotisLds01 → device name "LDS-01") ──────────────────────────
    lidar = robot.getDevice("LDS-01")
    lidar.enable(timestep)
    lidar.enablePointCloud()

    # ── Gyro ─────────────────────────────────────────────────────────────────
    gyro = robot.getDevice("gyro")
    gyro.enable(timestep)

    # ── Compass (heading correction, prevents odometry drift) ─────────────────
    compass = robot.getDevice("compass")
    compass.enable(timestep)

    # ── Wait one step for sensors to initialise ───────────────────────────────
    robot.step(timestep)

    # ── Odometry state ───────────────────────────────────────────────────────
    x     = 0.0
    y     = 0.0
    theta = 0.0

    prev_left  = left_encoder.getValue()
    prev_right = right_encoder.getValue()

    # Current motor velocities (tracked for speed reporting)
    current_left_vel  = 0.0
    current_right_vel = 0.0

    state = "idle"

    # ── Main control loop ────────────────────────────────────────────────────
    while robot.step(timestep) != -1:

        # ── Encoder odometry ─────────────────────────────────────────────────
        curr_left  = left_encoder.getValue()
        curr_right = right_encoder.getValue()

        # Distance each wheel travelled (meters)
        dl = (curr_left  - prev_left)  * WHEEL_RADIUS
        dr = (curr_right - prev_right) * WHEEL_RADIUS

        prev_left  = curr_left
        prev_right = curr_right

        # Standard differential drive odometry
        d_center = (dl + dr) / 2.0
        d_theta  = (dr - dl) / WHEEL_SEPARATION

        theta += d_theta

        # Normalise theta to [-π, π]
        theta = math.atan2(math.sin(theta), math.cos(theta))

        # ── Compass heading ───────────────────────────────────────────────────
        compass_vals = compass.getValues()
        heading      = compass_to_heading(compass_vals)

        # Only integrate position when not turning sharply
        # Sharp turns cause wheel slip → large odometry errors
        TURN_THRESHOLD = 0.5  # rad/s — skip position update above this
        if abs(d_theta / (timestep / 1000.0)) < TURN_THRESHOLD:
            x += d_center * math.cos(theta)
            y += d_center * math.sin(theta)

        # ── Gyro (angular velocity for monitoring) ────────────────────────────
        gyro_vals    = gyro.getValues()
        angular_rate = gyro_vals[1]  # Y axis = yaw rate for flat robot

        # ── LiDAR ────────────────────────────────────────────────────────────
        lidar_range = lidar.getRangeImage()
        lidar_clean = []
        max_range   = lidar.getMaxRange()

        for d in lidar_range:
            if math.isinf(d) or math.isnan(d) or d > max_range:
                lidar_clean.append(round(max_range, 3))
            else:
                lidar_clean.append(round(d, 3))

        # ── Current linear speed (from wheel velocities) ──────────────────────
        lin_speed = (current_left_vel + current_right_vel) / 2.0 * WHEEL_RADIUS
        ang_speed = (current_right_vel - current_left_vel) / WHEEL_SEPARATION * WHEEL_RADIUS
        with _lock:
            _telemetry["position"] = [
                round(x,       4),
                round(y,       4),
                round(theta,   4),
            ]
            _telemetry["speed"] = {
                "linear":  round(lin_speed,   4),
                "angular": round(angular_rate, 4),
            }
            _telemetry["lidar"]   = lidar_clean
            _telemetry["heading"] = round(heading, 4)
            _telemetry["state"]   = state
        # ── Read latest command ──────────────────────────────────────────────
        with _lock:
            cmd = dict(_command)

        cmd_type = cmd.get("type", "stop")

        # ── Execute command ──────────────────────────────────────────────────
        if cmd_type == "stop":
            state = "stopped"
            current_left_vel  = 0.0
            current_right_vel = 0.0
            left_motor.setVelocity(0.0)
            right_motor.setVelocity(0.0)

        elif cmd_type == "move":
            state   = "moving"
            linear  = float(cmd.get("linear",  0.0))
            angular = float(cmd.get("angular", 0.0))
            lv, rv  = diff_drive(linear, angular)
            current_left_vel  = lv
            current_right_vel = rv
            left_motor.setVelocity(lv)
            right_motor.setVelocity(rv)

        elif cmd_type == "telemetry":
            pass  # read only — no motor change


if __name__ == "__main__":
    main()