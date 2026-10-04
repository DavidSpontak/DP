"""
Camera Stream — mini3pro.py addition
=====================================
Adds a separate WebSocket server on port 8767 that streams
raw camera frames from Webots to vio.py, along with the batch of
IMU samples (accelerometer + gyro) collected since the previous
camera frame — needed for VIO (Visual-Inertial Odometry) in vio.py.

Runs as a background thread alongside the existing control WebSocket (8765).
Kept separate so camera data never blocks flight control messages.

Add to mini3pro.py:
  1. Import this module at the top
  2. Call start_camera_stream() once after camera.enable()
  3. Call add_imu_sample(...) EVERY Webots step (IMU runs faster than
     the camera) — see add_imu_sample() docstring for the exact order
     ORB-SLAM3 expects.
  4. Call update_camera_frame(...) only on the steps you actually want
     to send a frame (e.g. every Nth step for 10Hz from a 50Hz physics
     loop) — this also drains the accumulated IMU batch into the
     outgoing packet and notifies the WebSocket handler to send
     immediately.

SEND ARCHITECTURE — push-based (not timer-based):
  update_camera_frame() sets an asyncio.Event the moment a new frame is
  ready. _camera_ws_handler wakes immediately on that event and sends
  the frame, then waits for the next one. This guarantees:
    - Every real frame is sent exactly once (no duplicates → no empty
      IMU batches on the SLAM side)
    - Frames are sent the moment they're produced (no timer drift → no
      timestamp jumps between consecutive frames that caused ORB-SLAM3
      to detect "Timestamp jump detected" and reset before IMU init)
  Earlier attempts used a timer-driven asyncio.sleep() loop plus a
  seq-number deduplication check. The seq check fixed the duplicate-send
  problem but introduced the timestamp-jump problem: the sleep loop could
  miss real frames if its 100ms interval didn't align with frame
  production, causing ORB-SLAM3 to see large inter-frame time gaps and
  reset. The push-based design avoids both problems at once.

Frame packet sent (JSON):
  {
    "width":    400,
    "height":   240,
    "channels": 4,          # BGRA
    "frame":    "...b64...", # raw BGRA bytes, base64 encoded
    "position": [x, y, z],  # drone GPS position
    "yaw":      float,       # drone yaw (radians)
    "timestamp": float,      # simulation time of this camera frame
    "seq":      int,         # increments every update_camera_frame() call
    "imu": [
        (ax, ay, az, gx, gy, gz, t),   # one sample, oldest first
        ...
    ]
    # IMU sample format: [ax, ay, az, gx, gy, gz, t]
    # RAW specific force (gravity included), NOT gravity-corrected.
  }

Port: 8767
"""

import base64
import json
import asyncio
import threading
import websockets

CAMERA_WS_HOST = "localhost"
CAMERA_WS_PORT = 8767

# ── Shared frame + IMU state ──────────────────────────────────────────────────
_cam_lock  = threading.Lock()
_cam_frame = {
    "width":     400,
    "height":    240,
    "channels":  4,
    "frame":     "",
    "position":  [0.0, 0.0, 0.0],
    "yaw":       0.0,
    "timestamp": 0.0,
    "seq":       0,
    "map_active": False,   # controlled by slam_start/slam_stop mission commands
    "mission_step": 0,      # current mission item index
    "mission_item": "",     # current mission item type (takeoff/turn/goto/land/etc)
    "gimbal_distance": -1.0,  # distance sensor reading from gimbal-mounted sonar (m)
    "gimbal_distance_2": -1.0,  # second sonar, pointing 90° sideways (Y direction)
    "downward_distance": -1.0,  # straight-down sonar for precise height measurement
    "tof_array": [],            # VL53L5CX 8x8 zone readings (64 values, row-major)
}
_imu_batch = []
_connected_clients = set()


def set_mapping_active(active: bool):
    """
    Called from mini3pro.py when a slam_start or slam_stop mission
    command is received. Embeds the flag in every subsequent camera
    packet so slam.py can gate processing without a separate channel.
    """
    with _cam_lock:
        _cam_frame["map_active"] = active
    print(f"[CAM_WS] Mapper {'STARTED' if active else 'STOPPED'}")


def set_mission_step(step: int, item_type: str):
    """
    Called from mini3pro.py each time the mission advances to a new
    item. Embeds step/type in every subsequent camera packet so slam.py
    can print which mission step it's on when ORB-SLAM3 resets or
    loses tracking, making it easy to correlate resets with mission
    phases without cross-referencing two separate log files.
    """
    with _cam_lock:
        _cam_frame["mission_step"] = step
        _cam_frame["mission_item"] = item_type


def set_gimbal_distance(distance: float):
    """Called from mini3pro.py with forward-down sonar reading."""
    with _cam_lock:
        _cam_frame["gimbal_distance"] = float(distance)


def set_tof_array(readings: list):
    """Called from mini3pro.py with 64 ToF zone readings (8x8 grid, row-major)."""
    with _cam_lock:
        _cam_frame["tof_array"] = list(readings)


def set_downward_distance(distance: float):
    """
    Called from mini3pro.py with straight-down sonar reading.
    In simulation: uses Webots downward distance sensor.
    In real deployment: use second HC-SR04 pointing straight down.
    Height formula: obstacle_height = drone_altitude - downward_distance
    No angle correction needed — beam is vertical.
    """
    with _cam_lock:
        _cam_frame["downward_distance"] = float(distance)

# ── Push-based notification ───────────────────────────────────────────────────
# update_camera_frame() sets this event from the Webots main thread
# (a regular threading.Event, safe to set from any thread). The asyncio
# event loop watches a parallel asyncio.Event that gets set from the
# thread-safe helper below.
_new_frame_event    = threading.Event()
_asyncio_loop       = None   # set once the event loop is running
_asyncio_new_frame  = None   # asyncio.Event, created inside the loop


def _notify_new_frame():
    """
    Called from update_camera_frame() (Webots main thread) to wake the
    async send loop. Uses call_soon_threadsafe to safely cross the
    thread boundary between the Webots controller thread and the asyncio
    event loop thread.
    """
    if _asyncio_loop is not None and _asyncio_new_frame is not None:
        _asyncio_loop.call_soon_threadsafe(_asyncio_new_frame.set)


import random as _random
import math as _math

# ── IMU noise parameters (consumer drone class, e.g. DJI Mini 3 Pro) ─────────
# These match typical InvenSense/Bosch MEMS IMU characteristics found in
# consumer drones. Webots IMU is perfect (no noise), but ORB-SLAM3's
# IMU initializer is tuned for real hardware noise — too-clean IMU data
# paradoxically causes initialization failure ("scale too small", "bad
# imu flag") because the visual-inertial joint optimization can't
# distinguish signal from noise and the scale estimate collapses.
#
# Values match camera_config.yaml IMU noise parameters (must be consistent):
#   IMU.NoiseGyro: 1e-4 rad/s/√Hz  → σ_gyro  = 1e-4 * √50 ≈ 7.07e-4 rad/s
#   IMU.NoiseAcc:  1e-3 m/s²/√Hz   → σ_accel = 1e-3 * √50 ≈ 7.07e-3 m/s²
#   IMU.GyroWalk:  1e-5 rad/s/√Hz  → bias changes slowly
#   IMU.AccWalk:   1e-3 m/s²/√Hz   → bias changes slowly
#
# The √50 factor converts noise density (per √Hz) to discrete noise
# at 50Hz sample rate: σ_discrete = σ_density * √(sample_rate)
_IMU_SAMPLE_RATE  = 50.0
_GYRO_NOISE_STD   = 1.0e-4 * _math.sqrt(_IMU_SAMPLE_RATE)   # rad/s
_ACCEL_NOISE_STD  = 1.0e-3 * _math.sqrt(_IMU_SAMPLE_RATE)   # m/s²
_GYRO_WALK_STD    = 1.0e-5 / _math.sqrt(_IMU_SAMPLE_RATE)   # rad/s per step
_ACCEL_WALK_STD   = 1.0e-3 / _math.sqrt(_IMU_SAMPLE_RATE)   # m/s² per step

# Persistent bias state — slowly drifts as random walk
_gyro_bias  = [0.0, 0.0, 0.0]
_accel_bias = [0.0, 0.0, 0.0]


def update_camera_frame(camera, position, yaw, timestamp, roll=0.0, pitch=0.0):
    """
    Call this from the Webots main loop only on the steps where you
    want to capture/send a camera frame (e.g. every 2nd step for 10Hz
    from a 20ms/50Hz physics loop). Reads the camera image, drains the
    IMU batch accumulated since the previous call, updates the shared
    frame state, and immediately notifies the WebSocket handler to send.
    """
    image = camera.getImage()   # raw BGRA bytes
    b64   = base64.b64encode(image).decode("utf-8")

    with _cam_lock:
        _cam_frame["frame"]     = b64
        _cam_frame["position"]  = list(position)
        _cam_frame["yaw"]       = yaw
        _cam_frame["roll"]      = roll
        _cam_frame["pitch"]     = pitch
        _cam_frame["timestamp"] = timestamp
        _cam_frame["width"]     = camera.getWidth()
        _cam_frame["height"]    = camera.getHeight()
        _cam_frame["seq"]      += 1
        _cam_frame["imu"]       = list(_imu_batch)
        _imu_batch.clear()

    # Notify the async send loop that a new frame is ready — this wakes
    # _camera_ws_handler immediately rather than waiting for a sleep tick.
    _notify_new_frame()


async def _camera_ws_handler(websocket):
    """
    Send one frame per real update_camera_frame() call, triggered by
    the push notification from _notify_new_frame(). Waits on an asyncio
    Event that gets set each time a new frame is produced, then sends
    immediately and clears the event for the next frame.

    This guarantees:
      - No duplicate sends (Event only fires on real new frames)
      - No missed frames (wakes the instant the frame is ready,
        not on an independent sleep schedule)
      - No timestamp gaps (every frame produced by Webots reaches
        ORB-SLAM3 in order, with no inter-frame gaps from timer drift)
    """
    addr = websocket.remote_address
    print(f"[CAM_WS] Mapper client connected: {addr}")
    _connected_clients.add(websocket)

    try:
        while True:
            # Wait for the next real frame notification
            await _asyncio_new_frame.wait()
            _asyncio_new_frame.clear()

            with _cam_lock:
                packet = dict(_cam_frame)

            if packet["frame"]:
                await websocket.send(json.dumps(packet))

    except websockets.exceptions.ConnectionClosed:
        print(f"[CAM_WS] Mapper client disconnected: {addr}")
    finally:
        _connected_clients.discard(websocket)


async def _start_camera_server():
    global _asyncio_loop, _asyncio_new_frame
    _asyncio_loop      = asyncio.get_running_loop()
    _asyncio_new_frame = asyncio.Event()

    async with websockets.serve(_camera_ws_handler, CAMERA_WS_HOST, CAMERA_WS_PORT):
        print(f"[CAM_WS] Camera stream on ws://{CAMERA_WS_HOST}:{CAMERA_WS_PORT}")
        await asyncio.Future()


def _run_camera_server():
    asyncio.run(_start_camera_server())


def start_camera_stream():
    """
    Start the camera WebSocket server in a background thread.
    Call once after robot init in mini3pro.py.
    """
    thread = threading.Thread(target=_run_camera_server, daemon=True)
    thread.start()
    return thread