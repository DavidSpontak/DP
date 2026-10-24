"""
aruco_processor.py — ArUco Detection Process
=============================================
Connects to camera_stream (port 8767), detects ArUco markers,
and pushes detections to mapper (port 8772) which broadcasts
them via its telemetry server to orchestrator.
"""

import os
import sys
import json
import time
import threading
import base64
import cv2
import numpy as np
import websocket

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from aruco_detector import ArucoDetector

CAMERA_WS_URI = "ws://127.0.0.1:8767"
MAPPER_ARUCO_URI = "ws://127.0.0.1:8772"


def run():
    detector = ArucoDetector()
    print(f"[ArUco] Connecting to camera stream at {CAMERA_WS_URI}...")

    # Poll mapper telemetry for obstacle points to improve UGV height estimation
    def poll_mapper():
        while True:
            try:
                ws = websocket.WebSocket()
                ws.connect("ws://127.0.0.1:8771")
                ws.settimeout(2.0)
                while True:
                    try:
                        data = json.loads(ws.recv())
                        grid = data.get("occupancy_grid")
                        if grid and grid.get("obstacle_points"):
                            detector.set_obstacle_pts(grid["obstacle_points"])
                        # Also update from live obstacle points
                        live_pts = data.get("obstacle_points")
                        if live_pts:
                            detector.set_obstacle_pts(live_pts)
                    except websocket.WebSocketTimeoutException:
                        continue
                    except Exception:
                        break
            except Exception:
                time.sleep(3.0)

    threading.Thread(target=poll_mapper, daemon=True).start()

    # Connect to mapper ArUco server
    mapper_ws = None
    def connect_mapper():
        nonlocal mapper_ws
        try:
            mapper_ws = websocket.WebSocket()
            mapper_ws.connect(MAPPER_ARUCO_URI)
            print("[ArUco] Connected to mapper ArUco server")
        except Exception as e:
            print(f"[ArUco] Mapper connection failed: {e}")
            mapper_ws = None

    connect_mapper()

    while True:
        try:
            ws = websocket.WebSocket()
            ws.connect(CAMERA_WS_URI)
            ws.settimeout(2.0)
            print("[ArUco] Connected to camera stream")

            frame_count = 0
            while True:
                try:
                    raw    = ws.recv()
                    packet = json.loads(raw)

                    if not packet.get("frame"):
                        continue

                    frame_bytes = base64.b64decode(packet["frame"])
                    width       = packet["width"]
                    height      = packet["height"]

                    # Webots sends raw BGRA over localhost, where bandwidth is
                    # free. The real bridge sends JPEG, because 400x240x4 at
                    # 10 fps is ~30 Mbit/s over WiFi. Decode back to BGRA so
                    # the detector sees the same thing either way.
                    if packet.get("encoding") == "jpeg":
                        buf = np.frombuffer(frame_bytes, dtype=np.uint8)
                        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                        if bgr is None:
                            print("[ArUco] JPEG decode failed — skipping frame")
                            continue
                        frame_bytes = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA).tobytes()
                        height, width = bgr.shape[:2]
                    position    = packet["position"]
                    yaw         = packet["yaw"]
                    roll        = packet.get("roll", 0.0)
                    pitch       = packet.get("pitch", 0.0)

                    frame_count += 1
                    if frame_count % 50 == 0:
                        print(f"[ArUco] Processed {frame_count} frames, pos=({position[0]:.2f},{position[1]:.2f})")

                    result = detector.process_frame(
                        frame_bytes, width, height, position, yaw, roll, pitch
                    )

                    # Push detections to mapper
                    if result["ugv"] or result["target"]:
                        if mapper_ws is None:
                            connect_mapper()
                        if mapper_ws:
                            try:
                                mapper_ws.send(json.dumps({
                                    "ugv":    list(result["ugv"]) if result["ugv"] else None,
                                    "target": list(result["target"]) if result["target"] else None,
                                }))
                            except Exception as e:
                                print(f"[ArUco] Mapper send failed: {e} — reconnecting")
                                mapper_ws = None
                                connect_mapper()

                except websocket.WebSocketTimeoutException:
                    continue
                except Exception as e:
                    print(f"[ArUco] Frame error: {e}")
                    break

        except Exception as e:
            print(f"[ArUco] Connection error: {e} — retrying in 3s...")
            time.sleep(3.0)


if __name__ == "__main__":
    run()