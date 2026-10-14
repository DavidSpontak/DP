"""
UGV Bridge Interface
====================
Unified interface for TurtleBot3 Burger control.

Unlike the drone bridge (which uses MAVLink for both sim and real),
the UGV bridge uses fundamentally different protocols:

  Simulation:                         Real hardware:
  orchestrator.py                     orchestrator.py
       ↓ WebSocket:8766                    ↓ rclpy (ROS2)
  burger_controller.py                TurtleBot3 Burger
  (Webots)                            (direct Python control)

No Android bridge needed for real hardware — rclpy talks
directly to the TurtleBot3 ROS2 stack.

Usage:
  from ugv_bridge import get_ugv_bridge

  ugv = get_ugv_bridge(sim_mode=True)
  ugv.connect()
  ugv.move(linear=0.2, angular=0.0)
  t = ugv.get_telemetry()
  print(t["lidar"])
  ugv.stop()
  ugv.disconnect()

Telemetry dict:
  {
    "position": [x, y, theta],    # meters, radians
    "speed":    {"linear": float, "angular": float},
    "lidar":    [float × 360],    # distances in meters, 1° per reading
    "bumper":   bool,
    "state":    str
  }

Requires:
  Simulation:    pip install websocket-client websockets
  Real hardware: pip install rclpy (install via ROS2 setup)
"""

import json
import time
import math
import threading
from abc import ABC, abstractmethod


# ── Abstract interface ───────────────────────────────────────────────────────

class UGVInterface(ABC):
    """
    Orchestrator only ever calls methods on this class.
    Whether it's talking to Webots or a real TurtleBot3 is hidden.
    """

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def disconnect(self) -> None: ...

    @abstractmethod
    def move(self, linear: float = 0.0, angular: float = 0.0) -> dict: ...

    @abstractmethod
    def stop(self) -> dict: ...

    @abstractmethod
    def get_telemetry(self) -> dict: ...

    # ── Trajectory recording ──────────────────────────────────────────────────
    # goto() appends every polled odometry position here so the actual driven
    # path (not just the waypoint list) can be saved for the visualizer.
    # Positions are in the UGV's odometry frame — convert to world frame with
    # the orchestrator's frame offset before plotting against the obstacle map.

    def get_path_trace(self) -> list:
        """Return the recorded [[x, y], ...] odometry trace since last clear."""
        return list(getattr(self, "_path_trace", []))

    def clear_path_trace(self) -> None:
        """Reset the recorded trace — call at the start of a navigation task."""
        self._path_trace = []

    def _record_position(self, x: float, y: float) -> None:
        if not hasattr(self, "_path_trace"):
            self._path_trace = []
        # Only store a point once it differs from the last by >1cm, so a
        # 60-second goto() at 10Hz doesn't produce 600 near-identical points.
        if self._path_trace:
            lx, ly = self._path_trace[-1]
            if math.hypot(x - lx, y - ly) < 0.01:
                return
        self._path_trace.append([float(x), float(y)])

    # ── Convenience helpers ───────────────────────────────────────────────────

    def get_position(self) -> list:
        return self.get_telemetry()["position"]

    def get_lidar(self) -> list:
        return self.get_telemetry()["lidar"]

    def is_obstacle_at(self, angle_deg: int, threshold: float = 0.5) -> bool:
        """
        Check if obstacle is within threshold at given angle.
        angle_deg: 0 = forward, 90 = left, 270 = right, 180 = backward
        """
        lidar = self.get_telemetry()["lidar"]
        if not lidar:
            return False
        idx = angle_deg % len(lidar)
        return lidar[idx] < threshold

    def is_path_clear(self, threshold: float = 0.5, arc_deg: int = 30) -> bool:
        """Check if forward arc (±arc_deg) is clear of obstacles."""
        lidar = self.get_telemetry()["lidar"]
        if not lidar:
            return True
        n = len(lidar)
        for deg in range(-arc_deg, arc_deg + 1):
            idx = deg % n
            if lidar[idx] < threshold:
                return False
        return True

    # ── Waypoint following ────────────────────────────────────────────────────
    # NOT part of the real burger_controller.py / TurtleBot3 ROS2 API — both
    # only expose move(linear, angular) and stop(). goto() is a closed-loop
    # controller built entirely on top of those two primitives plus
    # get_telemetry(), so it works identically for sim and real hardware
    # without either backend needing its own waypoint logic.

    def goto(self, x: float, y: float,
              linear_speed: float = 0.15,
              angular_gain: float = 2.0,
              position_tolerance: float = 0.20,
              heading_tolerance: float = 0.5,
              timeout: float = 60.0,
              poll_interval: float = 0.1) -> bool:
        """
        Drive to (x, y) in the UGV's own odometry frame, blocking until
        arrived or timeout. Uses telemetry["position"] = [x, y, theta]
        (confirmed field names/order from burger_controller.py's actual
        _telemetry updates — NOT invented).

        Two-phase control, recomputed every poll_interval:
          1. Turn in place to face the target if heading error is large
             (> heading_tolerance) — prevents the classic "drives in a
             curve, overshoots, corrects" wobble differential-drive robots
             get if you blend forward + turning the moment you start.
          2. Otherwise drive forward while making small steering
             corrections to keep facing the target as it gets closer.

        Args:
            x, y:               target position in the UGV's odometry frame.
                                 IMPORTANT: this is the UGV's own (x, y, theta)
                                 odometry frame from get_telemetry() — NOT
                                 automatically the same frame as drone GPS
                                 position or SLAM's camera-frame position.
                                 If callers (e.g. orchestrator.py) pass in
                                 coordinates from SharedState's
                                 "safe_waypoints", confirm those are already
                                 expressed in a frame the UGV's odometry
                                 agrees with before trusting this blindly —
                                 odometry only knows where it started (0,0,0)
                                 at boot, not where that is in any shared
                                 world frame.
            linear_speed:       forward speed (m/s) while driving toward target.
            angular_gain:       proportional gain converting heading error
                                 (radians) to angular velocity command.
            position_tolerance: arrival radius (meters).
            heading_tolerance:  heading error (radians) above which the
                                 controller stops forward motion and turns
                                 in place instead of driving+steering.
            timeout:            give up and return False after this many
                                 seconds, stopping the UGV first.
            poll_interval:      seconds between telemetry reads / command
                                 updates — keep this reasonably short
                                 relative to the UGV's own control loop
                                 rate so corrections stay responsive.

        Returns:
            True if arrived within position_tolerance before timeout,
            False on timeout (UGV is stopped either way before returning).
        """
        deadline = time.time() + timeout

        while time.time() < deadline:
            telemetry = self.get_telemetry()
            pos = telemetry.get("position", [0.0, 0.0, 0.0])
            cur_x, cur_y, cur_theta = pos[0], pos[1], pos[2]

            self._record_position(cur_x, cur_y)

            dx = x - cur_x
            dy = y - cur_y
            distance = math.hypot(dx, dy)

            if distance < position_tolerance:
                self.stop()
                return True

            target_heading = math.atan2(dy, dx)
            # Wrap heading error to [-pi, pi]
            heading_error = math.atan2(
                math.sin(target_heading - cur_theta),
                math.cos(target_heading - cur_theta),
            )

            turning = abs(heading_error) > heading_tolerance

            if turning:
                # Phase 1: turn in place to face target
                angular = angular_gain * heading_error
                self.move(linear=0.0, angular=angular)
            else:
                # Phase 2: drive forward with proportional steering
                angular = angular_gain * heading_error
                self.move(linear=linear_speed, angular=angular)

            time.sleep(poll_interval)

        self.stop()
        return False


# ── Simulation bridge (WebSocket → burger_controller.py) ─────────────────────

class WebotsUGVBridge(UGVInterface):
    """
    Talks to burger_controller.py running inside Webots via WebSocket.
    Same pattern as SimBridge for the drone.

    THREAD SAFETY: every call to move()/stop()/get_telemetry() does one
    send() followed by one matching recv() on the same WebSocket. If two
    threads call any of these concurrently (e.g. a background polling
    thread calling get_telemetry() while goto() is also calling move()
    internally), the request/reply pairing breaks — thread A's recv()
    could pick up thread B's reply. _send() below holds a lock for the
    full send+recv pair to prevent this. If you run a separate polling
    thread for UGV telemetry alongside goto()/move()/stop() calls from
    another thread, this lock is what keeps that safe — don't bypass it
    by calling self.ws directly.

    Requires: pip install websocket-client
    """

    def __init__(self, uri: str = "ws://localhost:8766"):
        self.uri         = uri
        self.ws          = None
        self._connected  = False
        self._send_lock  = threading.Lock()

    def connect(self) -> None:
        import websocket
        self.ws = websocket.WebSocket()
        self.ws.connect(self.uri)
        self._connected = True
        print(f"[WebotsUGV] Connected to Webots at {self.uri}")

    def disconnect(self) -> None:
        if self.ws:
            self.ws.close()
            self._connected = False
            print("[WebotsUGV] Disconnected")

    def _send(self, cmd: dict) -> dict:
        if not self._connected:
            raise RuntimeError("WebotsUGVBridge not connected. Call connect() first.")
        with self._send_lock:
            try:
                self.ws.send(json.dumps(cmd))
                return json.loads(self.ws.recv())
            except Exception:
                print("[WebotsUGV] Connection lost — reconnecting...")
                try:
                    self.ws = websocket.WebSocket()
                    self.ws.connect(self.uri)
                    self.ws.send(json.dumps(cmd))
                    return json.loads(self.ws.recv())
                except Exception as e:
                    raise RuntimeError(f"UGV reconnect failed: {e}")

    def move(self, linear: float = 0.0, angular: float = 0.0) -> dict:
        return self._send({
            "type":    "move",
            "linear":  linear,
            "angular": angular,
        })

    def stop(self) -> dict:
        return self._send({"type": "stop"})

    def get_telemetry(self) -> dict:
        return self._send({"type": "telemetry"})


# ── Real hardware bridge (rclpy → TurtleBot3 ROS2) ───────────────────────────

class ROS2UGVBridge(UGVInterface):
    """
    Talks directly to real TurtleBot3 Burger via ROS2 (rclpy).
    No Android bridge, no intermediate process — direct Python → ROS2.

    Topics used:
      /cmd_vel  (publish Twist)      — movement commands
      /odom     (subscribe)          — position + velocity
      /scan     (subscribe LaserScan) — lidar readings

    Requires ROS2 + TurtleBot3 packages installed:
      sudo apt install ros-humble-turtlebot3*
      source /opt/ros/humble/setup.bash
    """

    def __init__(self, node_name: str = "ugv_bridge"):
        self.node_name    = node_name
        self._node        = None
        self._publisher   = None
        self._odom        = None
        self._scan        = None
        self._bumper      = False
        self._state       = "idle"
        self._exec_thread = None

    def connect(self) -> None:
        import rclpy
        from rclpy.node import Node
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import LaserScan
        import threading

        rclpy.init()

        class UGVNode(Node):
            def __init__(inner_self):
                super().__init__(self.node_name)

                inner_self.publisher = inner_self.create_publisher(
                    Twist, "/cmd_vel", 10
                )
                inner_self.latest_odom = None
                inner_self.latest_scan = None

                inner_self.create_subscription(
                    Odometry, "/odom",
                    lambda msg: setattr(inner_self, "latest_odom", msg),
                    10
                )
                inner_self.create_subscription(
                    LaserScan, "/scan",
                    lambda msg: setattr(inner_self, "latest_scan", msg),
                    10
                )

        self._node = UGVNode()
        self._publisher = self._node.publisher

        # Spin ROS2 node in background thread
        self._exec_thread = threading.Thread(
            target=rclpy.spin,
            args=(self._node,),
            daemon=True
        )
        self._exec_thread.start()
        print(f"[ROS2UGV] Connected — node '{self.node_name}' spinning")
        time.sleep(1.0)  # Wait for subscriptions to establish

    def disconnect(self) -> None:
        import rclpy
        if self._node:
            self.stop()
            self._node.destroy_node()
            rclpy.shutdown()
            print("[ROS2UGV] Disconnected")

    def _publish_twist(self, linear: float, angular: float) -> None:
        from geometry_msgs.msg import Twist
        msg = Twist()
        msg.linear.x  = float(linear)
        msg.angular.z = float(angular)
        self._publisher.publish(msg)

    def move(self, linear: float = 0.0, angular: float = 0.0) -> dict:
        self._state = "moving"
        self._publish_twist(linear, angular)
        time.sleep(0.05)  # Brief wait for ROS2 message to propagate
        return self.get_telemetry()

    def stop(self) -> dict:
        self._state = "stopped"
        self._publish_twist(0.0, 0.0)
        time.sleep(0.05)
        return self.get_telemetry()

    def get_telemetry(self) -> dict:
        """
        Build telemetry dict from latest ROS2 messages.
        Matches WebotsUGVBridge format exactly.
        """
        telemetry = {
            "position": [0.0, 0.0, 0.0],
            "speed":    {"linear": 0.0, "angular": 0.0},
            "lidar":    [],
            "bumper":   self._bumper,
            "state":    self._state,
        }

        # Odometry → position [x, y, theta]
        odom = self._node.latest_odom
        if odom:
            # Extract yaw from quaternion
            q = odom.pose.pose.orientation
            siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
            cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
            theta = math.atan2(siny_cosp, cosy_cosp)

            telemetry["position"] = [
                round(odom.pose.pose.position.x, 4),
                round(odom.pose.pose.position.y, 4),
                round(theta, 4),
            ]
            telemetry["speed"] = {
                "linear":  round(odom.twist.twist.linear.x,  4),
                "angular": round(odom.twist.twist.angular.z, 4),
            }

        # LaserScan → lidar list
        scan = self._node.latest_scan
        if scan:
            lidar = []
            for r in scan.ranges:
                if math.isinf(r) or math.isnan(r):
                    lidar.append(round(scan.range_max, 3))
                else:
                    lidar.append(round(r, 3))
            telemetry["lidar"] = lidar

        return telemetry


# ── Factory ──────────────────────────────────────────────────────────────────

def get_ugv_bridge(sim_mode: bool = True) -> UGVInterface:
    """
    Returns correct UGV bridge.

    sim_mode=True  → WebotsUGVBridge (WebSocket to burger_controller.py)
    sim_mode=False → ROS2UGVBridge   (rclpy direct to TurtleBot3)

    Note: Unlike drone bridge, these use completely different protocols
    because TurtleBot3 supports direct Python/ROS2 control on real hardware.
    """
    if sim_mode:
        print("[UGV Bridge] SIMULATION → WebSocket @ ws://localhost:8766")
        return WebotsUGVBridge("ws://localhost:8766")
    else:
        print("[UGV Bridge] REAL HARDWARE → ROS2 /cmd_vel + /odom + /scan")
        return ROS2UGVBridge()