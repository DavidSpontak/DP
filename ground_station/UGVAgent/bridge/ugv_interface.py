"""
UGVInterface
============
Abstract interface for UGV control.
Re-exports from ugv_bridge.py which contains both:
  - UGVInterface (abstract base class)
  - WebotsUGVBridge (simulation via WebSocket)
  - ROS2UGVBridge (real TurtleBot3 via ROS2/rclpy)
  - get_ugv_bridge() factory function

For new code import from here for clean separation:
  from UGVAgent.bridge.ugv_interface import UGVInterface, UGVState
"""

from .ugv_bridge import UGVInterface, WebotsUGVBridge, ROS2UGVBridge, get_ugv_bridge

__all__ = [
    "UGVInterface",
    "WebotsUGVBridge",
    "ROS2UGVBridge",
    "get_ugv_bridge",
]