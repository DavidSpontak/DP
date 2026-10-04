"""
DroneInterface
==============
Abstract interface for drone control.
Implemented by SimBridge (Webots) and RealBridge (DJI SDK).

The agent.py mission planner uses only this interface — it never
talks directly to Webots or the DJI SDK. Swapping sim for real
requires only changing which bridge is instantiated.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class DroneState:
    """Current drone state snapshot."""
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw: float = 0.0          # radians
    vx: float = 0.0
    vy: float = 0.0
    altitude: float = 0.0
    state: str = "idle"       # idle, flying, hovering, moving, landing, done
    airborne: bool = False


class DroneInterface(ABC):
    """
    Abstract drone control interface.
    All methods block until the action completes or times out.
    """

    @abstractmethod
    def connect(self) -> bool:
        """Establish connection to drone (sim or real)."""
        ...

    @abstractmethod
    def disconnect(self) -> None:
        """Disconnect from drone."""
        ...

    @abstractmethod
    def takeoff(self, altitude: float = 1.5, timeout: float = 30.0) -> bool:
        """
        Take off and hover at altitude (meters).
        Returns True when altitude reached and stable.
        """
        ...

    @abstractmethod
    def land(self, timeout: float = 30.0) -> bool:
        """
        Land at current position.
        Returns True when landed.
        """
        ...

    @abstractmethod
    def goto(self, x: float, y: float, timeout: float = 60.0) -> bool:
        """
        Fly to world position (x, y) at current altitude.
        Returns True when arrived within tolerance.
        """
        ...

    @abstractmethod

    def goto_relative(self, dx: float, dy: float, timeout: float = 60.0) -> bool:
        """Fly by relative offset (dx, dy) from current position."""
        raise NotImplementedError

    def update_aruco(self, ugv=None, target=None) -> None:
        """Update ArUco detection positions — optional, default no-op."""
        pass

    def turn(self, heading_deg: float, timeout: float = 15.0) -> bool:
        """
        Turn to heading in degrees (0=East, 90=North in world frame).
        Returns True when heading reached and stable.
        """
        ...

    @abstractmethod
    def set_altitude(self, altitude: float, timeout: float = 15.0) -> bool:
        """
        Change cruise altitude without moving XY.
        Returns True when new altitude reached.
        """
        ...

    @abstractmethod
    def get_state(self) -> DroneState:
        """Return current drone state snapshot (non-blocking)."""
        ...

    @abstractmethod
    def set_mapping_active(self, active: bool) -> None:
        """Enable/disable ToF mapping in mapper.py."""
        ...

    # ── Convenience helpers ───────────────────────────────────────────────────

    def get_position(self) -> tuple:
        """Return (x, y, z) world position."""
        s = self.get_state()
        return (s.x, s.y, s.z)

    def get_altitude(self) -> float:
        """Return current altitude in meters."""
        return self.get_state().z

    def is_airborne(self) -> bool:
        """Return True if drone is in the air."""
        return self.get_state().airborne