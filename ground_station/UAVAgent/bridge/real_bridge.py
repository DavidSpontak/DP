"""
RealBridge
==========
Implements DroneInterface for real DJI Mini 3 Pro hardware.
Uses DJI SDK (Mobile SDK or MSDK Python bindings).

This is a STUB implementation — fill in DJI SDK calls when
deploying to real hardware. The interface is identical to SimBridge
so agent.py works unchanged.

DJI SDK options:
  - DJI Mobile SDK (iOS/Android) — for mobile companion app
  - DJI Payload SDK — for onboard companion computer
  - DJI Windows SDK — for ground station PC
  - djitellopy (for Tello, not Mini 3 Pro)
  - dji-flight-controller Python wrapper (community)

For the Mini 3 Pro the recommended approach is:
  DJI RC 2 controller → USB → Ground PC → Python SDK
  or
  Companion ESP32 → DJI OSDK (if using older SDK)
"""

from .drone_interface import DroneInterface, DroneState


class RealBridge(DroneInterface):
    """
    Real DJI Mini 3 Pro bridge.
    Replace stub methods with actual DJI SDK calls.
    """

    def __init__(self, sdk_host: str = "192.168.1.1", port: int = 8889):
        self._host  = sdk_host
        self._port  = port
        self._state = DroneState()
        # TODO: initialize DJI SDK connection
        # e.g. self._sdk = DJISDKClient(host, port)

    def connect(self) -> bool:
        print(f"[RealBridge] Connecting to DJI Mini 3 Pro at {self._host}:{self._port}")
        # TODO: self._sdk.connect()
        raise NotImplementedError("RealBridge.connect() — implement DJI SDK connection")

    def disconnect(self) -> None:
        print("[RealBridge] Disconnecting")
        # TODO: self._sdk.disconnect()

    def takeoff(self, altitude: float = 1.5, timeout: float = 30.0) -> bool:
        print(f"[RealBridge] Takeoff to {altitude}m")
        # TODO: self._sdk.takeoff()
        # TODO: wait for altitude reached
        raise NotImplementedError("RealBridge.takeoff()")

    def land(self, timeout: float = 30.0) -> bool:
        print("[RealBridge] Landing")
        # TODO: self._sdk.land()
        raise NotImplementedError("RealBridge.land()")

    def goto(self, x: float, y: float, timeout: float = 60.0) -> bool:
        print(f"[RealBridge] Goto ({x:.2f}, {y:.2f})")
        # TODO: convert world XY to GPS lat/lon
        # TODO: self._sdk.fly_to(lat, lon, alt)
        raise NotImplementedError("RealBridge.goto()")

    def turn(self, heading_deg: float, timeout: float = 15.0) -> bool:
        print(f"[RealBridge] Turn to {heading_deg}°")
        # TODO: self._sdk.rotate_to(heading_deg)
        raise NotImplementedError("RealBridge.turn()")

    def set_altitude(self, altitude: float, timeout: float = 15.0) -> bool:
        print(f"[RealBridge] Set altitude {altitude}m")
        # TODO: self._sdk.set_altitude(altitude)
        raise NotImplementedError("RealBridge.set_altitude()")

    def get_state(self) -> DroneState:
        # TODO: poll DJI SDK telemetry
        # return DroneState(
        #     x=..., y=..., z=self._sdk.altitude,
        #     yaw=self._sdk.attitude.yaw,
        #     state=self._sdk.flight_status,
        # )
        return self._state

    def set_mapping_active(self, active: bool) -> None:
        # On real drone: signal companion computer to start/stop ToF mapping
        print(f"[RealBridge] Mapping {'started' if active else 'stopped'}")


def get_bridge(sim: bool = True, **kwargs) -> DroneInterface:
    """Factory — returns appropriate bridge for sim or real deployment."""
    if sim:
        from .sim_bridge import SimBridge
        return SimBridge()
    else:
        return RealBridge(**kwargs)