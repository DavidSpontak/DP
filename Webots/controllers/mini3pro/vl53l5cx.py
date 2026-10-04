"""
VL53L5CX Webots Controller Helper
===================================
Provides a clean interface to the VL53L5CX multizone ToF sensor
simulated in Webots as 64 DistanceSensor nodes (VL53L5CX.proto).

Real sensor specs:
  - 8x8 zone array (64 measurements)
  - 45 degree FoV
  - Range: up to 4m
  - Update rate: up to 15Hz
  - Interface: I2C (simulated via Webots device API)

Usage in Webots controller (mini3pro.py):
  from vl53l5cx import VL53L5CX
  tof = VL53L5CX(robot, timestep)
  
  # In main loop:
  distances = tof.get_distances()     # 8x8 numpy array in meters
  flat      = tof.get_distances_flat() # 64-element list
  occupied  = tof.get_occupied_zones(drone_altitude=2.0, threshold=0.05)
"""

import numpy as np


class VL53L5CX:
    """
    Webots interface for VL53L5CX multizone ToF sensor.
    Wraps 64 DistanceSensor nodes into a single clean API.
    """

    ZONES        = 8       # 8x8 grid
    FOV_DEG      = 45.0    # total field of view
    MAX_RANGE    = 4.0     # meters
    UPDATE_RATE  = 15      # Hz (real sensor max)

    def __init__(self, robot, timestep: int):
        """
        Initialize VL53L5CX sensor array.
        
        Args:
            robot: Webots Robot instance
            timestep: simulation timestep in ms
        """
        self._sensors = []
        missing = []

        for row in range(self.ZONES):
            row_sensors = []
            for col in range(self.ZONES):
                name = f"tof_{row}_{col}"
                sensor = robot.getDevice(name)
                if sensor is None:
                    missing.append(name)
                else:
                    sensor.enable(timestep)
                    row_sensors.append(sensor)
            self._sensors.append(row_sensors)

        if missing:
            print(f"[VL53L5CX] WARNING: {len(missing)} sensors not found. "
                  f"Is VL53L5CX.proto loaded? Missing: {missing[:3]}...")
        else:
            print(f"[VL53L5CX] Initialized — {self.ZONES}x{self.ZONES} zones, "
                  f"FoV={self.FOV_DEG}°, range={self.MAX_RANGE}m")

    def get_distances(self) -> np.ndarray:
        """
        Read all 64 zone distances.
        
        Returns:
            8x8 numpy array of distances in meters.
            Values equal to MAX_RANGE indicate no obstacle detected.
        """
        readings = np.zeros((self.ZONES, self.ZONES), dtype=np.float32)
        for row in range(self.ZONES):
            for col in range(self.ZONES):
                if col < len(self._sensors[row]):
                    readings[row, col] = self._sensors[row][col].getValue()
        return readings

    def get_distances_flat(self) -> list:
        """
        Read all 64 zone distances as a flat list (row-major).
        Compatible with camera_stream.py set_tof_array().
        
        Returns:
            64-element list of distances in meters.
        """
        return self.get_distances().flatten().tolist()

    def get_occupied_zones(self, drone_altitude: float,
                           threshold: float = 0.05) -> np.ndarray:
        """
        Return boolean mask of zones where obstacle is detected.
        
        Args:
            drone_altitude: current drone altitude in meters (from GPS)
            threshold: minimum obstacle height to report (meters)
        
        Returns:
            8x8 boolean numpy array. True = obstacle detected in zone.
        """
        distances = self.get_distances()
        obstacle_heights = drone_altitude - distances
        return obstacle_heights > threshold

    def get_height_map(self, drone_altitude: float) -> np.ndarray:
        """
        Return obstacle height for each zone.
        
        Args:
            drone_altitude: current drone altitude in meters
        
        Returns:
            8x8 numpy array of obstacle heights in meters.
            Negative values = no obstacle (ground reading).
        """
        distances  = self.get_distances()
        heights    = drone_altitude - distances
        heights[heights < 0] = 0.0
        return heights

    def get_zone_world_positions(self, drone_pos: list,
                                  imu_R: np.ndarray) -> list:
        """
        Compute world XY position for each zone center at ground level.
        Useful for mapping zone readings to occupancy grid cells.
        
        Args:
            drone_pos: [x, y, z] drone position in world frame
            imu_R: 3x3 rotation matrix (body to world)
        
        Returns:
            8x8 list of (wx, wy) world coordinates for each zone.
        """
        import math
        zone_deg = self.FOV_DEG / self.ZONES
        positions = []

        for row in range(self.ZONES):
            row_pos = []
            for col in range(self.ZONES):
                ah = math.radians((col - 3.5) * zone_deg)
                av = math.radians((row - 3.5) * zone_deg)
                # Zone direction in body frame
                dx = math.sin(av)
                dy = math.sin(ah)
                dz = -math.cos(av) * math.cos(ah)
                norm = math.sqrt(dx**2 + dy**2 + dz**2)
                d_body = np.array([dx/norm, dy/norm, dz/norm])
                # Transform to world frame
                d_world = imu_R @ d_body
                if d_world[2] < -1e-6:
                    t = -drone_pos[2] / d_world[2]
                    wx = drone_pos[0] + t * d_world[0]
                    wy = drone_pos[1] + t * d_world[1]
                    row_pos.append((wx, wy))
                else:
                    row_pos.append(None)
            positions.append(row_pos)

        return positions

    def print_map(self, drone_altitude: float):
        """
        Print ASCII visualization of current height map.
        Useful for debugging.
        """
        heights = self.get_height_map(drone_altitude)
        print(f"[VL53L5CX] Height map at altitude {drone_altitude:.2f}m:")
        for row in range(self.ZONES):
            line = ""
            for col in range(self.ZONES):
                h = heights[row, col]
                if h < 0.05:
                    line += "  . "
                elif h < 0.20:
                    line += f"{h:.2f}"[1:] + " "
                else:
                    line += f"{h:.2f} "
            print(f"  {line}")

    @property
    def zone_angle_deg(self) -> float:
        """Angular size of each zone in degrees."""
        return self.FOV_DEG / self.ZONES

    @property  
    def zone_size_at(self):
        """Returns function: altitude -> zone size in meters."""
        import math
        half = math.radians(self.zone_angle_deg / 2)
        return lambda alt: 2 * alt * math.tan(half)
