"""Kinematic bicycle physics model for the simulated mini RC car."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

from src.core.models import WHEEL_CENTER, ControlCommand
from src.simulator.track import wrap_angle


@dataclass(frozen=True)
class CarPhysicsConfig:
    """Measured real-world mini RC car physical parameters (calibrated from healthy lab car בניה & Dec 24 videos)."""

    car_width_m: float = 0.03       # 3.0 cm measured body width
    car_length_m: float = 0.065     # 6.5 cm measured body length
    wheelbase_m: float = 0.04       # 4.0 cm measured wheelbase
    max_speed_mps: float = 0.50     # Realistic physical RC car top speed on tabletop (~0.45-0.55 m/s at 100%)
    max_reverse_speed_mps: float = 0.38  # Generic max reverse speed (slower than forward for stable maneuvering)
    max_steer_deg: float = 21.5     # Healthy steering lock (measured R_p25=9.4-11.5cm, R_med=13.4cm -> ~10.1cm min)
    throttle_tau_s: float = 0.11    # Crisp healthy motor response
    steer_tau_s: float = 0.06       # Crisp healthy steering servo
    command_latency_steps: int = 6  # ~240 ms at 25 FPS (measured 6-7 frames in-motion lag after low-latency opt)


@dataclass
class CarState:
    """Dynamic pose and motion state of the simulated RC car."""

    x: float
    y: float
    heading: float
    speed_mps: float = 0.0
    steer_rad: float = 0.0
    yaw_rate_rps: float = 0.0


class CarPhysics:
    """First-order kinematic bicycle model with steering/throttle lag and command latency."""

    def __init__(self, config: CarPhysicsConfig | None = None) -> None:
        self.config = config or CarPhysicsConfig()
        self.state = CarState(x=0.0, y=0.0, heading=0.0)
        self._cmd_queue: deque[ControlCommand] = deque()
        self.reset(0.0, 0.0, 0.0)

    def reset(self, x: float, y: float, heading: float) -> None:
        """Reset car pose, velocity, steering, and command delay queue."""
        self.state = CarState(x=float(x), y=float(y), heading=wrap_angle(float(heading)))
        self._cmd_queue.clear()
        for _ in range(max(0, self.config.command_latency_steps)):
            self._cmd_queue.append(ControlCommand.stop())

    def set_command_latency_steps(self, steps: int) -> None:
        """Resize the command delay queue live without resetting car pose."""
        target = max(0, int(steps))
        self.config = replace(self.config, command_latency_steps=target)
        while len(self._cmd_queue) > target:
            self._cmd_queue.popleft()
        pad_cmd = self._cmd_queue[0] if self._cmd_queue else ControlCommand.stop()
        while len(self._cmd_queue) < target:
            self._cmd_queue.appendleft(pad_cmd)

    def step(self, command: ControlCommand, dt: float) -> CarState:
        """Advance car dynamics by dt seconds under the given ControlCommand."""
        if dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")

        # Apply configurable WiFi/actuator command delay
        self._cmd_queue.append(command)
        delayed = self._cmd_queue.popleft()

        if delayed.speed >= 0.0:
            target_speed = (delayed.speed / 100.0) * self.config.max_speed_mps
        else:
            target_speed = (delayed.speed / 100.0) * self.config.max_reverse_speed_mps
        steer_norm = (delayed.wheel - WHEEL_CENTER) / 50.0  # -1.0 (left) .. +1.0 (right)
        target_steer = steer_norm * math.radians(self.config.max_steer_deg)

        # First-order actuator response (inertia & servo lag)
        alpha_v = 1.0 - math.exp(-dt / max(self.config.throttle_tau_s, 1e-4))
        alpha_s = 1.0 - math.exp(-dt / max(self.config.steer_tau_s, 1e-4))

        new_speed = self.state.speed_mps + alpha_v * (target_speed - self.state.speed_mps)
        new_steer = self.state.steer_rad + alpha_s * (target_steer - self.state.steer_rad)

        # Midpoint bicycle integration (positive steer turns clockwise = right in screen coords)
        yaw_rate = (new_speed / self.config.wheelbase_m) * math.tan(new_steer)
        mid_heading = self.state.heading + 0.5 * yaw_rate * dt

        self.state.x += new_speed * math.cos(mid_heading) * dt
        self.state.y += new_speed * math.sin(mid_heading) * dt
        self.state.heading = wrap_angle(self.state.heading + yaw_rate * dt)
        self.state.speed_mps = new_speed
        self.state.steer_rad = new_steer
        self.state.yaw_rate_rps = yaw_rate
        return self.state
