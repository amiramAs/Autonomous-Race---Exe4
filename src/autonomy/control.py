"""Pure Pursuit steering + dynamic curvature-adaptive speed controller (FR-CTL-01..03)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from src.core.interfaces import Controller
from src.core.models import WHEEL_CENTER, ControlCommand, LaneState


@dataclass(frozen=True)
class PurePursuitConfig:
    """Parameters for Pure Pursuit steering and dynamic speed modulation."""

    wheelbase_m: float = 0.14
    max_steer_deg: float = 20.0
    lookahead_min_m: float = 0.28
    lookahead_max_m: float = 0.46
    lookahead_lateral_scale_m: float = 0.56  # Converts normalized lookahead_offset to meters
    lateral_centering_gain: float = 0.20  # Extra centering pull to hug centerline cleanly
    steering_gain: float = 1.45
    steer_ema_alpha: float = 0.72  # Responsive steering on tight 90/180-deg corners
    min_speed_pct: float = 42.0
    max_speed_pct: float = 95.0
    speed_curvature_gain: float = 2.4
    speed_steer_gain: float = 1.9
    speed_ema_alpha: float = 0.40
    max_invalid_coast_frames: int = 5
    invalid_speed_decay: float = 0.80


class PurePursuitController(Controller):
    """Computes smooth wheel and dynamic speed commands via geometric Pure Pursuit."""

    def __init__(self, config: PurePursuitConfig | None = None) -> None:
        self.config = config or PurePursuitConfig()
        self._last_wheel: float = WHEEL_CENTER
        self._last_speed: float = 0.0
        self._consecutive_invalid: int = 0

    def reset(self) -> None:
        """Reset smoothing filters and invalid-frame counter."""
        self._last_wheel = WHEEL_CENTER
        self._last_speed = 0.0
        self._consecutive_invalid = 0

    def compute(self, state: LaneState, dt: float) -> ControlCommand:
        """Compute next ControlCommand from LaneState using Pure Pursuit + dynamic speed."""
        cfg = self.config

        # Safe fallback policy on rejected / invalid frames (FR-CTL-02)
        if not state.is_valid:
            self._consecutive_invalid += 1
            if self._consecutive_invalid > cfg.max_invalid_coast_frames:
                self._last_wheel = WHEEL_CENTER
                self._last_speed = 0.0
                return ControlCommand.stop()
            # Hold last smoothed steering and decay speed safely during brief dropout
            self._last_speed *= cfg.invalid_speed_decay
            return ControlCommand(wheel=self._last_wheel, speed=self._last_speed)

        self._consecutive_invalid = 0

        # Adaptive lookahead distance increases with current speed
        speed_frac = self._last_speed / 100.0
        ld = cfg.lookahead_min_m + (cfg.lookahead_max_m - cfg.lookahead_min_m) * speed_frac
        ld = max(0.15, ld)

        # Compute target lateral position x_target (meters, +right / -left of car nose)
        if state.lookahead_offset is not None:
            x_target = (
                state.lookahead_offset * cfg.lookahead_lateral_scale_m
                - state.lateral_offset * cfg.lateral_centering_gain
            )
        else:
            # Ground-truth / analytic fallback using lateral_offset and heading_error
            x_target = -state.lateral_offset * 0.22 - ld * math.sin(state.heading_error)

        # Classic Pure Pursuit steering law: delta = atan(2 * L * sin(alpha) / L_d)
        alpha = math.atan2(x_target, ld)
        delta_rad = math.atan((2.0 * cfg.wheelbase_m * math.sin(alpha)) / ld)

        max_steer_rad = math.radians(cfg.max_steer_deg)
        steer_norm = (delta_rad / max(max_steer_rad, 1e-4)) * cfg.steering_gain
        raw_wheel = WHEEL_CENTER + steer_norm * 50.0
        raw_wheel = max(0.0, min(100.0, raw_wheel))

        # Smooth steering command
        wheel = cfg.steer_ema_alpha * raw_wheel + (1.0 - cfg.steer_ema_alpha) * self._last_wheel

        # Dynamic speed control: fast on straights, slows down smoothly for curves & off-center recovery
        steer_effort = abs(wheel - WHEEL_CENTER) / 50.0
        curve_penalty = math.exp(-cfg.speed_curvature_gain * (max(0.0, state.curvature) ** 1.3))
        steer_penalty = math.exp(-cfg.speed_steer_gain * (steer_effort ** 1.4))
        lat_penalty = 1.0 if abs(state.lateral_offset) < 0.50 else max(0.55, 1.0 - 0.5 * (abs(state.lateral_offset) - 0.50))

        speed_factor = min(curve_penalty, steer_penalty) * lat_penalty
        target_speed = cfg.min_speed_pct + (cfg.max_speed_pct - cfg.min_speed_pct) * speed_factor
        speed = cfg.speed_ema_alpha * target_speed + (1.0 - cfg.speed_ema_alpha) * self._last_speed

        self._last_wheel = wheel
        self._last_speed = speed
        return ControlCommand(wheel=wheel, speed=speed)
