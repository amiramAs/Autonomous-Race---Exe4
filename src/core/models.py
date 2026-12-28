"""Core data contracts shared across all autonomous racing components."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

WHEEL_MIN: float = 0.0
WHEEL_CENTER: float = 50.0
WHEEL_MAX: float = 100.0
SPEED_MIN: float = -100.0
SPEED_STOP: float = 0.0
SPEED_MAX: float = 100.0


def _clamp(value: float, low: float, high: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"Control value must be finite, got {value!r}")
    return max(low, min(high, float(value)))


@dataclass(frozen=True)
class Frame:
    """Single BGR video frame produced by any VideoSource."""

    image: np.ndarray
    frame_id: int
    timestamp: float
    fps: float = 30.0

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])


@dataclass(frozen=True)
class LaneState:
    """Structured perception output for a single frame."""

    is_valid: bool
    lateral_offset: float = 0.0
    heading_error: float = 0.0
    centerline_points: list[tuple[int, int]] = field(default_factory=list)
    left_border_points: list[tuple[int, int]] = field(default_factory=list)
    right_border_points: list[tuple[int, int]] = field(default_factory=list)
    lane_left_edge_points: list[tuple[int, int]] = field(default_factory=list)
    lane_right_edge_points: list[tuple[int, int]] = field(default_factory=list)
    lookahead_point: tuple[int, int] | None = None
    curvature: float = 0.0
    lookahead_offset: float | None = None
    confidence: float = 0.0
    rejection_reason: str | None = None
    estimated_speed: float | None = None

    @classmethod
    def invalid(cls, reason: str) -> LaneState:
        """Create a rejected LaneState when a frame fails quality or detection checks."""
        return cls(is_valid=False, confidence=0.0, rejection_reason=reason)


@dataclass(frozen=True)
class ControlCommand:
    """Normalized steering and throttle command.

    wheel: 0.0 (full left) .. 50.0 (straight) .. 100.0 (full right).
    speed: -100.0 (max reverse) .. 0.0 (stop) .. 100.0 (max forward).
    """

    wheel: float = WHEEL_CENTER
    speed: float = SPEED_STOP

    def __post_init__(self) -> None:
        object.__setattr__(self, "wheel", _clamp(self.wheel, WHEEL_MIN, WHEEL_MAX))
        object.__setattr__(self, "speed", _clamp(self.speed, SPEED_MIN, SPEED_MAX))

    @classmethod
    def stop(cls) -> ControlCommand:
        """Return a safe neutral-steering full-stop command."""
        return cls(wheel=WHEEL_CENTER, speed=SPEED_STOP)


@dataclass(frozen=True)
class GroundTruth:
    """Exact simulator state exposed per step for benchmarking and training."""

    x: float
    y: float
    heading: float
    speed: float
    lateral_offset: float
    is_off_track: bool
    lap_count: int
    elapsed_time: float
