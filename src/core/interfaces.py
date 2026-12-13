"""Abstract interfaces decoupling video sources, autonomy, and actuators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import TracebackType
from typing import TypeVar

from src.core.models import ControlCommand, Frame, LaneState

_T = TypeVar("_T")


class VideoSource(ABC):
    """Source of sequential BGR video frames (simulator, MP4 file, RTSP, or overhead cam)."""

    @abstractmethod
    def open(self) -> None:
        """Initialize the video stream or generator."""

    @abstractmethod
    def read(self) -> Frame | None:
        """Return the next available Frame, or None if the stream ended."""

    @abstractmethod
    def close(self) -> None:
        """Release underlying video resources."""

    @property
    @abstractmethod
    def fps(self) -> float:
        """Nominal frame rate of the video source."""

    def __enter__(self: _T) -> _T:
        self.open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()


class CarActuator(ABC):
    """Target that executes normalized steering and throttle commands."""

    @abstractmethod
    def connect(self) -> None:
        """Establish connection or reset actuator state."""

    @abstractmethod
    def send(self, command: ControlCommand) -> None:
        """Apply a ControlCommand."""

    @abstractmethod
    def stop(self) -> None:
        """Immediately command a safe neutral stop."""

    @abstractmethod
    def close(self) -> None:
        """Stop safely and release actuator resources."""

    def __enter__(self: _T) -> _T:
        self.connect()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        try:
            self.stop()
        finally:
            self.close()


class Perception(ABC):
    """Extracts LaneState (and frame validity) from a raw Frame."""

    @abstractmethod
    def process(self, frame: Frame) -> LaneState:
        """Analyze one frame and return its LaneState."""


class Controller(ABC):
    """Computes steering and throttle commands from LaneState."""

    @abstractmethod
    def compute(self, state: LaneState, dt: float) -> ControlCommand:
        """Compute the next ControlCommand given current perception and time step dt (seconds)."""

    @abstractmethod
    def reset(self) -> None:
        """Reset internal controller state (e.g., integral/filter history)."""
