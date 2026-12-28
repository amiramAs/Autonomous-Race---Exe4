"""Component 3: Real-time Overlay, Race Recorder, and Passive Video Runner."""

from src.telemetry.gate_overlay import GateOverlayRenderer
from src.telemetry.overlay import OverlayRenderer
from src.telemetry.passive import (
    PassiveRunner,
    PassiveSummary,
    PassthroughBaselineController,
    PassthroughBaselinePerception,
)
from src.telemetry.recorder import CSV_HEADER, RaceRecorder
from src.telemetry.video_source import VideoFileSource
from src.telemetry.webcam_source import WebcamDeviceInfo, WebcamVideoSource, list_available_webcams

__all__ = [
    "CSV_HEADER",
    "GateOverlayRenderer",
    "OverlayRenderer",
    "PassiveRunner",
    "PassiveSummary",
    "PassthroughBaselineController",
    "PassthroughBaselinePerception",
    "RaceRecorder",
    "VideoFileSource",
    "WebcamDeviceInfo",
    "WebcamVideoSource",
    "list_available_webcams",
]
