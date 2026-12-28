"""Unit tests for core data contracts and abstract interfaces."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.core import (
    SPEED_MAX,
    SPEED_MIN,
    SPEED_STOP,
    WHEEL_CENTER,
    WHEEL_MAX,
    WHEEL_MIN,
    CarActuator,
    ControlCommand,
    Frame,
    GroundTruth,
    LaneState,
    VideoSource,
)


class _DummyVideoSource(VideoSource):
    def __init__(self) -> None:
        self.opened = False
        self.closed = False

    def open(self) -> None:
        self.opened = True

    def read(self) -> Frame | None:
        return Frame(image=np.zeros((240, 320, 3), dtype=np.uint8), frame_id=0, timestamp=0.0)

    def close(self) -> None:
        self.closed = True

    @property
    def fps(self) -> float:
        return 30.0


class _DummyActuator(CarActuator):
    def __init__(self) -> None:
        self.connected = False
        self.stopped = False
        self.closed = False
        self.commands: list[ControlCommand] = []

    def connect(self) -> None:
        self.connected = True

    def send(self, command: ControlCommand) -> None:
        self.commands.append(command)

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


def test_control_command_clamps_out_of_range_values() -> None:
    cmd_low = ControlCommand(wheel=-25.0, speed=-150.0)
    assert cmd_low.wheel == WHEEL_MIN
    assert cmd_low.speed == SPEED_MIN == -100.0

    cmd_rev = ControlCommand(wheel=50.0, speed=-45.0)
    assert cmd_rev.speed == -45.0

    cmd_high = ControlCommand(wheel=150.0, speed=120.0)
    assert cmd_high.wheel == WHEEL_MAX
    assert cmd_high.speed == SPEED_MAX == 100.0


@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_control_command_rejects_non_finite_values(bad_value: float) -> None:
    with pytest.raises(ValueError):
        ControlCommand(wheel=bad_value, speed=50.0)
    with pytest.raises(ValueError):
        ControlCommand(wheel=50.0, speed=bad_value)


def test_control_command_stop_helper() -> None:
    stop_cmd = ControlCommand.stop()
    assert stop_cmd.wheel == WHEEL_CENTER
    assert stop_cmd.speed == SPEED_STOP == 0.0


def test_frame_dimensions_and_metadata() -> None:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    frame = Frame(image=img, frame_id=7, timestamp=0.25, fps=25.0)
    assert frame.height == 480
    assert frame.width == 640
    assert frame.frame_id == 7
    assert frame.fps == 25.0


def test_lane_state_invalid_factory() -> None:
    state = LaneState.invalid("black_frame")
    assert state.is_valid is False
    assert state.confidence == 0.0
    assert state.rejection_reason == "black_frame"
    assert state.centerline_points == []


def test_ground_truth_fields() -> None:
    gt = GroundTruth(
        x=1.5,
        y=-0.5,
        heading=0.1,
        speed=2.0,
        lateral_offset=0.05,
        is_off_track=False,
        lap_count=1,
        elapsed_time=12.4,
    )
    assert gt.lap_count == 1
    assert gt.is_off_track is False


def test_video_source_context_manager() -> None:
    src = _DummyVideoSource()
    with src as opened:
        assert opened.opened is True
        frame = opened.read()
        assert frame is not None
        assert frame.width == 320
    assert src.closed is True


def test_car_actuator_context_manager_stops_on_exception() -> None:
    actuator = _DummyActuator()
    with pytest.raises(RuntimeError):
        with actuator:
            assert actuator.connected is True
            actuator.send(ControlCommand(wheel=55.0, speed=60.0))
            raise RuntimeError("simulated loop failure")
    assert actuator.stopped is True
    assert actuator.closed is True
    assert len(actuator.commands) == 1
