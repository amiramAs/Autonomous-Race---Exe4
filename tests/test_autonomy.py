"""Unit and closed-loop integration tests for Component 2: Perception & Pure Pursuit Control."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.autonomy import (
    ContrastLanePerception,
    PurePursuitConfig,
    PurePursuitController,
    run_sim_benchmark,
)
from src.core import WHEEL_CENTER, ControlCommand, Frame, LaneState
from src.simulator import SUPPORTED_THEMES, FpvSimulator, NoiseConfig
from src.telemetry import OverlayRenderer

TRACK_C = Path("configs/tracks/c_circuit.yaml")
TRACK_OVAL = Path("configs/tracks/oval_hairpin.yaml")
TRACK_S = Path("configs/tracks/figure_s.yaml")
TRACK_GP_SERPENTINE = Path("configs/tracks/gp_serpentine.yaml")
TRACK_TECH_GP = Path("configs/tracks/technical_gp.yaml")


def test_frame_quality_gate_rejects_black_and_flat_frames() -> None:
    perc = ContrastLanePerception()

    black = Frame(image=np.zeros((360, 640, 3), dtype=np.uint8), frame_id=0, timestamp=0.0)
    st_black = perc.process(black)
    assert st_black.is_valid is False
    assert st_black.rejection_reason == "black_or_flat_frame"

    flat = Frame(image=np.full((360, 640, 3), 120, dtype=np.uint8), frame_id=1, timestamp=0.04)
    st_flat = perc.process(flat)
    assert st_flat.is_valid is False
    assert st_flat.rejection_reason == "black_or_flat_frame"


@pytest.mark.parametrize("theme", SUPPORTED_THEMES)
def test_surface_agnostic_perception_detects_centerline_and_borders(theme: str) -> None:
    sim = FpvSimulator.from_track_file(TRACK_C, theme=theme)
    perc = ContrastLanePerception()
    frame = sim.read()
    assert frame is not None

    state = perc.process(frame)
    assert state.is_valid is True
    assert len(state.centerline_points) >= 4
    assert len(state.left_border_points) >= 2
    assert len(state.right_border_points) >= 2
    assert abs(state.lateral_offset) < 0.25
    assert state.confidence >= 0.6

    # Verify overlay renders both yellow centerline and cyan border without error
    ovl = OverlayRenderer().render(frame, state, ControlCommand(wheel=50.0, speed=70.0))
    assert ovl.shape == frame.image.shape


def test_pure_pursuit_steering_direction_and_dynamic_speed() -> None:
    ctrl = PurePursuitController()

    # Straight road -> centered steering & high speed
    straight = LaneState(is_valid=True, lateral_offset=0.0, heading_error=0.0, curvature=0.0, lookahead_offset=0.0, confidence=1.0)
    for _ in range(10):
        cmd_straight = ctrl.compute(straight, dt=0.04)
    assert abs(cmd_straight.wheel - WHEEL_CENTER) < 1.0
    assert cmd_straight.speed > 80.0

    # Sharp right curve -> steer right (>55) and dynamically reduce speed
    ctrl.reset()
    right_curve = LaneState(is_valid=True, lateral_offset=-0.2, heading_error=-0.3, curvature=0.9, lookahead_offset=0.65, confidence=0.9)
    for _ in range(10):
        cmd_right = ctrl.compute(right_curve, dt=0.04)
    assert cmd_right.wheel > 65.0
    assert cmd_right.speed < cmd_straight.speed - 20.0

    # Sharp left curve -> steer left (<45) and dynamically reduce speed
    ctrl.reset()
    left_curve = LaneState(is_valid=True, lateral_offset=0.2, heading_error=0.3, curvature=0.9, lookahead_offset=-0.65, confidence=0.9)
    for _ in range(10):
        cmd_left = ctrl.compute(left_curve, dt=0.04)
    assert cmd_left.wheel < 35.0
    assert cmd_left.speed < cmd_straight.speed - 20.0


def test_pure_pursuit_safe_fallback_on_rejected_frames() -> None:
    cfg = PurePursuitConfig(max_invalid_coast_frames=3, invalid_speed_decay=0.8)
    ctrl = PurePursuitController(cfg)

    valid = LaneState(is_valid=True, lateral_offset=0.0, curvature=0.1, lookahead_offset=0.08, confidence=0.9)
    for _ in range(5):
        good_cmd = ctrl.compute(valid, dt=0.04)
    assert good_cmd.speed > 50.0
    assert good_cmd.wheel > 52.0

    # Brief invalid frames -> hold steering, decay speed safely
    bad = LaneState.invalid("black_frame")
    c1 = ctrl.compute(bad, dt=0.04)
    assert c1.wheel == pytest.approx(good_cmd.wheel)
    assert 0.0 < c1.speed < good_cmd.speed

    # Exceeding max_invalid_coast_frames -> full safe stop
    for _ in range(3):
        c_stop = ctrl.compute(bad, dt=0.04)
    assert c_stop == ControlCommand.stop()


@pytest.mark.parametrize(
    ("track_path", "theme", "duration_s"),
    [
        (TRACK_C, "dark_mat", 30.0),
        (TRACK_C, "pink_board", 30.0),
        (TRACK_C, "white_board", 30.0),
        (TRACK_OVAL, "dark_mat", 30.0),
        (TRACK_S, "dark_mat", 30.0),
        (TRACK_GP_SERPENTINE, "dark_mat", 45.0),
        (TRACK_TECH_GP, "dark_mat", 40.0),
    ],
)
def test_autonomous_completes_clean_lap_across_tracks_and_themes(
    track_path: Path, theme: str, duration_s: float
) -> None:
    res = run_sim_benchmark(track_path, theme=theme, duration_s=duration_s, fps=25.0)
    assert res.laps_completed >= 1
    assert res.off_track_frames == 0
    assert res.mean_abs_lateral_offset < 0.25
    assert res.avg_fps >= 30.0


def test_autonomous_survives_motion_blur_and_black_frame_dropouts() -> None:
    noise = NoiseConfig(motion_blur_scale=2.0, brightness_jitter=0.06, black_frame_prob=0.04)
    res = run_sim_benchmark(TRACK_S, theme="dark_mat", duration_s=28.0, fps=25.0, noise_config=noise)
    assert res.laps_completed >= 1
    assert res.rejected_frames >= 5
    assert res.off_track_frames == 0
