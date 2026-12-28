"""Unit and closed-loop integration tests for Component 2: Perception, Pure Pursuit & Optimizer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.autonomy import (
    ContrastLanePerception,
    PurePursuitConfig,
    PurePursuitController,
    evaluate_candidate,
    load_controller_config,
    run_sim_benchmark,
    save_controller_config,
)
from src.core import WHEEL_CENTER, ControlCommand, Frame, LaneState
from src.simulator import SUPPORTED_THEMES, FpvSimulator, NoiseConfig
from src.telemetry import OverlayRenderer

TRACK_C = Path("configs/tracks/c_circuit.yaml")
TRACK_LAB_C = Path("configs/tracks/lab_c_sharp.yaml")
TRACK_GP = Path("configs/tracks/gp_serpentine.yaml")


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

    ovl = OverlayRenderer().render(frame, state, ControlCommand(wheel=50.0, speed=70.0))
    assert ovl.shape == frame.image.shape


def test_pure_pursuit_steering_direction_and_dynamic_speed() -> None:
    cfg = PurePursuitConfig(delay_compensation_s=0.0)
    ctrl = PurePursuitController(cfg)

    straight = LaneState(is_valid=True, lateral_offset=0.0, heading_error=0.0, curvature=0.0, lookahead_offset=0.0, confidence=1.0)
    for _ in range(15):
        cmd_straight = ctrl.compute(straight, dt=0.04)
    assert abs(cmd_straight.wheel - WHEEL_CENTER) < 1.0
    assert cmd_straight.speed > cfg.max_speed_pct * 0.90

    ctrl.reset()
    right_curve = LaneState(is_valid=True, lateral_offset=-0.2, heading_error=-0.3, curvature=0.9, lookahead_offset=0.65, confidence=0.9)
    for _ in range(15):
        cmd_right = ctrl.compute(right_curve, dt=0.04)
    assert cmd_right.wheel > 58.0
    assert cmd_right.speed < cmd_straight.speed - 12.0

    ctrl.reset()
    left_curve = LaneState(is_valid=True, lateral_offset=0.2, heading_error=0.3, curvature=0.9, lookahead_offset=-0.65, confidence=0.9)
    for _ in range(15):
        cmd_left = ctrl.compute(left_curve, dt=0.04)
    assert cmd_left.wheel < 42.0
    assert cmd_left.speed < cmd_straight.speed - 12.0


def test_smith_predictor_counter_steers_in_flight_turn_commands() -> None:
    # With delay compensation enabled, prior right-turn commands in flight must produce
    # stabilizing left counter-steering when the delayed camera still sees a centered road.
    comp_ctrl = PurePursuitController(PurePursuitConfig(delay_compensation_s=0.40, delay_comp_gain=0.80))
    no_comp_ctrl = PurePursuitController(PurePursuitConfig(delay_compensation_s=0.0))

    in_flight = ControlCommand(wheel=90.0, speed=65.0)
    for _ in range(10):
        comp_ctrl._record_command(in_flight, 0.04)
        no_comp_ctrl._record_command(in_flight, 0.04)

    centered = LaneState(is_valid=True, lateral_offset=0.0, heading_error=0.0, curvature=0.0, lookahead_offset=0.0, confidence=1.0)
    cmd_comp = comp_ctrl.compute(centered, dt=0.04)
    cmd_plain = no_comp_ctrl.compute(centered, dt=0.04)

    assert cmd_plain.wheel == pytest.approx(WHEEL_CENTER, abs=0.5)
    assert cmd_comp.wheel < WHEEL_CENTER - 4.0


def test_sharp_90_deg_corner_reaches_full_steering_lock_and_syncs_executed_speed() -> None:
    ctrl = PurePursuitController(PurePursuitConfig())
    right_90 = LaneState(
        is_valid=True,
        lateral_offset=-0.3,
        heading_error=-1.25,
        curvature=1.4,
        lookahead_offset=1.0,
        confidence=0.9,
    )
    for _ in range(15):
        cmd_r = ctrl.compute(right_90, dt=0.04)
        # Simulate slower scaled real-car speed (e.g. 25%) fed back into Smith Predictor
        scaled = ControlCommand(wheel=cmd_r.wheel, speed=cmd_r.speed * 0.25)
        ctrl.notify_executed_command(scaled)
    assert cmd_r.wheel >= 90.0

    ctrl.reset()
    left_90 = LaneState(
        is_valid=True,
        lateral_offset=0.3,
        heading_error=1.25,
        curvature=1.4,
        lookahead_offset=-1.0,
        confidence=0.9,
    )
    for _ in range(15):
        cmd_l = ctrl.compute(left_90, dt=0.04)
        scaled = ControlCommand(wheel=cmd_l.wheel, speed=cmd_l.speed * 0.25)
        ctrl.notify_executed_command(scaled)
    assert cmd_l.wheel <= 10.0


def test_asymmetric_corner_braking_and_calm_straight_vs_snappy_corner() -> None:
    cfg = PurePursuitConfig(delay_compensation_s=0.0)
    ctrl = PurePursuitController(cfg)

    # Accelerate cleanly on straight
    straight = LaneState(is_valid=True, lateral_offset=0.0, heading_error=0.0, curvature=0.0, lookahead_offset=0.0, confidence=1.0)
    for _ in range(15):
        cmd_s = ctrl.compute(straight, dt=0.04)
    assert cmd_s.speed > cfg.max_speed_pct * 0.92

    # Sudden sharp corner ahead -> asymmetric brake_ema_alpha drops speed sharply on the VERY FIRST frame
    sharp_corner = LaneState(is_valid=True, lateral_offset=0.0, heading_error=-0.95, curvature=0.85, lookahead_offset=0.75, confidence=0.95)
    cmd_brake = ctrl.compute(sharp_corner, dt=0.04)
    assert cmd_brake.speed < cmd_s.speed - 18.0
    assert cmd_brake.wheel > 62.0

    # Small straight-line correction stays calm (corner_intensity == 0)
    ctrl.reset()
    tiny_err = LaneState(is_valid=True, lateral_offset=-0.05, heading_error=-0.05, curvature=0.05, lookahead_offset=0.05, confidence=1.0)
    cmd_tiny = ctrl.compute(tiny_err, dt=0.04)
    assert abs(cmd_tiny.wheel - WHEEL_CENTER) < 8.5
    assert abs(cmd_tiny.wheel - WHEEL_CENTER) < (cmd_brake.wheel - WHEEL_CENTER) * 0.65

    # Speed-adaptive PP lookahead damps straight-line steering more at high speed than at crawl speed
    ctrl_slow = PurePursuitController(PurePursuitConfig(delay_compensation_s=0.0))
    ctrl_slow._record_command(ControlCommand(wheel=WHEEL_CENTER, speed=10.0), 0.04)
    w_slow = ctrl_slow.compute(tiny_err, dt=0.04).wheel

    ctrl_fast = PurePursuitController(PurePursuitConfig(delay_compensation_s=0.0))
    ctrl_fast._record_command(ControlCommand(wheel=WHEEL_CENTER, speed=85.0), 0.04)
    w_fast = ctrl_fast.compute(tiny_err, dt=0.04).wheel
    assert abs(w_fast - WHEEL_CENTER) < abs(w_slow - WHEEL_CENTER)


def test_lone_solid_diagonal_border_not_labeled_as_centerline() -> None:
    from src.autonomy.perception import _LineChain

    perc = ContrastLanePerception()
    # Solid outer left border sweeping bottom-left (x=120, y=160) -> top-right (x=420, y=40)
    left_outer = _LineChain(
        points=[(120.0 + i * 25.0, 160.0 - i * 10.0, 120.0) for i in range(13)],
        is_solid=True,
        is_dashed=False,
        is_curb_like=False,
        fill_ratio=0.95,
    )
    lb, center, rb = perc._assign_lane_roles([left_outer], roi_h=170, proc_w=640)
    assert center is None
    assert lb is left_outer
    assert rb is None

    # Solid outer right border sweeping bottom-right (x=520, y=160) -> top-left (x=220, y=40)
    right_outer = _LineChain(
        points=[(520.0 - i * 25.0, 160.0 - i * 10.0, 120.0) for i in range(13)],
        is_solid=True,
        is_dashed=False,
        is_curb_like=False,
        fill_ratio=0.95,
    )
    lb2, center2, rb2 = perc._assign_lane_roles([right_outer], roi_h=170, proc_w=640)
    assert center2 is None
    assert lb2 is None
    assert rb2 is right_outer

    # Tiny top-third background speck must NOT steal centerline from a real lower-half dashed centerline
    real_center = _LineChain(
        points=[(120.0 - i * 10.0, 70.0 - i * 4.0, 90.0) for i in range(9)],
        is_solid=False,
        is_dashed=True,
        fill_ratio=0.65,
        num_gaps=2,
    )
    top_speck = _LineChain(
        points=[(245.0, 27.0, 90.0), (255.0, 17.0, 90.0), (265.0, 7.0, 90.0)],
        is_solid=False,
        is_dashed=True,
        fill_ratio=0.30,
        num_gaps=2,
    )
    _, center3, _ = perc._assign_lane_roles([real_center, top_speck], roi_h=74, proc_w=320)
    assert center3 is real_center


def test_smith_predictor_sign_lock_never_inverts_committed_corner() -> None:
    # Even if an exaggerated speed/turn history would flip x_eff negative, the sign-lock guard
    # keeps steering from flipping into the opposite ditch while the camera still sees the road far right.
    ctrl = PurePursuitController(
        PurePursuitConfig(delay_compensation_s=0.40, delay_comp_gain=1.0, predicted_max_speed_mps=1.5)
    )
    for _ in range(10):
        ctrl._record_command(ControlCommand(wheel=100.0, speed=100.0), 0.04)

    far_right = LaneState(is_valid=True, lateral_offset=-0.5, heading_error=-0.9, curvature=0.6, lookahead_offset=0.85, confidence=0.9)
    cmd = ctrl.compute(far_right, dt=0.04)
    assert cmd.wheel >= WHEEL_CENTER - 0.1


def test_blind_apex_hairpin_coast_holds_turn_longer_than_straight_dropout() -> None:
    ctrl = PurePursuitController(PurePursuitConfig(max_invalid_coast_frames=3, hairpin_coast_frames=8, delay_compensation_s=0.0))
    # Commit to full-right lock first
    ctrl._last_wheel = 95.0
    ctrl._last_speed = 32.0
    lost = LaneState.invalid("lane_lost")

    for _ in range(6):
        c = ctrl.compute(lost, dt=0.04)
    assert c.wheel == pytest.approx(95.0)
    assert c.speed > 0.0

    for _ in range(3):
        c_end = ctrl.compute(lost, dt=0.04)
    assert c_end == ControlCommand.stop()


def test_controller_yaml_roundtrip_and_rate_limiting(tmp_path: Path) -> None:
    cfg = PurePursuitConfig(steering_gain=1.23, error_kd=0.08, steer_rate_limit=200.0)
    out = tmp_path / "controller.yaml"
    save_controller_config(out, cfg)
    assert load_controller_config(out) == cfg

    ctrl = PurePursuitController(cfg)
    sharp = LaneState(is_valid=True, lateral_offset=-1.0, curvature=1.0, lookahead_offset=1.0, confidence=1.0)
    cmd = ctrl.compute(sharp, dt=0.04)
    assert abs(cmd.wheel - WHEEL_CENTER) <= cfg.steer_rate_limit * 0.04 + 1e-6


def test_pure_pursuit_safe_fallback_on_rejected_frames() -> None:
    cfg = PurePursuitConfig(max_invalid_coast_frames=3, invalid_speed_decay=0.8, delay_compensation_s=0.0)
    ctrl = PurePursuitController(cfg)

    valid = LaneState(is_valid=True, lateral_offset=0.0, curvature=0.1, lookahead_offset=0.12, confidence=0.9)
    for _ in range(8):
        good_cmd = ctrl.compute(valid, dt=0.04)
    assert good_cmd.speed > cfg.max_speed_pct * 0.70
    assert good_cmd.wheel > 51.0

    bad = LaneState.invalid("black_frame")
    c1 = ctrl.compute(bad, dt=0.04)
    assert c1.wheel == pytest.approx(good_cmd.wheel)
    assert 0.0 < c1.speed < good_cmd.speed

    for _ in range(3):
        c_stop = ctrl.compute(bad, dt=0.04)
    assert c_stop == ControlCommand.stop()


@pytest.mark.parametrize(
    ("track_path", "theme"),
    [
        (TRACK_C, "white_board"),
        (TRACK_C, "pink_board"),
        (TRACK_C, "dark_mat"),
        (TRACK_LAB_C, "pink_board"),
        (TRACK_GP, "dark_mat"),
    ],
)
def test_autonomous_completes_clean_lap_across_tracks_and_themes(track_path: Path, theme: str) -> None:
    res = run_sim_benchmark(track_path, theme=theme, duration_s=48.0, fps=25.0, seed=42)
    assert res.laps_completed >= 1
    assert res.off_track_frames == 0
    assert res.mean_abs_lateral_offset < 0.30
    assert res.avg_fps >= 30.0


def test_autonomous_survives_motion_blur_and_black_frame_dropouts() -> None:
    noise = NoiseConfig(motion_blur_scale=2.0, brightness_jitter=0.06, black_frame_prob=0.04)
    res = run_sim_benchmark(TRACK_C, theme="dark_mat", duration_s=44.0, fps=25.0, noise_config=noise, seed=42)
    assert res.laps_completed >= 1
    assert res.rejected_frames >= 5
    assert res.off_track_frames == 0


def test_border_guardrail_pushes_inward_and_slows_down() -> None:
    no_guard = PurePursuitController(PurePursuitConfig(delay_compensation_s=0.0, border_guard_max_m=0.0))
    with_guard = PurePursuitController(PurePursuitConfig(delay_compensation_s=0.0, border_guard_start=0.46, border_guard_max_m=0.019))

    near_right = LaneState(is_valid=True, lateral_offset=0.85, heading_error=0.0, curvature=0.0, lookahead_offset=0.0, confidence=0.95)
    for _ in range(5):
        cmd_no = no_guard.compute(near_right, dt=0.04)
        cmd_yes = with_guard.compute(near_right, dt=0.04)
    # Near right border (+0.85) -> guardrail steers harder left (lower wheel) and trims speed
    assert cmd_yes.wheel < cmd_no.wheel - 1.5
    assert cmd_yes.speed < with_guard.config.max_speed_pct * 0.78

    no_guard.reset()
    with_guard.reset()
    near_left = LaneState(is_valid=True, lateral_offset=-0.85, heading_error=0.0, curvature=0.0, lookahead_offset=0.0, confidence=0.95)
    for _ in range(5):
        cmd_no_l = no_guard.compute(near_left, dt=0.04)
        cmd_yes_l = with_guard.compute(near_left, dt=0.04)
    assert cmd_yes_l.wheel > cmd_no_l.wheel + 1.5


def test_optimizer_evaluate_candidate_smoke() -> None:
    score = evaluate_candidate(
        load_controller_config(),
        scenarios=[(TRACK_C, "pink_board")],
        duration_s=4.0,
    )
    assert score.total_off_track == 0
    assert score.avg_speed_mps > 0.12


def test_line_chain_vectorized_interpolation_matches_scalar() -> None:
    from src.autonomy.perception import _LineChain

    ch = _LineChain(
        points=[(150.0, 90.0, 80.0), (142.0, 75.0, 85.0), (130.0, 55.0, 90.0), (112.0, 30.0, 88.0)],
    )
    ys = np.linspace(10.0, 110.0, 41)
    vec = ch.xs_at_ys(ys)
    scalar = np.array([ch.x_at_y(float(y)) for y in ys], dtype=np.float64)
    np.testing.assert_allclose(vec, scalar, atol=1e-9)

    # Appending a new point must invalidate the cached sorted arrays automatically
    ch.points.append((95.0, 12.0, 92.0))
    vec2 = ch.xs_at_ys(ys)
    scalar2 = np.array([ch.x_at_y(float(y)) for y in ys], dtype=np.float64)
    np.testing.assert_allclose(vec2, scalar2, atol=1e-9)


def test_sweeping_outer_border_with_glare_gap_does_not_steal_centerline() -> None:
    from src.autonomy.perception import _LineChain

    perc = ContrastLanePerception()
    # Real centerline curving right in lower half (slightly blurred -> high fill_ratio, 1-2 gaps)
    real_center = _LineChain(
        points=[(190.0 + i * 7.5, 70.0 - i * 4.5, 95.0) for i in range(9)],
        is_solid=True,
        is_dashed=False,
        fill_ratio=0.89,
        num_gaps=1,
    )
    # Far-left solid outer border broken by specular glare into 1 gap (marked dashed, off-screen bottom!)
    outer_left = _LineChain(
        points=[(2.0 + i * 16.0, 40.0 - i * 5.0, 90.0) for i in range(6)],
        is_solid=False,
        is_dashed=True,
        fill_ratio=0.71,
        num_gaps=1,
    )
    lb, center, rb = perc._assign_lane_roles([real_center, outer_left], roi_h=74, proc_w=320)
    assert center is real_center
    assert rb is None

    # Symmetric right-side sweeping outer border must also be rejected as lone centerline
    outer_right = _LineChain(
        points=[(318.0 - i * 16.0, 40.0 - i * 5.0, 90.0) for i in range(6)],
        is_solid=False,
        is_dashed=True,
        fill_ratio=0.71,
        num_gaps=1,
    )
    lb2, center2, rb2 = perc._assign_lane_roles([outer_right], roi_h=74, proc_w=320)
    assert center2 is None
    assert lb2 is None
    assert rb2 is outer_right


def test_solid_left_right_border_pair_preserves_ordering_when_prior_shifted() -> None:
    from src.autonomy.perception import _LineChain

    perc = ContrastLanePerception()
    # Simulate a high-pitched camera where LB (x=80..140) and RB (x=222..264) span ~142px,
    # and prior_cx happened to sit to the left of LB's reference x.
    perc._prev_bottom_cx = 90.0
    left_border = _LineChain(
        points=[(78.0 + i * 7.0, 70.0 - i * 4.5, 100.0) for i in range(10)],
        is_solid=True,
        is_dashed=False,
        fill_ratio=0.98,
        num_gaps=0,
    )
    right_border = _LineChain(
        points=[(222.0 + i * 4.5, 70.0 - i * 4.5, 100.0) for i in range(10)],
        is_solid=True,
        is_dashed=False,
        fill_ratio=0.98,
        num_gaps=0,
    )
    lb, center, rb = perc._assign_lane_roles([left_border, right_border], roi_h=74, proc_w=320)
    assert center is None
    assert lb is left_border
    assert rb is right_border


def test_glare_desaturated_curb_classified_via_chroma_and_never_steals_centerline() -> None:
    from src.autonomy.perception import _LineChain

    perc = ContrastLanePerception()
    roi_h, roi_w = 74, 320
    resp = np.zeros((roi_h, roi_w), dtype=np.float32)
    sat_blur = np.full((roi_h, roi_w), 25.0, dtype=np.float32)
    chroma_blur = np.full((roi_h, roi_w), 8.0, dtype=np.float32)

    # Left curb desaturated by additive white glare: HSV S drops to 60 (< 68),
    # while RGB chroma stays high at 45 (> 34).
    curb_chain = _LineChain(points=[(30.0 + i * 12.0, 66.0 - i * 5.0, 80.0) for i in range(8)])
    center_chain = _LineChain(points=[(190.0 + i * 8.0, 66.0 - i * 4.5, 80.0) for i in range(7)])

    for x, y, _ in curb_chain.points:
        yi, xi = int(round(y)), int(round(x))
        resp[max(0, yi - 1) : yi + 2, max(0, xi - 2) : xi + 3] = 50.0
        sat_blur[max(0, yi - 4) : yi + 5, max(0, xi - 8) : xi + 9] = 60.0
        chroma_blur[max(0, yi - 4) : yi + 5, max(0, xi - 8) : xi + 9] = 45.0

    for x, y, _ in center_chain.points:
        yi, xi = int(round(y)), int(round(x))
        resp[max(0, yi - 1) : yi + 2, max(0, xi - 2) : xi + 3] = 50.0

    perc._classify_chains([curb_chain, center_chain], resp, thresh=20.0, sat_blur=sat_blur, chroma_blur=chroma_blur)
    assert curb_chain.is_curb_like is True
    assert curb_chain.is_solid is True
    assert curb_chain.is_dashed is False
    assert center_chain.is_curb_like is False

    perc._prev_bottom_cx = 175.0
    lb, center, rb = perc._assign_lane_roles([curb_chain, center_chain], roi_h=roi_h, proc_w=roi_w)
    assert lb is curb_chain
    assert center is center_chain
    assert rb is None


def test_sparse_upper_noise_speck_never_steals_centerline_from_foreground_border() -> None:
    from src.autonomy.perception import _LineChain

    perc = ContrastLanePerception()
    perc._prev_bottom_cx = 93.0
    # Real 9-point foreground right border sweeping bottom-right -> top-left
    right_border = _LineChain(
        points=[(218.0 - i * 18.0, 70.0 - i * 4.2, 100.0) for i in range(9)],
        is_solid=True,
        is_dashed=False,
        fill_ratio=1.0,
        num_gaps=0,
    )
    # Degenerate 2-point background noise speck in upper right (fill=0.07)
    noise_speck = _LineChain(
        points=[(298.5, 36.0, 30.0), (305.5, 23.0, 30.0)],
        is_solid=False,
        is_dashed=False,
        fill_ratio=0.07,
        num_gaps=0,
    )
    lb, center, rb = perc._assign_lane_roles([right_border, noise_speck], roi_h=74, proc_w=320)
    assert center is None
    assert lb is None
    assert rb is right_border


def test_adjacent_track_solid_border_does_not_flip_outer_border_role() -> None:
    from src.autonomy.perception import _LineChain

    perc = ContrastLanePerception()
    perc._prev_bottom_cx = 108.0
    # Real sweeping right border (x_ref ~ 158, right of prior_cx=108)
    real_rb = _LineChain(
        points=[(222.0 - i * 17.0, 70.0 - i * 4.2, 100.0) for i in range(10)],
        is_solid=True,
        is_dashed=False,
        fill_ratio=1.0,
        num_gaps=0,
    )
    # Adjacent track's solid border entering on the far right edge
    adjacent_far_right = _LineChain(
        points=[(313.0 - i * 25.0, 45.0 - i * 4.5, 90.0) for i in range(3)],
        is_solid=True,
        is_dashed=False,
        fill_ratio=0.90,
        num_gaps=0,
    )
    lb, center, rb = perc._assign_lane_roles([real_rb, adjacent_far_right], roi_h=74, proc_w=320)
    assert center is None
    assert lb is None
    assert rb is real_rb
