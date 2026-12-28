"""Unit and integration tests for Component 1: FPV Race-Mat Simulator."""

from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.core import ControlCommand
from src.simulator import (
    SUPPORTED_THEMES,
    CarPhysics,
    CarPhysicsConfig,
    FpvSimulator,
    NoiseConfig,
    Track,
)
from src.simulator.manual import update_manual_controls

TRACK_C = Path("configs/tracks/c_circuit.yaml")
TRACK_LAB_C = Path("configs/tracks/lab_c_sharp.yaml")
TRACK_GP_SERPENTINE = Path("configs/tracks/gp_serpentine.yaml")
ALL_TRACKS = [TRACK_C, TRACK_LAB_C, TRACK_GP_SERPENTINE]


@pytest.mark.parametrize("track_path", ALL_TRACKS)
def test_track_loads_and_starts_on_centerline(track_path: Path) -> None:
    track = Track.from_yaml(track_path)
    assert track.road_width_m == pytest.approx(0.13, abs=1e-4)
    assert track.total_length_m > 2.0
    x, y, heading = track.start_pose()
    proj = track.project(x, y, heading)
    assert abs(proj.lateral_offset) < 1e-3
    assert abs(proj.heading_error) < 1e-3
    assert proj.is_off_track is False


@pytest.mark.parametrize("track_path", ALL_TRACKS)
def test_track_curves_are_physically_drivable_by_default_rc_car(track_path: Path) -> None:
    track = Track.from_yaml(track_path)
    cfg = CarPhysicsConfig()
    car_min_radius = cfg.wheelbase_m / math.tan(math.radians(cfg.max_steer_deg))
    # On tight 12 cm lab boards, the car may swing up to 1 outer wheel over the line (half-width margin)
    track_min_radius = 1.0 / float(track.curvatures.max())
    usable_outer_radius = track_min_radius + track.half_road_width_m
    assert usable_outer_radius >= car_min_radius


def test_off_track_triggers_when_more_than_one_wheel_outside() -> None:
    sim = FpvSimulator.from_track_file(TRACK_C, headless=True)
    x0, y0, h0 = sim.track.start_pose()
    nx, ny = float(sim.track.right_normals[0, 0]), float(sim.track.right_normals[0, 1])
    half_w = sim.track.half_road_width_m

    # Centered on centerline -> 0 wheels outside, on track
    sim.reset(x=x0, y=y0, heading=h0)
    assert sim.track.count_wheels_outside(x0, y0, h0) == 0
    assert sim.get_ground_truth().is_off_track is False

    # Angled slightly so exactly 1 front wheel pokes outside the right border -> still on track
    ang_x = x0 + (half_w - 0.014) * nx
    ang_y = y0 + (half_w - 0.014) * ny
    sim.reset(x=ang_x, y=ang_y, heading=h0 + 0.35)
    assert sim.track.count_wheels_outside(ang_x, ang_y, h0 + 0.35) == 1
    assert sim.get_ground_truth().is_off_track is False

    # Straddling the right border parallel (2 right wheels outside, center still inside) -> OFF TRACK
    straddle_x = x0 + (half_w - 0.005) * nx
    straddle_y = y0 + (half_w - 0.005) * ny
    sim.reset(x=straddle_x, y=straddle_y, heading=h0)
    assert sim.track.count_wheels_outside(straddle_x, straddle_y, h0) == 2
    assert sim.get_ground_truth().is_off_track is True


def test_track_lateral_offset_sign_and_off_track() -> None:
    track = Track.from_yaml(TRACK_C)
    x0, y0, h0 = track.start_pose()
    nx, ny = float(track.right_normals[0, 0]), float(track.right_normals[0, 1])

    # Shift to the right of centerline (still inside lane)
    right_in = track.project(x0 + 0.5 * track.half_road_width_m * nx, y0 + 0.5 * track.half_road_width_m * ny, h0)
    assert right_in.lateral_offset > 0.3
    assert right_in.is_off_track is False

    # Shift to the left of centerline (still inside lane)
    left_in = track.project(x0 - 0.5 * track.half_road_width_m * nx, y0 - 0.5 * track.half_road_width_m * ny, h0)
    assert left_in.lateral_offset < -0.3
    assert left_in.is_off_track is False

    # Shift well outside lane
    far_right = track.project(x0 + 1.5 * track.half_road_width_m * nx, y0 + 1.5 * track.half_road_width_m * ny, h0)
    assert far_right.is_off_track is True


def test_physics_steering_direction_and_latency() -> None:
    cfg = CarPhysicsConfig(command_latency_steps=2, throttle_tau_s=0.05, steer_tau_s=0.02)
    phys = CarPhysics(cfg)
    phys.reset(0.0, 0.0, 0.0)

    # First 2 steps should execute queued stop commands due to latency=2
    s1 = phys.step(ControlCommand(wheel=100.0, speed=100.0), dt=0.04)
    assert s1.speed_mps == pytest.approx(0.0, abs=1e-6)
    s2 = phys.step(ControlCommand(wheel=100.0, speed=100.0), dt=0.04)
    assert s2.speed_mps == pytest.approx(0.0, abs=1e-6)

    # Third step receives the delayed right-turn command -> moves forward and turns right (+heading, +y)
    for _ in range(10):
        state = phys.step(ControlCommand(wheel=100.0, speed=100.0), dt=0.04)
    assert state.speed_mps > cfg.max_speed_mps * 0.90
    assert state.heading > 0.1
    assert state.y > 0.01

    # Left turn (wheel=0) turns counter-clockwise (-heading, -y)
    phys.reset(0.0, 0.0, 0.0)
    for _ in range(12):
        state = phys.step(ControlCommand(wheel=0.0, speed=100.0), dt=0.04)
    assert state.heading < -0.1
    assert state.y < -0.01

    # Live latency resize preserves queue length cleanly
    phys.set_command_latency_steps(10)
    assert phys.config.command_latency_steps == 10
    assert len(phys._cmd_queue) == 10
    phys.set_command_latency_steps(3)
    assert phys.config.command_latency_steps == 3
    assert len(phys._cmd_queue) == 3


def test_simulator_renders_all_three_themes_with_distinct_surfaces() -> None:
    sim = FpvSimulator.from_track_file(TRACK_C, theme="dark_mat", fps=25.0)
    bottom_means: dict[str, np.ndarray] = {}

    for expected_theme in SUPPORTED_THEMES:
        sim.set_theme(expected_theme)
        frame = sim.read()
        assert frame is not None
        assert frame.image.shape == (360, 640, 3)
        assert frame.image.dtype == np.uint8
        # Bottom strip shows the road surface directly ahead of the car
        bottom_means[expected_theme] = frame.image[260:, 200:440].mean(axis=(0, 1))

    # Dark mat road must be much darker than white_board
    assert bottom_means["dark_mat"].mean() < 85.0
    assert bottom_means["white_board"].mean() > 180.0
    # Pink board should have stronger red & blue channels than green
    pink_b, pink_g, pink_r = bottom_means["pink_board"]
    assert pink_r > pink_g + 25.0
    assert pink_b > pink_g + 15.0

    # Cycling wraps cleanly
    sim.set_theme("dark_mat")
    assert sim.cycle_theme() == "pink_board"
    assert sim.cycle_theme() == "white_board"
    assert sim.cycle_theme() == "dark_mat"


def test_simulator_perturbations_black_frame_and_motion_blur() -> None:
    # Deterministic all-black dropout
    sim_black = FpvSimulator.from_track_file(
        TRACK_C,
        noise_config=NoiseConfig(black_frame_prob=1.0),
        seed=42,
    )
    frame_black = sim_black.read()
    assert frame_black is not None
    assert int(frame_black.image.max()) == 0

    # Motion blur reduces sharpness when turning hard (step past command latency so car is actively turning)
    sim_clean = FpvSimulator.from_track_file(TRACK_C, noise_config=NoiseConfig(motion_blur_scale=0.0))
    sim_blur = FpvSimulator.from_track_file(TRACK_C, noise_config=NoiseConfig(motion_blur_scale=4.0))
    for _ in range(18):
        f_clean, _ = sim_clean.step(ControlCommand(wheel=95.0, speed=80.0))
        f_blur, _ = sim_blur.step(ControlCommand(wheel=95.0, speed=80.0))
    assert f_clean is not None and f_blur is not None
    lap_clean = float(cv2.Laplacian(cv2.cvtColor(f_clean.image, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    lap_blur = float(cv2.Laplacian(cv2.cvtColor(f_blur.image, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    assert lap_blur < lap_clean


def test_lap_counter_increments_after_full_circuit() -> None:
    sim = FpvSimulator.from_track_file(TRACK_LAB_C, headless=True)
    # Teleport sequentially along track points to simulate completing 1 clean lap
    pts = sim.track.points
    angs = sim.track.tangent_angles
    for idx in range(0, len(pts), 40):
        sim.physics.state.x = float(pts[idx, 0])
        sim.physics.state.y = float(pts[idx, 1])
        sim.physics.state.heading = float(angs[idx])
        sim._advance(ControlCommand.stop(), dt=0.04)
    # Cross back past start line
    sim.physics.state.x = float(pts[10, 0])
    sim.physics.state.y = float(pts[10, 1])
    sim.physics.state.heading = float(angs[10])
    sim._advance(ControlCommand.stop(), dt=0.04)
    gt = sim.get_ground_truth()
    assert gt.lap_count == 1


def test_headless_mode_speed_and_interface_context_manager() -> None:
    sim = FpvSimulator.from_track_file(TRACK_C, headless=True, fps=25.0)
    t0 = time.perf_counter()
    with sim:
        for _ in range(500):
            frame, gt = sim.step(ControlCommand(wheel=52.0, speed=50.0))
            assert frame is None
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0  # Well above 500 steps/sec headless
    assert gt.elapsed_time == pytest.approx(500 / 25.0, abs=1e-6)
    assert sim.render_top_down(size=240).shape == (240, 240, 3)


@pytest.mark.parametrize("track_path", [TRACK_GP_SERPENTINE])
def test_gp_mat_tracks_render_decorations_and_all_themes(track_path: Path) -> None:
    track = Track.from_yaml(track_path, theme="dark_mat")
    assert track.mat_style == "gp_mat"
    assert track.decorations.get("checkered_start") is True

    dark_mat = track.get_mat_image("dark_mat")
    assert dark_mat.shape == (track.mat_height_px, track.mat_width_px, 3)
    # GP mat must contain vivid off-road decoration hues (pond blue, yellow barriers, grass/sand)
    hsv = cv2.cvtColor(dark_mat, cv2.COLOR_BGR2HSV)
    assert float((hsv[:, :, 1] > 80).mean()) > 0.10

    # All 3 themes still render cleanly on GP tracks
    sim = FpvSimulator(track)
    for theme in SUPPORTED_THEMES:
        sim.set_theme(theme)
        frame = sim.read()
        assert frame is not None
        assert frame.image.shape == (360, 640, 3)


def test_manual_controls_return_to_zero_and_center_on_release() -> None:
    wheel, speed = 50.0, 0.0
    # Hold forward + right with custom target_speed=40%
    for _ in range(12):
        wheel, speed = update_manual_controls(
            wheel, speed, forward=True, brake=False, left=False, right=True, dt=0.04, target_speed=40.0
        )
    assert speed == pytest.approx(40.0)
    assert wheel > 80.0

    # Release all keys -> speed returns to 0.0 and wheel returns to 50.0
    for _ in range(15):
        wheel, speed = update_manual_controls(
            wheel, speed, forward=False, brake=False, left=False, right=False, dt=0.04, target_speed=40.0
        )
    assert speed == pytest.approx(0.0)
    assert wheel == pytest.approx(50.0)

    # Brake immediately zeros speed
    wheel, speed = update_manual_controls(
        30.0, 70.0, forward=True, brake=True, left=False, right=False, dt=0.04, target_speed=40.0
    )
    assert speed == pytest.approx(0.0)

    # Reverse ramps smoothly to -target_speed, returns to 0 on release, and zeroes on brake
    wheel, speed = 50.0, 0.0
    for _ in range(12):
        wheel, speed = update_manual_controls(
            wheel, speed, forward=False, reverse=True, brake=False, left=True, right=False, dt=0.04, target_speed=50.0
        )
    assert speed == pytest.approx(-50.0)
    assert wheel < 20.0

    for _ in range(15):
        wheel, speed = update_manual_controls(
            wheel, speed, forward=False, reverse=False, brake=False, left=False, right=False, dt=0.04, target_speed=50.0
        )
    assert speed == pytest.approx(0.0)
    assert wheel == pytest.approx(50.0)

    _, braked = update_manual_controls(
        50.0, -60.0, forward=False, reverse=True, brake=True, left=False, right=False, dt=0.04, target_speed=60.0
    )
    assert braked == pytest.approx(0.0)


def test_car_physics_reverse_motion_and_steering() -> None:
    cfg = CarPhysicsConfig(command_latency_steps=0, max_reverse_speed_mps=0.65)
    phys = CarPhysics(cfg)
    phys.reset(x=1.0, y=1.0, heading=0.0)

    # Straight reverse moves car backward (-x) without turning
    for _ in range(25):
        state = phys.step(ControlCommand(wheel=50.0, speed=-100.0), dt=0.04)
    assert state.speed_mps < -0.5
    assert state.speed_mps >= -cfg.max_reverse_speed_mps - 1e-6
    assert state.x < 0.7
    assert state.heading == pytest.approx(0.0, abs=1e-4)

    # Steering right (wheel=100) while reversing turns nose left (negative yaw_rate)
    phys.reset(x=1.0, y=1.0, heading=0.0)
    for _ in range(15):
        state = phys.step(ControlCommand(wheel=100.0, speed=-80.0), dt=0.04)
    assert state.speed_mps < 0.0
    assert state.yaw_rate_rps < 0.0
    assert state.heading < 0.0


@pytest.mark.parametrize("track_path", ALL_TRACKS)
def test_world_scenery_props_stay_clear_of_road_and_randomize(track_path: Path) -> None:
    track = Track.from_yaml(track_path)
    sim = FpvSimulator(track, seed=123)
    scenery_a = sim.renderer.get_scenery(track)
    assert len(scenery_a.props) >= 8
    assert len(scenery_a.lights) >= 2
    assert len(scenery_a.shadows) >= 2

    # Every generated prop must keep its full width outside the drivable road
    for prop in scenery_a.props:
        dx = track.points[:, 0] - prop.x
        dy = track.points[:, 1] - prop.y
        min_d = float(np.sqrt(np.min(dx * dx + dy * dy)))
        assert min_d >= track.half_road_width_m + 0.5 * prop.width_m + 0.05

    # Resetting with randomize_scenery=True generates a distinct random prop layout
    sim.reset(randomize_scenery=True)
    scenery_b = sim.renderer.get_scenery(track)
    coords_a = [(round(p.x, 3), round(p.y, 3)) for p in scenery_a.props]
    coords_b = [(round(p.x, 3), round(p.y, 3)) for p in scenery_b.props]
    assert coords_a != coords_b


def test_distance_blur_and_glare_optical_effects() -> None:
    # Distance blur softens far road near horizon relative to zero-blur baseline
    sim_sharp = FpvSimulator.from_track_file(
        TRACK_C,
        theme="dark_mat",
        noise_config=NoiseConfig(
            lens_blur_sigma=0.0,
            distance_blur_sigma=0.0,
            glare_intensity=0.0,
            shadow_intensity=0.0,
            vignette_strength=0.0,
            barrel_distortion_k1=0.0,
            chroma_compression=0.0,
            brightness_jitter=0.0,
            gaussian_noise_std=0.0,
            roll_jitter_deg=0.0,
        ),
        seed=11,
    )
    sim_dist_blur = FpvSimulator.from_track_file(
        TRACK_C,
        theme="dark_mat",
        noise_config=NoiseConfig(
            lens_blur_sigma=0.0,
            distance_blur_sigma=2.4,
            glare_intensity=0.0,
            shadow_intensity=0.0,
            vignette_strength=0.0,
            barrel_distortion_k1=0.0,
            chroma_compression=0.0,
            brightness_jitter=0.0,
            gaussian_noise_std=0.0,
            roll_jitter_deg=0.0,
        ),
        seed=11,
    )
    f_sharp = sim_sharp.read()
    f_blur = sim_dist_blur.read()
    assert f_sharp is not None and f_blur is not None
    # Far road strip just below horizon (y=190..235) is noticeably softer with distance blur enabled
    far_sharp = cv2.cvtColor(f_sharp.image[190:235, :], cv2.COLOR_BGR2GRAY)
    far_blur = cv2.cvtColor(f_blur.image[190:235, :], cv2.COLOR_BGR2GRAY)
    assert float(cv2.Laplacian(far_blur, cv2.CV_64F).var()) < float(cv2.Laplacian(far_sharp, cv2.CV_64F).var()) * 0.75

    # Specular glare increases road luminance compared to zero-glare baseline
    sim_glare = FpvSimulator.from_track_file(
        TRACK_C,
        theme="white_board",
        noise_config=NoiseConfig(
            lens_blur_sigma=0.0,
            distance_blur_sigma=0.0,
            glare_intensity=0.45,
            shadow_intensity=0.0,
            vignette_strength=0.0,
            barrel_distortion_k1=0.0,
            chroma_compression=0.0,
            brightness_jitter=0.0,
            gaussian_noise_std=0.0,
            roll_jitter_deg=0.0,
        ),
        seed=11,
    )
    sim_no_glare = FpvSimulator.from_track_file(
        TRACK_C,
        theme="white_board",
        noise_config=NoiseConfig(
            lens_blur_sigma=0.0,
            distance_blur_sigma=0.0,
            glare_intensity=0.0,
            shadow_intensity=0.0,
            vignette_strength=0.0,
            barrel_distortion_k1=0.0,
            chroma_compression=0.0,
            brightness_jitter=0.0,
            gaussian_noise_std=0.0,
            roll_jitter_deg=0.0,
        ),
        seed=11,
    )
    fg = sim_glare.read()
    fng = sim_no_glare.read()
    assert fg is not None and fng is not None
    assert float(fg.image.mean()) > float(fng.image.mean())


def test_minimap_renders_top_down_real_car_sprite_at_physical_scale() -> None:
    from src.simulator.track import _get_car_top_sprite

    sprite = _get_car_top_sprite()
    assert sprite is not None
    assert sprite.ndim == 3 and sprite.shape[2] == 4

    track = Track.from_yaml(TRACK_LAB_C, theme="dark_mat")
    x, y, h = track.start_pose()
    cfg = CarPhysicsConfig()
    mini = track.render_top_down(x, y, h, size=360, car_length_m=cfg.car_length_m, car_width_m=cfg.car_width_m)
    assert mini.shape == (360, 360, 3)

    # Compare against empty mat resized without car -> difference region matches exact physical car footprint
    mat = track.get_mat_image()
    mh, mw = mat.shape[:2]
    scale = min(360 / mw, 360 / mh)
    new_w, new_h = int(round(mw * scale)), int(round(mh * scale))
    ox, oy = (360 - new_w) // 2, (360 - new_h) // 2
    base = np.full((360, 360, 3), (30, 30, 34), dtype=np.uint8)
    base[oy : oy + new_h, ox : ox + new_w] = cv2.resize(mat, (new_w, new_h), interpolation=cv2.INTER_AREA)

    diff_mask = np.abs(mini.astype(np.int16) - base.astype(np.int16)).max(axis=2) > 15
    ys, xs = np.where(diff_mask)
    assert len(xs) > 30
    px_per_m = track.ppm * scale
    expected_len = cfg.car_length_m * px_per_m
    expected_wid = cfg.car_width_m * px_per_m
    bbox_w = int(xs.max() - xs.min() + 1)
    bbox_h = int(ys.max() - ys.min() + 1)
    # Longest and shortest bbox sides stay close to true physical car length & width (within +5px for drop shadow/rotation)
    assert abs(max(bbox_w, bbox_h) - expected_len) <= 5.0
    assert abs(min(bbox_w, bbox_h) - expected_wid) <= 5.0

