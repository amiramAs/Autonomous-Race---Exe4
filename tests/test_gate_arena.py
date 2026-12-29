"""Phase 2 tests for the M8 2x2 m Gate-Arena 3D FPV Simulator (auto-marked phase2 by conftest.py)."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from src.core.models import ControlCommand
from src.gates.spec import DEFAULT_GATE_SPEC_PATH, load_gate_spec
from src.simulator.gate_arena import (
    ROOM_HALF_SIZE_M,
    SAFE_PROP_HALF_SIZE_M,
    SUPPORTED_FLOOR_THEMES,
    SUPPORTED_REALISM_PROFILES,
    _gate_visibility_ok,
    generate_gate_arena_layout,
)
from src.simulator.gate_env import GateArenaSimulator
from src.simulator.gate_renderer import RivalCarVisual
from src.simulator.physics import CarPhysicsConfig
from src.simulator.track import wrap_angle


@pytest.mark.parametrize("seed", [1, 7, 42, 99, 123, 256, 777, 1337, 2026, 9999])
def test_standard_layout_generator_guarantees_bounds_spacing_and_visibility(seed: int) -> None:
    spec = load_gate_spec(DEFAULT_GATE_SPEC_PATH)
    layout = generate_gate_arena_layout(spec, seed=seed, difficulty="standard")

    assert len(layout.gates) == spec.gate_count == 10
    half_outer = 0.5 * spec.geometry.outer_width_m
    half_zone = 0.5 * spec.arena_width_m

    # Every gate and its outer pillars must remain inside the 2x2 m gate zone
    for g in layout.gates:
        p1, p2 = g.arch_endpoints_xy(half_outer)
        for px, py in (p1, p2, (g.x, g.y)):
            assert abs(px) <= half_zone + 1e-6
            assert abs(py) <= half_zone + 1e-6

    # Consecutive spacing in [min_gate_spacing_m, max_gate_spacing_m] and strict unobstructed FOV visibility
    for i in range(len(layout.gates) - 1):
        g_curr, g_next = layout.gates[i], layout.gates[i + 1]
        dist = math.hypot(g_next.x - g_curr.x, g_next.y - g_curr.y)
        assert spec.min_gate_spacing_m <= dist <= spec.max_gate_spacing_m + 1e-6
        assert _gate_visibility_ok(g_curr, g_next, list(layout.gates), half_outer, max_fov_half_deg=34.0)

    # Randomized per-gate colors (at least 5 distinct colors across 10 gates)
    assert len({g.color_bgr for g in layout.gates}) >= 5

    # All room props sit strictly outside the 2.5x2.5 m safe core and inside 4x4 m room
    assert len(layout.props) >= 6
    for prop in layout.props:
        assert max(abs(prop.x), abs(prop.y)) >= SAFE_PROP_HALF_SIZE_M
        assert abs(prop.x) < ROOM_HALF_SIZE_M
        assert abs(prop.y) < ROOM_HALF_SIZE_M


def test_hard_layout_includes_sharp_off_fov_turn() -> None:
    spec = load_gate_spec(DEFAULT_GATE_SPEC_PATH)
    layout = generate_gate_arena_layout(spec, seed=42, difficulty="hard")
    assert len(layout.gates) == 10

    max_turn_deg = 0.0
    for i in range(len(layout.gates) - 1):
        g1, g2 = layout.gates[i], layout.gates[i + 1]
        bearing = math.atan2(g2.y - g1.y, g2.x - g1.x)
        rel = abs(math.degrees(wrap_angle(bearing - g1.heading)))
        max_turn_deg = max(max_turn_deg, rel)
    assert max_turn_deg >= 42.0


@pytest.mark.parametrize("profile", ["clean", "realistic"])
def test_aruco_detection_backface_culling_and_solvepnp_accuracy(profile: str) -> None:
    """Verify real cv2.aruco + cv2.solvePnP detect front/back markers and traffic light #60 accurately."""
    sim = GateArenaSimulator(
        seed=42,
        realism_profile=profile,  # type: ignore[arg-type]
        traffic_light_mode="green",
        traffic_light_side="right",
    )
    aruco_dict = sim.spec.aruco.get_dictionary()
    detector = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())

    # 1. At Gate 1 start pose (~0.40 m in front): detect Gate 1 front markers + Traffic Light #60, ZERO back markers
    frame_front = sim.read()
    assert frame_front is not None
    corners, ids, _ = detector.detectMarkers(frame_front.image)
    detected_front = set(int(x) for x in ids.flatten()) if ids is not None else set()

    # Gate 1 front IDs are {0, 1, 2}; back IDs are {3, 4}; traffic light anchor is 60
    assert len(detected_front & {0, 1, 2}) >= 2, f"Expected Gate 1 front markers in {detected_front}"
    assert sim.spec.aruco.traffic_light_anchor_id in detected_front, f"Expected ArUco #60 in {detected_front}"
    assert len(detected_front & {3, 4}) == 0, f"Back markers leaked through front of Gate 1: {detected_front}"

    # 2. Verify cv2.solvePnP distance estimate on detected Gate 1 front marker (~0.40 m away)
    lookup = sim.spec.marker_lookup_table()
    dist_errors: list[float] = []
    K = sim.renderer.K
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    for c_arr, mid_arr in zip(corners, ids):
        mid = int(mid_arr[0])
        if mid not in (0, 1, 2):
            continue
        mp = lookup[mid]
        s_half = 0.5 * mp.size_m
        obj_pts = np.array(
            [[-s_half, s_half, 0.0], [s_half, s_half, 0.0], [s_half, -s_half, 0.0], [-s_half, -s_half, 0.0]],
            dtype=np.float64,
        )
        img_pts = c_arr.reshape(4, 2).astype(np.float64)
        ok, _rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist_coeffs, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok or not np.all(np.isfinite(tvec)):
            ok, _rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
        if ok and np.all(np.isfinite(tvec)):
            est_dist = float(np.linalg.norm(tvec))
            m_world = np.array(sim.layout.gate_by_number(1).local_to_world(*mp.center_3d_m))
            cam_world = np.array([sim.physics.state.x, sim.physics.state.y, sim.renderer.camera.cam_height_m])
            true_dist = float(np.linalg.norm(m_world - cam_world))
            dist_errors.append(abs(est_dist - true_dist))
    assert dist_errors, "solvePnP did not produce any Gate 1 estimates"
    assert min(dist_errors) < 0.065, f"solvePnP distance error too high: {dist_errors}"

    # 3. Place car ~0.40 m BEHIND Gate 1 looking back -> detect back markers {3, 4} and ZERO front markers {0, 1, 2}
    g1 = sim.layout.gate_by_number(1)
    fx, fy = g1.forward_xy
    sim.reset(x=g1.x + 0.40 * fx, y=g1.y + 0.40 * fy, heading=wrap_angle(g1.heading + math.pi))
    frame_back = sim.read()
    assert frame_back is not None
    _, ids_back, _ = detector.detectMarkers(frame_back.image)
    detected_back = set(int(x) for x in ids_back.flatten()) if ids_back is not None else set()
    assert len(detected_back & {3, 4}) >= 1, f"Expected Gate 1 back markers in {detected_back}"
    assert len(detected_back & {0, 1, 2}) == 0, f"Front markers leaked through back of Gate 1: {detected_back}"


def test_long_range_aruco_detection_at_85cm_realistic() -> None:
    """Top lintel marker (30 mm) should remain detectable up to ~0.85 m under realistic optics."""
    sim = GateArenaSimulator(seed=42, realism_profile="realistic", traffic_light_mode="green")
    g1 = sim.layout.gate_by_number(1)
    fx, fy = g1.forward_xy
    sim.reset(x=g1.x - 0.85 * fx, y=g1.y - 0.85 * fy, heading=g1.heading)

    frame = sim.read()
    assert frame is not None
    detector = cv2.aruco.ArucoDetector(sim.spec.aruco.get_dictionary(), cv2.aruco.DetectorParameters())
    _, ids, _ = detector.detectMarkers(frame.image)
    detected = set(int(x) for x in ids.flatten()) if ids is not None else set()
    assert len(detected & {0, 1, 2}) >= 1, f"Expected Gate 1 detectable at 0.85 m, got {detected}"


def test_sequential_gate_pass_false_start_and_reverse_rejection() -> None:
    phys_cfg = CarPhysicsConfig(command_latency_steps=0)
    sim = GateArenaSimulator(
        seed=42,
        realism_profile="clean",
        traffic_light_mode="red",
        physics_config=phys_cfg,
    )

    # Crossing Gate 1 on RED flags false_start=True and advances target_gate -> 2
    for _ in range(50):
        _, gt = sim.step(ControlCommand(wheel=50.0, speed=70.0))
        if gt.gates_passed >= 1:
            break
    assert gt.gates_passed == 1
    assert gt.target_gate == 2
    assert gt.false_start is True
    assert len(gt.split_times) == 1

    # Reset with GREEN -> clean pass has false_start=False
    sim.set_traffic_light_mode("green")
    sim.reset()
    for _ in range(50):
        _, gt = sim.step(ControlCommand(wheel=50.0, speed=70.0))
        if gt.gates_passed >= 1:
            break
    assert gt.gates_passed == 1
    assert gt.false_start is False

    # Passing Gate 1 BACKWARD (from +Y to -Y) must NOT count as a valid pass
    sim.reset()
    g1 = sim.layout.gate_by_number(1)
    fx, fy = g1.forward_xy
    sim.reset(x=g1.x + 0.15 * fx, y=g1.y + 0.15 * fy, heading=g1.heading)
    for _ in range(25):
        _, gt = sim.step(ControlCommand(wheel=50.0, speed=-70.0))
    assert gt.gates_passed == 0
    assert gt.target_gate == 1


def test_ghost_gate_pillars_vs_rigid_walls_and_props() -> None:
    phys_cfg = CarPhysicsConfig(command_latency_steps=0)
    sim = GateArenaSimulator(
        seed=42,
        realism_profile="clean",
        traffic_light_mode="green",
        physics_config=phys_cfg,
        headless=True,
    )

    # 1. Ghost pillar: driving directly through Gate 1 right pillar flags gate_collision WITHOUT stopping the car
    g1 = sim.layout.gate_by_number(1)
    px = g1.definition.marker_at("front", "right_pillar").center_x_mm / 1000.0
    start_w = g1.local_to_world(px, -0.15, 0.0)
    sim.reset(x=start_w[0], y=start_w[1], heading=g1.heading)

    saw_pillar_hit = False
    for _ in range(25):
        _, gt = sim.step(ControlCommand(wheel=50.0, speed=70.0))
        if gt.gate_collision:
            saw_pillar_hit = True
    assert saw_pillar_hit is True
    assert gt.gate_collision_count >= 1
    _, ly_final = g1.world_to_local_2d(gt.x, gt.y)
    assert ly_final > 0.10  # Car passed straight through ghost pillar

    # 2. Rigid 4x4 m wall: car cannot exit [-2.0, +2.0] and wall_collision triggers
    sim.reset(x=1.80, y=0.0, heading=0.0)
    saw_wall = False
    for _ in range(25):
        _, gt = sim.step(ControlCommand(wheel=50.0, speed=80.0))
        if gt.wall_collision:
            saw_wall = True
    assert saw_wall is True
    assert gt.x < ROOM_HALF_SIZE_M

    # 3. Rigid >2.5x2.5 m room prop: car is physically blocked outside collision_radius
    prop = sim.layout.props[0]
    approach_x = prop.x - (prop.collision_radius_m + 0.16)
    sim.reset(x=approach_x, y=prop.y, heading=0.0)
    saw_prop = False
    for _ in range(30):
        _, gt = sim.step(ControlCommand(wheel=50.0, speed=80.0))
        if gt.prop_collision:
            saw_prop = True
    assert saw_prop is True
    assert math.hypot(gt.x - prop.x, gt.y - prop.y) >= prop.collision_radius_m


def test_traffic_light_auto_countdown_and_physics_turn_scrub() -> None:
    # Auto traffic light transitions red -> yellow -> green
    sim_auto = GateArenaSimulator(seed=7, realism_profile="clean", traffic_light_mode="auto", headless=True)
    assert sim_auto.traffic_light_state == "red"
    states_seen = {sim_auto.traffic_light_state}
    for _ in range(180):  # 7.2 seconds @ 25 FPS
        _, gt = sim_auto.step(ControlCommand.stop())
        states_seen.add(gt.traffic_light_state)
    assert states_seen == {"red", "yellow", "green"}
    assert sim_auto.traffic_light_state == "green"

    # Realistic profile applies wheel-scrub speed drag during full-lock turns compared to clean
    cfg = CarPhysicsConfig(command_latency_steps=0)
    s_clean = GateArenaSimulator(seed=42, realism_profile="clean", physics_config=cfg, headless=True)
    s_real = GateArenaSimulator(seed=42, realism_profile="realistic", physics_config=cfg, headless=True)
    s_real._run_battery_scale = 1.0  # Isolate wheel scrub effect
    for _ in range(25):
        _, gt_c = s_clean.step(ControlCommand(wheel=100.0, speed=80.0))
        _, gt_r = s_real.step(ControlCommand(wheel=100.0, speed=80.0))
    assert gt_r.speed < gt_c.speed * 0.90


def test_all_floor_themes_realism_profiles_minimap_and_rival_car() -> None:
    sim = GateArenaSimulator(seed=42, traffic_light_mode="green")
    g1 = sim.layout.gate_by_number(1)
    sim.set_other_cars([RivalCarVisual(x=g1.x, y=g1.y, heading=g1.heading, marker_id=70)])

    for floor in SUPPORTED_FLOOR_THEMES:
        sim.set_floor_theme(floor)
        frame = sim.read()
        assert frame is not None
        assert frame.image.shape == (360, 640, 3)

    for profile in SUPPORTED_REALISM_PROFILES:
        sim.set_realism_profile(profile)
        frame = sim.read()
        assert frame is not None
        assert frame.image.shape == (360, 640, 3)

    mini = sim.render_top_down(size=360)
    assert mini.shape == (360, 360, 3)

    # Verify photographic top-down car sprite helper supports both native yellow and tinted red cars
    from src.simulator.track import draw_car_top_sprite, get_tinted_car_top_sprite

    yellow_sp = get_tinted_car_top_sprite(None)
    red_sp = get_tinted_car_top_sprite((52, 62, 228))
    assert yellow_sp is not None and red_sp is not None
    assert yellow_sp.shape == red_sp.shape
    assert not np.array_equal(yellow_sp[:, :, :3], red_sp[:, :, :3])

    blank = np.zeros((64, 64, 3), dtype=np.uint8)
    assert draw_car_top_sprite(blank, 32.0, 32.0, 0.35, 24.0, 11.0, tint_bgr=(52, 62, 228)) is True
    assert int(blank.sum()) > 0


def test_camera_jitter_is_zero_when_stationary_and_scales_with_speed() -> None:
    from dataclasses import replace

    from src.simulator.gate_renderer import GateRealismConfig

    sim = GateArenaSimulator(seed=42, realism_profile="realistic", traffic_light_mode="green")
    # Isolate chassis jitter (disable pixel noise / exposure flicker)
    jitter_only = replace(
        GateRealismConfig.from_profile("realistic"),
        gaussian_noise_std=0.0,
        brightness_jitter=0.0,
    )
    sim.renderer.set_realism(jitter_only)

    # Stationary (speed == 0): consecutive frames must be bit-identical (zero camera shake)
    f1 = sim.read()
    f2 = sim.read()
    assert f1 is not None and f2 is not None
    assert np.array_equal(f1.image, f2.image)

    # Moving at speed: chassis jitter activates subtly
    img_m1 = sim.renderer.render(
        sim.layout, car_x=sim.physics.state.x, car_y=sim.physics.state.y, heading=sim.physics.state.heading, speed_mps=0.6
    )
    img_m2 = sim.renderer.render(
        sim.layout, car_x=sim.physics.state.x, car_y=sim.physics.state.y, heading=sim.physics.state.heading, speed_mps=0.6
    )
    assert not np.array_equal(img_m1, img_m2)

