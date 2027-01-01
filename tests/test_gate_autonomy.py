"""Phase 2 tests for M9: GatePerception, GateArenaMapper (2D SLAM), Traffic Light, GateController, and Arcade HUD."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.autonomy.gate_benchmark import compute_map_position_error_vs_gt, run_gate_benchmark_episode
from src.autonomy.gate_controller import GateControllerConfig, GateNavigationController
from src.autonomy.gate_mapper import GATES_MAP_CSV_HEADER, GateArenaMapper
from src.autonomy.gate_perception import GatePerception
from src.core.models import ControlCommand
from src.simulator.gate_env import GateArenaSimulator
from src.simulator.track import wrap_angle
from src.telemetry.gate_overlay import GateOverlayRenderer
from src.telemetry.recorder import RaceRecorder


def test_gate_perception_multimarker_solvepnp_and_back_disambiguation() -> None:
    sim = GateArenaSimulator(seed=42, realism_profile="realistic", traffic_light_mode="green", traffic_light_side="right")
    perc = GatePerception(sim.spec)

    # 1. Front view at start pose (~0.40 m ahead of Gate 1)
    frame_f = sim.read()
    assert frame_f is not None
    st_f = perc.process(frame_f, target_gate=1)
    assert st_f.is_valid is True
    assert st_f.target_observation is not None
    obs1 = st_f.target_observation
    assert obs1.gate_number == 1
    assert obs1.side == "front"
    assert abs(obs1.forward_m - 0.40) < 0.06
    assert abs(obs1.right_m) < 0.05

    # Background gates within reliable ArUco range (<=1.0m, >=8px markers) are also detected for live 2D mapping!
    g1 = sim.layout.gate_by_number(1)
    fx, fy = g1.forward_xy
    sim.reset(x=g1.x - 0.15 * fx, y=g1.y - 0.15 * fy, heading=g1.heading)
    frame_mid = sim.read()
    assert frame_mid is not None
    st_mid = perc.process(frame_mid, target_gate=1)
    assert len(st_mid.observations) >= 1

    # 2. Rear view (~0.40 m behind Gate 1 looking back)
    sim.reset(x=g1.x + 0.40 * fx, y=g1.y + 0.40 * fy, heading=wrap_angle(g1.heading + math.pi))
    frame_b = sim.read()
    assert frame_b is not None
    st_b = perc.process(frame_b, target_gate=1)
    assert st_b.target_observation is not None
    assert st_b.target_observation.side == "back"
    assert abs(st_b.target_observation.forward_m - 0.40) < 0.08


def test_traffic_light_detector_classifications_and_green_debounce() -> None:
    sim = GateArenaSimulator(seed=42, realism_profile="realistic", traffic_light_mode="red", traffic_light_side="right")
    perc = GatePerception(sim.spec, green_debounce_frames=3)

    # RED
    f_red = sim.read()
    assert f_red is not None
    tl_red = perc.process(f_red, target_gate=1).traffic_light
    assert tl_red.anchor_detected is True
    assert tl_red.raw_color == "red"
    assert tl_red.green_confirmed is False

    # YELLOW
    sim.set_traffic_light_mode("yellow")
    f_yel = sim.read()
    assert f_yel is not None
    tl_yel = perc.process(f_yel, target_gate=1).traffic_light
    assert tl_yel.raw_color == "yellow"
    assert tl_yel.green_confirmed is False

    # GREEN requires 3 consecutive frames before green_confirmed=True
    sim.set_traffic_light_mode("green")
    for idx in range(3):
        f_grn = sim.read()
        assert f_grn is not None
        tl_grn = perc.process(f_grn, target_gate=1).traffic_light
        assert tl_grn.raw_color == "green"
        assert tl_grn.green_confirmed is (idx == 2)


def test_passive_2d_slam_accuracy_and_gates_map_csv_export(tmp_path: Path) -> None:
    """Validate passive GateArenaMapper accuracy against simulator GT and verify gates_map.csv schema."""
    sim = GateArenaSimulator(seed=42, realism_profile="realistic", traffic_light_mode="green")
    perc = GatePerception(sim.spec)
    mapper = GateArenaMapper(
        physics_config=sim.physics.config,
        delay_steps=sim.physics.config.command_latency_steps,
    )
    overlay = GateOverlayRenderer(gate_count=sim.spec.gate_count)

    # Drive straight through Gate 1 passively while recording original.mp4, overlay.mp4, commands.csv, gates_map.csv
    rec_dir = tmp_path / "gate_run_01"
    with sim, RaceRecorder(rec_dir, fps=sim.fps) as rec:
        rec.set_gates_mapper(mapper)
        for _ in range(75):
            frame = sim.read()
            assert frame is not None
            gt_pre = sim.get_ground_truth()
            p_state = perc.process(frame, target_gate=gt_pre.target_gate)
            snap = mapper.update(p_state)
            cmd = ControlCommand(wheel=50.0, speed=40.0)
            ovl = overlay.render(
                frame,
                p_state,
                cmd,
                map_snapshot=snap,
                target_gate=gt_pre.target_gate,
                gates_passed=gt_pre.gates_passed,
                just_passed_gate=gt_pre.just_passed_gate,
                split_time_s=gt_pre.split_times[-1] if gt_pre.split_times else None,
            )
            assert ovl.shape == frame.image.shape
            rec.record(frame, ovl, cmd)
            mapper.predict_odometry(cmd, sim.dt)
            sim.send(cmd)
            gt_post = sim.get_ground_truth()
            if gt_post.just_passed_gate is not None:
                mapper.mark_gate_passed(gt_post.just_passed_gate, frame.timestamp)

    # Verify Gate 1 mapped accurately near (+0.40, 0.0) in start-relative frame
    g1_mapped = mapper.get_gate(1)
    assert g1_mapped is not None
    assert abs(g1_mapped.x_m - 0.40) < 0.08
    assert abs(g1_mapped.y_m) < 0.08
    assert g1_mapped.passed_time is not None

    mapped_cnt, mean_err = compute_map_position_error_vs_gt(sim, mapper)
    assert mapped_cnt >= 2
    assert mean_err is not None and mean_err < 0.25

    # Verify gates_map.csv exists alongside commands.csv with exact expected columns
    assert (rec_dir / "commands.csv").exists()
    gates_csv = rec_dir / "gates_map.csv"
    assert gates_csv.exists()
    with gates_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert tuple(rows[0]) == GATES_MAP_CSV_HEADER
    assert len(rows) >= 3  # Header + Gate 1 + at least one background gate
    g1_row = next(r for r in rows[1:] if int(r[0]) == 1)
    assert float(g1_row[1]) >= 0.0  # first_seen_time
    assert g1_row[7] != ""          # passed_time recorded


def test_autonomous_completes_all_10_gates_standard_realistic_zero_false_start() -> None:
    res, mapper = run_gate_benchmark_episode(
        seed=42,
        difficulty="standard",
        realism_profile="realistic",
        traffic_light_mode="auto",
        max_duration_s=55.0,
    )
    assert res.false_start is False
    assert res.gates_passed_gt == 10
    assert res.race_finished is True
    assert res.gates_mapped_count == 10
    assert res.mean_map_pos_error_m is not None and res.mean_map_pos_error_m < 0.45
    # Forward-biased rule: on standard visible layouts, car should need virtually zero reverse!
    assert res.reverse_frames <= 30


def test_active_reverse_search_activates_when_no_line_of_sight() -> None:
    """When car starts facing away from Gate 1 (no line-of-sight), controller engages SEARCH_REVERSE and recovers."""
    sim = GateArenaSimulator(seed=42, realism_profile="realistic", traffic_light_mode="green")
    g1 = sim.layout.gate_by_number(1)
    fx, fy = g1.forward_xy
    # Start 45 cm in front of Gate 1, but rotated 115 degrees away so Gate 1 is completely out of FOV!
    sim.reset(x=g1.x - 0.45 * fx, y=g1.y - 0.45 * fy, heading=wrap_angle(g1.heading + math.radians(115.0)))

    perc = GatePerception(sim.spec)
    mapper = GateArenaMapper(
        physics_config=sim.physics.config,
        delay_steps=sim.physics.config.command_latency_steps,
    )
    ctrl = GateNavigationController(
        GateControllerConfig(gate_count=10, wait_for_traffic_light=False),
        physics_config=sim.physics.config,
    )

    saw_reverse = False
    passed_g1 = False
    for _ in range(350):  # Up to 14 seconds
        frame = sim.read()
        assert frame is not None
        p_state = perc.process(frame, target_gate=ctrl._target_gate)
        mapper.update(p_state)
        dec = ctrl.compute(p_state, mapper, sim.dt)
        if dec.mode == "SEARCH_REVERSE" and dec.command.speed < -5.0:
            saw_reverse = True
        ctrl.notify_executed_command(dec.command, sim.dt)
        mapper.predict_odometry(dec.command, sim.dt)
        sim.send(dec.command)
        if sim.get_ground_truth().gates_passed >= 1:
            passed_g1 = True
            break

    assert saw_reverse is True
    assert passed_g1 is True


def test_gate_overlay_deduplicates_duplicate_pass_banner_triggers() -> None:
    """Passing under a gate must show the checkpoint toast ONCE even if GT and controller fire ~0.5s apart."""
    from src.autonomy.gate_controller import GateControlDecision
    from src.autonomy.gate_perception import GatePerceptionState
    from src.core.models import Frame

    ovl = GateOverlayRenderer(gate_count=10, pass_anim_duration_s=0.95)
    raw = np.full((360, 640, 3), (120, 120, 120), dtype=np.uint8)
    cmd = ControlCommand(wheel=50.0, speed=50.0)

    def _frame(fid: int, ts: float) -> Frame:
        return Frame(image=raw, frame_id=fid, timestamp=ts, fps=25.0)

    def _perc(fid: int, ts: float) -> GatePerceptionState:
        return GatePerceptionState(is_valid=True, frame_id=fid, timestamp=ts)

    # 1. t=3.0s: Simulator ground truth crosses Gate 1 first (controller still in COMMIT_PASS)
    dec_commit = GateControlDecision(
        command=cmd, mode="COMMIT_PASS", target_gate=1, gates_passed=0, just_passed_gate=None,
        last_split_time_s=None, split_times=(),
    )
    ovl.render(
        _frame(75, 3.0), _perc(75, 3.0), cmd,
        decision=dec_commit, target_gate=2, gates_passed=1,
        just_passed_gate=1, split_time_s=3.0, elapsed_time=3.0,
    )
    assert ovl._last_anim_gate == 1
    assert ovl._anim_start_t == pytest.approx(3.0)

    # 2. t=3.5s (~0.5s later): Controller finishes COMMIT_PASS and emits decision.just_passed_gate=1
    dec_late = GateControlDecision(
        command=cmd, mode="APPROACH_GATE", target_gate=2, gates_passed=1, just_passed_gate=1,
        last_split_time_s=3.5, split_times=(3.5,),
    )
    ovl.render(
        _frame(88, 3.5), _perc(88, 3.5), cmd,
        decision=dec_late, target_gate=2, gates_passed=1,
        just_passed_gate=None, split_time_s=3.0, elapsed_time=3.5,
    )
    # Must NOT restart animation timestamp!
    assert ovl._anim_start_t == pytest.approx(3.0)

    # 3. t=4.1s (> 3.0 + 0.95s, but < 3.5 + 0.95s): Toast must already be finished, NOT showing a second time!
    ovl_clean = GateOverlayRenderer(gate_count=10, pass_anim_duration_s=0.95)
    dec_steady = GateControlDecision(
        command=cmd, mode="APPROACH_GATE", target_gate=2, gates_passed=1, just_passed_gate=None,
        last_split_time_s=3.5, split_times=(3.5,),
    )
    img_after = ovl.render(_frame(102, 4.1), _perc(102, 4.1), cmd, decision=dec_steady, elapsed_time=4.1)
    img_clean = ovl_clean.render(_frame(102, 4.1), _perc(102, 4.1), cmd, decision=dec_steady, elapsed_time=4.1)
    assert np.array_equal(img_after, img_clean)

    # 4. Gate 2 triggers cleanly once; green full-screen flash appears immediately on pass
    assert ovl.trigger_pass_animation(2, 6.0, split_time=6.0) is True
    assert ovl.trigger_pass_animation(2, 6.45, split_time=6.45) is False
    img_flash = ovl.render(_frame(150, 6.04), _perc(150, 6.04), cmd, decision=dec_steady, elapsed_time=6.04)
    # Bottom-left corner border flashes green (G channel strongly exceeds R & B)
    corner_px = img_flash[358, 2]
    assert int(corner_px[1]) > int(corner_px[0]) + 40 and int(corner_px[1]) > int(corner_px[2]) + 40

    # 5. FINISH (gate 10) stays visible indefinitely past pass_anim_duration_s until reset()
    assert ovl.trigger_pass_animation(10, 15.0, split_time=15.0) is True
    dec_fin = GateControlDecision(
        command=ControlCommand.stop(), mode="FINISH", target_gate=None, gates_passed=10,
        just_passed_gate=None, last_split_time_s=15.0, split_times=(15.0,),
    )
    img_fin_late = ovl.render(_frame(500, 22.0), _perc(500, 22.0), ControlCommand.stop(), decision=dec_fin, elapsed_time=22.0)
    ovl_no_banner = GateOverlayRenderer(gate_count=10, pass_anim_duration_s=0.95)
    img_plain = ovl_no_banner.render(_frame(500, 22.0), _perc(500, 22.0), ControlCommand.stop(), target_gate=None, gates_passed=0, elapsed_time=22.0)
    # Center banner area below HUD must still differ strongly from plain canvas 7 seconds after finish!
    banner_diff = float(np.mean(np.abs(img_fin_late[120:230, 180:460].astype(np.float32) - img_plain[120:230, 180:460].astype(np.float32))))
    assert banner_diff > 20.0

    ovl.reset()
    assert ovl.trigger_pass_animation(1, 1.0, split_time=1.0) is True


def test_gate_overlay_stage1_hud_and_realistic_minimap_sprites() -> None:
    """Verify Stage 1 PC HUD styling, Hebrew real-car WiFi badge, and realistic minimap sprite assets."""
    from src.autonomy.gate_mapper import MapSnapshot, MappedGate, MappedRival
    from src.autonomy.gate_perception import GatePerceptionState
    from src.core.models import Frame
    from src.telemetry.gate_overlay import _load_asset

    for asset_key in ("gate_arch", "gate_finish", "start_pad", "floor_tile"):
        img = _load_asset(asset_key)
        assert img is not None and img.size > 0, f"Missing realistic minimap asset: {asset_key}"

    raw = np.full((360, 640, 3), (110, 115, 120), dtype=np.uint8)
    raw_copy = raw.copy()
    frame = Frame(image=raw, frame_id=33, timestamp=4.2, fps=25.0)
    perc = GatePerceptionState(is_valid=True, frame_id=33, timestamp=4.2)
    snap = MapSnapshot(
        car_x=0.5,
        car_y=0.1,
        car_heading=0.2,
        gates={
            1: MappedGate(1, 0.0, 2.0, 0.4, 0.0, 0.0, 8, 20.0, passed_time=1.8),
            2: MappedGate(2, 0.5, 4.0, 0.9, 0.3, 0.6, 5, 12.0, passed_time=None),
            10: MappedGate(10, 1.0, 4.0, 0.2, 0.8, -1.2, 4, 8.0, passed_time=None),
        },
        trail_xy=((0.0, 0.0), (0.25, 0.05), (0.5, 0.1)),
        rival=MappedRival(x_m=0.8, y_m=0.25, last_seen_time=4.2, age_s=0.0, live=True),
    )
    cmd = ControlCommand(wheel=82.6, speed=36.3)

    ovl = GateOverlayRenderer(gate_count=10)
    out_sim = ovl.render(
        frame, perc, cmd, map_snapshot=snap, target_gate=2, gates_passed=1,
        ctrl_mode="APPROACH_GATE", traffic_light_color="green", measured_fps=71.6,
        mode="GATES:AUTO", elapsed_time=4.2,
    )
    out_real = ovl.render(
        frame, perc, cmd, map_snapshot=snap, target_gate=2, gates_passed=1,
        ctrl_mode="APPROACH_GATE", traffic_light_color="green", measured_fps=71.6,
        mode="REAL:AUTO", elapsed_time=4.2, car_name="מאור_2", wifi_last4="1291",
    )

    assert np.array_equal(frame.image, raw_copy)
    assert out_sim.shape == raw.shape
    assert out_real.shape == raw.shape
    # Stage 1 signature cyan trim line at bottom of 82px HUD bar
    trim_px = out_sim[81, 40]
    assert int(trim_px[0]) > 200 and int(trim_px[1]) > 180
    # Real car Hebrew name + WiFi badge rendered in Row 1
    row1_diff = float(np.mean(np.abs(out_real[:28, 90:310].astype(np.float32) - out_sim[:28, 90:310].astype(np.float32))))
    assert row1_diff > 3.0
    # Realistic textured bottom-right minimap has rich non-flat visual detail
    minimap_roi = out_sim[360 - 160 : 360 - 10, 640 - 160 : 640 - 10]
    assert float(np.std(minimap_roi)) > 18.0


def test_traffic_light_gamma_fallback_and_strict_wait_guard() -> None:
    """Priority 1: bloomed/overexposed #60 is recovered by gamma fallback, and strict wait prevents red false start."""
    from src.autonomy.gate_perception import GatePerceptionState
    from src.core.models import Frame

    perc = GatePerception()
    # Render a bright/bloomed smartphone screen with #60 where black bits are washed out to gray ~135
    aruco_dict = perc.spec.aruco.get_dictionary()
    raw_m = cv2.aruco.generateImageMarker(aruco_dict, 60, 42, borderBits=1)
    # Simulate strong camera bloom/overexposure: black bits lifted to 145, white bits clipped at 255
    bloomed = np.where(raw_m > 127, 255, 145).astype(np.uint8)
    bloomed_bgr = cv2.cvtColor(bloomed, cv2.COLOR_GRAY2BGR)
    bloomed_bgr = cv2.GaussianBlur(bloomed_bgr, (3, 3), 0.8)

    canvas = np.full((360, 640, 3), (35, 38, 42), dtype=np.uint8)
    # Bright white quiet zone + bloomed #60 (small perimeter to also exercise minMarkerPerimeterRate=0.012)
    cv2.rectangle(canvas, (285, 60), (355, 130), (255, 255, 255), -1)
    canvas[74:116, 299:341] = bloomed_bgr

    st = perc.process(Frame(image=canvas, frame_id=1, timestamp=0.1), target_gate=1, detect_rival=False)
    assert st.traffic_light.anchor_detected is True

    # Strict wait (no_anchor_release_s=None): car must stay in WAIT_GREEN past 5s without seeing #60
    ctrl = GateNavigationController(
        GateControllerConfig(wait_for_traffic_light=True, no_anchor_release_s=None)
    )
    mapper = GateArenaMapper(delay_steps=0)
    empty_st = GatePerceptionState(is_valid=True, frame_id=1, timestamp=0.0)
    for i in range(150):  # 6.0 seconds at 25 Hz
        dec = ctrl.compute(
            GatePerceptionState(is_valid=True, frame_id=i, timestamp=i * 0.04),
            mapper,
            0.04,
        )
        assert dec.mode == "WAIT_GREEN"
        assert dec.command.speed == 0.0
    assert empty_st.is_valid is True


def test_visual_rival_rejects_warm_wood_parquet_floor() -> None:
    """Priority 2: warm wood/parquet floor under a dark shadow must NOT trigger a visual rival detection."""
    from src.core.models import Frame

    perc = GatePerception(visual_rival_confirm_frames=1)
    # Construct warm parquet floor (BGR=(48, 86, 138) -> HSV H~17, S~166, V~138) with dark shadow box on floor
    canvas = np.full((360, 640, 3), (48, 86, 138), dtype=np.uint8)
    # Upper wall above horizon
    canvas[:165, :] = (200, 204, 208)
    # Dark matte-black object sitting on the parquet floor (would previously trigger pod + floor=body!)
    cv2.rectangle(canvas, (295, 190), (345, 222), (24, 24, 24), -1)

    for i in range(5):
        st = perc.process(Frame(image=canvas, frame_id=i + 1, timestamp=0.04 * (i + 1)), target_gate=1, detect_rival=True)
        assert st.rival.detected is False


def test_single_marker_yaw_and_untrusted_map_do_not_flip_steering() -> None:
    """Priority 3: single-marker flipped yaw and untrusted mapped gate never steer away from the gate."""
    from src.autonomy.gate_mapper import MappedGate
    from src.autonomy.gate_perception import GateObservation, GatePerceptionState

    ctrl = GateNavigationController(GateControllerConfig(wait_for_traffic_light=False))
    mapper = GateArenaMapper(delay_steps=0)

    # Gate 1 is on the LEFT (right_m = -0.18 m), but single-marker yaw flipped wildly to -62 deg!
    obs_left = GateObservation(
        gate_number=1,
        side="front",
        marker_ids=(0,),  # single marker!
        forward_m=0.60,
        right_m=-0.18,
        distance_m=math.hypot(0.60, -0.18),
        bearing_rad=math.atan2(-0.18, 0.60),
        rel_gate_yaw_rad=math.radians(-62.0),
        center_px=(240.0, 180.0),
        bbox_px=(220, 150, 260, 210),
        marker_corners_px=(),
        confidence=0.45,
    )
    aim_fwd, aim_right = ctrl._compute_aim_in_car_frame(obs_left)
    assert aim_fwd == pytest.approx(obs_left.forward_m)
    assert aim_right == pytest.approx(obs_left.right_m)
    assert aim_right < 0.0  # Must aim LEFT toward the gate!

    # Feed 1 direct frame so controller records _last_front_bearing_rad < 0, then lose camera sight
    # while map has an untrusted single-marker gate (trusted_anchor_obs=0) with flipped yaw=+65 deg!
    p1 = GatePerceptionState(is_valid=True, frame_id=1, timestamp=0.04, observations=(obs_left,), target_observation=obs_left)
    ctrl.compute(p1, mapper, 0.04)
    mapper._gates[1] = MappedGate(
        gate_id=1,
        first_seen_time=0.0,
        last_updated_time=0.04,
        x_m=0.55,
        y_m=-0.18,
        yaw_rad=math.radians(-70.0),  # Flipped yaw would place front_approach_point on the RIGHT (+y)!
        observations=1,
        weight_sum=0.4,
        trusted_anchor_obs=0,
    )
    p_lost = GatePerceptionState(is_valid=True, frame_id=2, timestamp=0.08, observations=(), target_observation=None)
    dec = ctrl.compute(p_lost, mapper, 0.04)
    assert dec.command.wheel < 50.0  # Must steer LEFT toward the gate, NEVER break right!


def test_low_speed_commit_pass_and_stuck_detector_guards() -> None:
    """Priority 4: low speed does not falsely confirm gate pass while gate is ahead or falsely trigger stuck recovery."""
    from src.autonomy.gate_perception import GateObservation, GatePerceptionState

    ctrl = GateNavigationController(GateControllerConfig(wait_for_traffic_light=False, race_mode=False))
    ctrl.set_effective_speed_scale(0.25)
    mapper = GateArenaMapper(delay_steps=0)

    # 1. Slow approach at 25% speed: small steady progress (2 cm over 1.2s) must NOT trigger STUCK_RECOVERY
    for i in range(30):
        fwd = 0.60 - 0.002 * i  # Slowly closing at ~5 cm/s
        obs = GateObservation(
            gate_number=1, side="front", marker_ids=(0, 2),
            forward_m=fwd, right_m=0.0, distance_m=fwd, bearing_rad=0.0, rel_gate_yaw_rad=0.0,
            center_px=(320.0, 180.0), bbox_px=(260, 150, 380, 210), marker_corners_px=(), confidence=0.8,
        )
        ps = GatePerceptionState(
            is_valid=True, frame_id=i + 1, timestamp=0.04 * (i + 1),
            observations=(obs,), target_observation=obs, motion_score=0.5,
        )
        dec = ctrl.compute(ps, mapper, 0.04)
        assert dec.mode == "APPROACH_GATE"
        exec_cmd = ControlCommand(wheel=dec.command.wheel, speed=dec.command.speed * 0.25)
        ctrl.notify_executed_command(exec_cmd, 0.04)

    # 2. Enter COMMIT_PASS at fwd=0.19m while gate remains clearly in front (0.18m > 0.14m):
    # Even past nominal 0.44s commit_duration_s, controller must NOT advance passed gate while still in front!
    obs_close = GateObservation(
        gate_number=1, side="front", marker_ids=(0, 2),
        forward_m=0.18, right_m=0.0, distance_m=0.18, bearing_rad=0.0, rel_gate_yaw_rad=0.0,
        center_px=(320.0, 180.0), bbox_px=(220, 130, 420, 230), marker_corners_px=(), confidence=0.85,
    )
    for i in range(60):  # 2.4 seconds at 25% speed with Gate 1 still at 0.18m ahead!
        ps = GatePerceptionState(
            is_valid=True, frame_id=100 + i, timestamp=4.0 + 0.04 * i,
            observations=(obs_close,), target_observation=obs_close, motion_score=2.0,
        )
        dec = ctrl.compute(ps, mapper, 0.04)
        assert dec.gates_passed == 0
        assert dec.target_gate == 1
        ctrl.notify_executed_command(ControlCommand(wheel=dec.command.wheel, speed=dec.command.speed * 0.25), 0.04)


def test_traffic_light_affine_projection_and_hue_gated_green_no_yellow_bleed() -> None:
    """Tiny ~14px #60 with 1px corner jitter + bright green lamp bleeding upward must classify GREEN, never YELLOW."""
    perc = GatePerception()
    canvas = np.full((360, 640, 3), (18, 20, 24), dtype=np.uint8)
    # Place a small 14px anchor at (300, 100) with 1px perspective corner jitter on BR corner
    jittered_corners = np.array(
        [[[300.0, 100.0], [314.0, 100.0], [315.0, 113.0], [300.0, 114.0]]],
        dtype=np.float32,
    )
    # Draw glowing green lamp slightly shifted upward (v ~ 2.75) with bright white-green halo reaching into yellow slot!
    # In BGR: vivid green halo (50, 235, 60) + bright near-white specular core (205, 255, 210)
    cx = 307
    cy_green = int(round(100 + 2.75 * 14))  # 139
    cv2.circle(canvas, (cx, cy_green), 8, (45, 220, 55), -1, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy_green - 4), 5, (190, 255, 200), -1, cv2.LINE_AA)  # bright halo reaching yellow slot

    tl_obs = perc._detect_traffic_light(canvas, jittered_corners)
    assert tl_obs.anchor_detected is True
    assert tl_obs.raw_color == "green"
    assert tl_obs.lamp_scores["green"] > tl_obs.lamp_scores["yellow"] + 0.25


def test_commit_pass_requires_continuous_clear_of_front_obs_at_any_distance() -> None:
    """COMMIT_PASS never advances while front_obs is visible (even <0.14m) or on 1-frame flicker; requires clear follow-through."""
    from src.autonomy.gate_perception import GateObservation, GatePerceptionState

    ctrl = GateNavigationController(GateControllerConfig(wait_for_traffic_light=False, race_mode=False))
    mapper = GateArenaMapper(delay_steps=0)

    # Gate 1 very close (0.09m < 0.14m!) + Gate 2 already visible through Gate 1's opening
    obs_g1_very_close = GateObservation(
        gate_number=1, side="front", marker_ids=(0, 2),
        forward_m=0.09, right_m=0.0, distance_m=0.09, bearing_rad=0.0, rel_gate_yaw_rad=0.0,
        center_px=(320.0, 180.0), bbox_px=(140, 100, 500, 260), marker_corners_px=(), confidence=0.9,
    )
    obs_g2_ahead = GateObservation(
        gate_number=2, side="front", marker_ids=(5, 7),
        forward_m=0.75, right_m=0.05, distance_m=0.75, bearing_rad=0.06, rel_gate_yaw_rad=0.0,
        center_px=(330.0, 180.0), bbox_px=(290, 160, 370, 200), marker_corners_px=(), confidence=0.7,
    )

    # 1. Enter COMMIT_PASS and stay visible at 0.09m for 15 frames (0.60s > old 0.44s): MUST NOT advance!
    for i in range(15):
        ps = GatePerceptionState(
            is_valid=True, frame_id=i + 1, timestamp=0.04 * (i + 1),
            observations=(obs_g1_very_close, obs_g2_ahead), target_observation=obs_g1_very_close, motion_score=4.0,
        )
        dec = ctrl.compute(ps, mapper, 0.04)
        assert dec.mode == "COMMIT_PASS"
        assert dec.gates_passed == 0

    # 2. Single-frame flicker (Gate 1 drops for 1 frame while Gate 2 is visible) then Gate 1 returns:
    # MUST NOT trigger early_confirm on 1-frame drop, and clear timer must reset to 0!
    ps_flicker = GatePerceptionState(
        is_valid=True, frame_id=20, timestamp=0.80,
        observations=(obs_g2_ahead,), target_observation=None, motion_score=4.0,
    )
    dec_fl = ctrl.compute(ps_flicker, mapper, 0.04)
    assert dec_fl.mode == "COMMIT_PASS"
    assert dec_fl.gates_passed == 0

    ps_back = GatePerceptionState(
        is_valid=True, frame_id=21, timestamp=0.84,
        observations=(obs_g1_very_close, obs_g2_ahead), target_observation=obs_g1_very_close, motion_score=4.0,
    )
    dec_back = ctrl.compute(ps_back, mapper, 0.04)
    assert dec_back.gates_passed == 0
    assert ctrl._commit_clear_timer_s == 0.0

    # 3. Now Gate 1 genuinely exits FOV continuously (front_obs=None for >= 0.36s without Gate 2) -> confirms pass!
    passed = False
    for i in range(12):
        ps_clear = GatePerceptionState(
            is_valid=True, frame_id=30 + i, timestamp=0.90 + 0.04 * i,
            observations=(), target_observation=None, motion_score=4.0,
        )
        dec_cl = ctrl.compute(ps_clear, mapper, 0.04)
        if dec_cl.just_passed_gate == 1:
            passed = True
            assert i >= 8  # At least ~0.35s continuous clear time before advancing!
            break
    assert passed is True
    assert ctrl._gates_passed == 1
    assert ctrl._target_gate == 2


def test_aruco_hallucination_2d_3d_filters_and_mapper_candidate_confirmation(tmp_path: Path) -> None:
    """Round 3 Priority 1: reject degenerate slivers, floor-flat & floating markers, and single-frame hallucinations."""
    from src.autonomy.gate_perception import GateObservation, GatePerceptionState, _is_valid_gate_marker_quad

    # 1. 2D degenerate quad filter rejects slivers (3x23, 9x1.4, 2x11, 6x6) and accepts real square
    assert _is_valid_gate_marker_quad(np.array([[10, 10], [13, 10], [13, 33], [10, 33]], dtype=np.float32)) is False
    assert _is_valid_gate_marker_quad(np.array([[10, 10], [19, 10], [19, 11.4], [10, 11.4]], dtype=np.float32)) is False
    assert _is_valid_gate_marker_quad(np.array([[10, 10], [12, 10], [12, 21], [10, 21]], dtype=np.float32)) is False
    assert _is_valid_gate_marker_quad(np.array([[10, 10], [16, 10], [16, 16], [10, 16]], dtype=np.float32)) is False
    assert _is_valid_gate_marker_quad(np.array([[100, 100], [120, 100], [120, 120], [100, 120]], dtype=np.float32)) is True

    # 2. 3D filter rejects a marker projected at floating chair height (z = 0.45 m)
    perc = GatePerception()
    K, dist = perc.intrinsics.scaled_for(640, 360)
    placement = perc._marker_table[17]  # Gate 4 lintel
    s_half = 0.5 * placement.size_m
    obj_sq = np.array([[-s_half, s_half, 0], [s_half, s_half, 0], [s_half, -s_half, 0], [-s_half, -s_half, 0]], dtype=np.float64)
    # Floating high above camera: yc = -0.42 m (z_est ≈ 0.45 m > 0.22 m!)
    rvec_up = np.array([[math.pi], [0.0], [0.0]], dtype=np.float64)
    tvec_high = np.array([[0.0], [-0.42], [0.70]], dtype=np.float64)
    img_high, _ = cv2.projectPoints(obj_sq, rvec_up, tvec_high, K, dist)
    assert perc._solve_single_marker_upright(placement, img_high.reshape(4, 2), K, dist) is None

    # 3. Mapper candidate confirmation: 1..3 single-marker sightings must NOT appear in map/CSV; 4th promotes!
    mapper = GateArenaMapper(delay_steps=0, single_marker_confirm_obs=4, single_marker_confirm_window_s=1.5)
    obs_single = GateObservation(
        gate_number=4, side="front", marker_ids=(17,),
        forward_m=0.80, right_m=0.10, distance_m=0.81, bearing_rad=0.12, rel_gate_yaw_rad=0.0,
        center_px=(340.0, 180.0), bbox_px=(325, 165, 355, 195), marker_corners_px=(), confidence=0.45,
    )
    for idx in range(3):
        mapper.update(GatePerceptionState(is_valid=True, frame_id=idx + 1, timestamp=0.1 * (idx + 1), observations=(obs_single,), motion_score=4.0))
        assert mapper.get_gate(4) is None
    # 4th consistent sighting within 1.5s promotes Gate 4
    mapper.update(GatePerceptionState(is_valid=True, frame_id=4, timestamp=0.4, observations=(obs_single,), motion_score=4.0))
    assert mapper.get_gate(4) is not None

    # Multi-marker gate promotes immediately on frame 1!
    obs_multi = GateObservation(
        gate_number=2, side="front", marker_ids=(5, 7),
        forward_m=0.50, right_m=0.0, distance_m=0.50, bearing_rad=0.0, rel_gate_yaw_rad=0.0,
        center_px=(320.0, 180.0), bbox_px=(260, 150, 380, 210), marker_corners_px=(), confidence=0.85,
    )
    mapper.update(GatePerceptionState(is_valid=True, frame_id=5, timestamp=0.5, observations=(obs_multi,), motion_score=4.0))
    assert mapper.get_gate(2) is not None


def test_steering_authority_forward_feasibility_and_strict_commit_entry() -> None:
    """Round 3 Priority 2: crisp steering authority, Stage A slow-sharp vs Stage B reverse, and strict COMMIT_PASS entry."""
    from src.autonomy.gate_perception import GateObservation, GatePerceptionState

    ctrl = GateNavigationController(GateControllerConfig(wait_for_traffic_light=False, delay_compensation_s=0.0))
    mapper = GateArenaMapper(delay_steps=0)

    # 1. Straight ahead stays dead-center (50.0); 20 deg error at 50cm commands firm smooth steering (~63-85%, no blur whip!)
    w0, _ = ctrl._compute_forward_steering(0.50, 0.0, smooth=False)
    assert w0 == pytest.approx(50.0)
    w20, _ = ctrl._compute_forward_steering(0.50 * math.cos(math.radians(20.0)), 0.50 * math.sin(math.radians(20.0)), smooth=False)
    assert 63.0 <= w20 <= 85.0

    # 2. Stage A (borderline at 0.35m, lat=0.07m) -> slow_sharp forward, NO reverse
    obs_borderline = GateObservation(
        gate_number=1, side="front", marker_ids=(0, 2),
        forward_m=0.35, right_m=0.07, distance_m=math.hypot(0.35, 0.07),
        bearing_rad=math.atan2(0.07, 0.35), rel_gate_yaw_rad=0.0,
        center_px=(370.0, 180.0), bbox_px=(310, 150, 430, 210), marker_corners_px=(), confidence=0.85,
    )
    assert ctrl._assess_forward_arc_feasibility(obs_borderline) == "slow_sharp"
    dec_a = ctrl.compute(
        GatePerceptionState(is_valid=True, frame_id=1, timestamp=0.04, observations=(obs_borderline,), target_observation=obs_borderline, motion_score=4.0),
        mapper, 0.04,
    )
    assert dec_a.mode == "APPROACH_GATE"
    assert dec_a.command.speed <= ctrl.config.align_speed_pct * 0.80
    assert dec_a.command.wheel > 66.0

    # 2b. Formerly premature reverse (fwd=0.19m, lat=0.09m) is now makeable with R_min=16cm -> slow_sharp full-lock!
    obs_tight_makeable = GateObservation(
        gate_number=1, side="front", marker_ids=(0, 2),
        forward_m=0.19, right_m=0.09, distance_m=math.hypot(0.19, 0.09),
        bearing_rad=math.atan2(0.09, 0.19), rel_gate_yaw_rad=0.0,
        center_px=(420.0, 180.0), bbox_px=(360, 140, 480, 220), marker_corners_px=(), confidence=0.85,
    )
    assert ctrl._assess_forward_arc_feasibility(obs_tight_makeable) == "slow_sharp"
    dec_tight = ctrl.compute(
        GatePerceptionState(is_valid=True, frame_id=2, timestamp=0.08, observations=(obs_tight_makeable,), target_observation=obs_tight_makeable, motion_score=4.0),
        mapper, 0.04,
    )
    assert dec_tight.mode == "APPROACH_GATE"
    assert dec_tight.command.wheel > 90.0  # Full-lock steering authority instead of giving up!
    assert dec_tight.command.speed <= ctrl.config.align_speed_pct * 0.70

    # 3. Stage B (truly unmakeable close miss for R_min=16cm: fwd=0.14m, lat=0.125m) -> last-resort SEARCH_REVERSE
    obs_unmakeable = GateObservation(
        gate_number=1, side="front", marker_ids=(0, 2),
        forward_m=0.14, right_m=0.125, distance_m=math.hypot(0.14, 0.125),
        bearing_rad=math.atan2(0.125, 0.14), rel_gate_yaw_rad=0.0,
        center_px=(460.0, 180.0), bbox_px=(400, 140, 520, 220), marker_corners_px=(), confidence=0.85,
    )
    assert ctrl._assess_forward_arc_feasibility(obs_unmakeable) == "unmakeable"
    dec_b = ctrl.compute(
        GatePerceptionState(is_valid=True, frame_id=3, timestamp=0.12, observations=(obs_unmakeable,), target_observation=obs_unmakeable, motion_score=4.0),
        mapper, 0.04,
    )
    # Brief full-lock attempt on first frame or immediate reverse if critically pinched (fwd < 0.13 or bearing > 48 deg);
    # after unmakeable_confirm_s (~0.16s) it MUST enter SEARCH_REVERSE before hitting the pillar!
    for k in range(5):
        if dec_b.mode == "SEARCH_REVERSE":
            break
        dec_b = ctrl.compute(
            GatePerceptionState(is_valid=True, frame_id=4 + k, timestamp=0.16 + 0.04 * k, observations=(obs_unmakeable,), target_observation=obs_unmakeable, motion_score=4.0),
            mapper, 0.04,
        )
    assert dec_b.mode == "SEARCH_REVERSE"
    assert dec_b.command.speed < 0.0

    # 3b. Smart COMMIT_PASS early turn-in & sharp-turn slowdown when Gate 2 is sharp left (-40 deg)
    ctrl_turn = GateNavigationController(GateControllerConfig(wait_for_traffic_light=False, delay_compensation_s=0.0))
    obs_g1_entry = GateObservation(
        gate_number=1, side="front", marker_ids=(0, 2),
        forward_m=0.18, right_m=0.0, distance_m=0.18, bearing_rad=0.0, rel_gate_yaw_rad=0.0,
        center_px=(320.0, 180.0), bbox_px=(200, 120, 440, 240), marker_corners_px=(), confidence=0.9,
    )
    obs_g2_sharp_left = GateObservation(
        gate_number=2, side="front", marker_ids=(5, 7),
        forward_m=0.45, right_m=-0.38, distance_m=math.hypot(0.45, 0.38),
        bearing_rad=math.atan2(-0.38, 0.45), rel_gate_yaw_rad=math.radians(-45.0),
        center_px=(140.0, 180.0), bbox_px=(90, 150, 190, 210), marker_corners_px=(), confidence=0.8,
    )
    dec_ent = ctrl_turn.compute(
        GatePerceptionState(is_valid=True, frame_id=1, timestamp=0.04, observations=(obs_g1_entry, obs_g2_sharp_left), target_observation=obs_g1_entry, motion_score=4.0),
        mapper, 0.04,
    )
    assert dec_ent.mode == "COMMIT_PASS"
    assert dec_ent.command.speed < ctrl_turn.config.commit_speed_pct - 10.0  # Proactively slowed before sharp exit!
    # Once Gate 1 exits FOV for >= 0.14s, COMMIT_PASS pre-turns LEFT toward Gate 2 instead of driving straight!
    dec_preturn = None
    for k in range(4):
        dec_preturn = ctrl_turn.compute(
            GatePerceptionState(is_valid=True, frame_id=2 + k, timestamp=0.08 + 0.04 * k, observations=(obs_g2_sharp_left,), target_observation=None, motion_score=4.0),
            mapper, 0.04,
        )
    assert dec_preturn is not None
    assert dec_preturn.command.wheel < 38.0  # Already turning left toward Gate 2!

    # 4. Hardened COMMIT_PASS entry rejects oblique bearing (20 deg > 16 deg) even when lat <= 0.058m
    ctrl2 = GateNavigationController(GateControllerConfig(wait_for_traffic_light=False, delay_compensation_s=0.0))
    obs_oblique_close = GateObservation(
        gate_number=1, side="front", marker_ids=(0, 2),
        forward_m=0.15, right_m=0.055, distance_m=math.hypot(0.15, 0.055),
        bearing_rad=math.atan2(0.055, 0.15),  # 20.1 deg > 16 deg
        rel_gate_yaw_rad=0.0,
        center_px=(410.0, 180.0), bbox_px=(330, 140, 490, 220), marker_corners_px=(), confidence=0.85,
    )
    dec_ob = ctrl2.compute(
        GatePerceptionState(is_valid=True, frame_id=1, timestamp=0.04, observations=(obs_oblique_close,), target_observation=obs_oblique_close, motion_score=4.0),
        mapper, 0.04,
    )
    assert dec_ob.mode != "COMMIT_PASS"


def test_slam_covisibility_anchoring_real_odometry_deadband_and_stall_pause() -> None:
    """Round 3 Priority 3: co-visibility G1->G2 defeats odometry drift, real deadband reduces yaw inflation, stall pauses odom."""
    from src.autonomy.gate_mapper import MappedGate
    from src.autonomy.gate_perception import GateObservation, GatePerceptionState

    # 1. Real-car odometry deadband reduces small-angle (wheel=57%) yaw inflation drastically vs linear sim
    m_sim = GateArenaMapper(delay_steps=0)
    m_real = GateArenaMapper(delay_steps=0, odom_steer_deadband=0.08, odom_steer_expo=1.45, odom_yaw_scale=0.65)
    for _ in range(25):
        m_sim.predict_odometry(ControlCommand(wheel=57.0, speed=50.0), 0.04)
        m_real.predict_odometry(ControlCommand(wheel=57.0, speed=50.0), 0.04)
    assert abs(m_real.car_heading) < abs(m_sim.car_heading) * 0.25

    # 2. Stall pause: motion_score < 0.55 stops odometry from marching forward while scraping a cup
    x_before = m_real.car_x
    m_real.update(GatePerceptionState(is_valid=True, frame_id=1, timestamp=1.0, observations=(), motion_score=0.2))
    for _ in range(20):
        m_real.predict_odometry(ControlCommand(wheel=50.0, speed=60.0), 0.04)
    assert abs(m_real.car_x - x_before) < 1e-6

    # 3. Co-visibility G1 -> G2 anchoring eliminates accumulated odometry drift!
    m_cov = GateArenaMapper(delay_steps=0)
    # G1 is firmly anchored at true world (0.40, 0.00, yaw=0.0)
    m_cov._gates[1] = MappedGate(1, 0.0, 0.2, 0.40, 0.00, 0.0, observations=5, weight_sum=20.0, trusted_anchor_obs=3, min_obs_dist_m=0.40)
    # Inject odometry drift: true car is at (0.0, 0.0, h=0.0), but odometry drifted to (0.14, -0.09, h=+0.22 rad)
    m_cov.car_x, m_cov.car_y, m_cov.car_heading = 0.14, -0.09, 0.22
    # In this frame, car sees BOTH G1 (at fwd=0.40, right=0.0) AND G2 (at fwd=0.90, right=0.20, yaw=0.1)
    obs_g1 = GateObservation(1, "front", (0, 2), 0.40, 0.00, 0.40, 0.0, 0.0, (320.0, 180.0), (260, 150, 380, 210), (), 0.9)
    obs_g2 = GateObservation(2, "front", (5, 7), 0.90, 0.20, math.hypot(0.90, 0.20), math.atan2(0.20, 0.90), 0.10, (360.0, 180.0), (320, 160, 400, 200), (), 0.75)
    m_cov.update(GatePerceptionState(is_valid=True, frame_id=10, timestamp=1.0, observations=(obs_g1, obs_g2), motion_score=4.0))
    g2 = m_cov.get_gate(2)
    assert g2 is not None
    # True G2 world pose is (0.90, 0.20, yaw=0.10) — co-visibility places it within ~1 cm despite 17 cm odometry drift!
    assert math.hypot(g2.x_m - 0.90, g2.y_m - 0.20) < 0.02
    assert abs(g2.yaw_rad - 0.10) < 0.02

    # 4. Distant gate (0.80m) WITHOUT co-visibility must NOT lock as trusted_anchor_obs >= 1
    m_far = GateArenaMapper(delay_steps=0)
    obs_far = GateObservation(3, "front", (10, 12), 0.80, 0.0, 0.80, 0.0, 0.0, (320.0, 180.0), (280, 160, 360, 200), (), 0.7)
    m_far.update(GatePerceptionState(is_valid=True, frame_id=1, timestamp=0.1, observations=(obs_far,), motion_score=4.0))
    g3 = m_far.get_gate(3)
    assert g3 is not None
    assert g3.trusted_anchor_obs == 0

    # 5. Live-bearing grace period runs BEFORE stale drifted map on 1-frame blur drop (205121 f=17->f=18 regression!)
    ctrl_grace = GateNavigationController(GateControllerConfig(wait_for_traffic_light=False, delay_compensation_s=0.0))
    m_drift = GateArenaMapper(delay_steps=0)
    m_drift._gates[1] = MappedGate(1, 0.0, 0.1, 0.58, 0.18, 0.0, observations=5, weight_sum=20.0, trusted_anchor_obs=3, min_obs_dist_m=0.55)
    m_drift.car_x, m_drift.car_y, m_drift.car_heading = 0.0, 0.0, 0.0  # Map thinks G1 is +17 deg RIGHT!
    obs_straight = GateObservation(1, "front", (2,), 0.52, 0.02, 0.52, math.atan2(0.02, 0.52), 0.0, (325.0, 180.0), (300, 160, 350, 200), (), 0.5)
    ctrl_grace.compute(GatePerceptionState(is_valid=True, frame_id=1, timestamp=0.04, observations=(obs_straight,), target_observation=obs_straight, motion_score=4.0), m_drift, 0.04)
    # 1-frame blur drop: MUST stay near straight (~50-56%), NOT jump to 75-85% RIGHT from drifted map!
    dec_drop = ctrl_grace.compute(GatePerceptionState(is_valid=True, frame_id=2, timestamp=0.08, observations=(), target_observation=None, motion_score=8.0), m_drift, 0.04)
    assert dec_drop.using_map_guidance is False
    assert 45.0 <= dec_drop.command.wheel <= 58.0

    # 6. SEARCH_REVERSE updates _search_dir from live camera when gate is visible at steep angle (-51 deg LEFT)
    ctrl_rev = GateNavigationController(GateControllerConfig(wait_for_traffic_light=False, delay_compensation_s=0.0))
    ctrl_rev._mode = "SEARCH_REVERSE"
    ctrl_rev._search_dir = 1  # Stale map direction pointing RIGHT
    obs_steep_left = GateObservation(1, "front", (0,), 0.18, -0.22, 0.28, math.radians(-51.0), 0.0, (120.0, 180.0), (90, 150, 150, 210), (), 0.5)
    dec_sr = ctrl_rev.compute(GatePerceptionState(is_valid=True, frame_id=3, timestamp=0.12, observations=(obs_steep_left,), target_observation=obs_steep_left, motion_score=4.0), m_drift, 0.04)
    assert dec_sr.mode == "SEARCH_REVERSE"
    assert dec_sr.command.wheel > 90.0  # wheel=96 in reverse swings nose LEFT toward the gate!


def test_slam_preserves_full_360_turn_and_anti_vertigo_search_stays_in_arena() -> None:
    """Verify SLAM never erases active turns or teleports passed gates, and SEARCH_REVERSE pivots in-place without vertigo."""
    from src.autonomy.gate_mapper import MappedGate
    from src.autonomy.gate_perception import GateObservation, GatePerceptionState
    from src.simulator.physics import CarPhysics, CarPhysicsConfig

    # 1. Passed gate must NOT teleport 2m away when revisited with drifted odometry (010031 G1 regression!)
    mapper = GateArenaMapper(delay_steps=0)
    mapper._gates[1] = MappedGate(
        1, 0.0, 5.0, 0.50, 0.10, 0.0, observations=40, weight_sum=1.5, passed_time=7.5, trusted_anchor_obs=0, min_obs_dist_m=0.18
    )
    mapper.car_x, mapper.car_y, mapper.car_heading = -1.20, 1.80, -2.6
    late_obs = GateObservation(1, "front", (0,), 0.85, 0.05, 0.85, 0.06, 0.0, (330.0, 180.0), (300, 160, 360, 200), (), 0.45)
    mapper.update(GatePerceptionState(is_valid=True, frame_id=100, timestamp=22.0, observations=(late_obs,), motion_score=4.0))
    g1 = mapper.get_gate(1)
    assert g1 is not None
    assert math.hypot(g1.x_m - 0.50, g1.y_m - 0.10) < 0.01

    # 2. Active right turn toward an unpassed gate must NOT have heading erased by oblique biased PnP yaw!
    mapper2 = GateArenaMapper(delay_steps=0)
    mapper2._gates[5] = MappedGate(
        5, 0.0, 1.0, 0.50, 0.30, math.radians(15.0), observations=10, weight_sum=20.0, trusted_anchor_obs=8, min_obs_dist_m=0.40
    )
    mapper2.car_x, mapper2.car_y, mapper2.car_heading = 0.20, 0.10, math.radians(30.0)
    mapper2._steer_rad = math.radians(15.0)  # Actively turning right
    biased_obs = GateObservation(5, "front", (20, 22), 0.38, 0.05, 0.38, math.radians(7.0), math.radians(0.0), (330.0, 180.0), (280, 150, 380, 210), (), 0.85)
    mapper2.update(GatePerceptionState(is_valid=True, frame_id=20, timestamp=2.0, observations=(biased_obs,), motion_score=4.0))
    assert math.degrees(mapper2.car_heading) == pytest.approx(30.0, abs=0.5)

    # 3. Anti-vertigo SEARCH_REVERSE: stale 2-frame map point must NOT cause endless blind forward/reverse ping-pong,
    #    and 3-point pivot sweep must stay inside a tight radius while sweeping > 200 deg (no arena exit!).
    phys = CarPhysics(CarPhysicsConfig(command_latency_steps=0))
    phys.reset(0.5, 0.5, 0.0)
    m_search = GateArenaMapper(physics_config=phys.config, delay_steps=0)
    m_search.car_x, m_search.car_y, m_search.car_heading = 0.5, 0.5, 0.0
    # Stale 2-obs unanchored Gate 3 ahead in map (like 005928!)
    m_search._gates[3] = MappedGate(3, 5.7, 5.8, 1.0, 0.9, 1.2, observations=2, weight_sum=0.5, trusted_anchor_obs=0, min_obs_dist_m=0.80)
    ctrl = GateNavigationController(GateControllerConfig(wait_for_traffic_light=False, delay_compensation_s=0.0), physics_config=phys.config)
    ctrl._target_gate = 3
    ctrl._gates_passed = 2

    max_drift_m = 0.0
    cum_abs_yaw = 0.0
    prev_h = phys.state.heading
    blind_approach_frames = 0
    for i in range(180):  # 7.2 seconds with no target gate visible
        snap = m_search.snapshot()
        ps = GatePerceptionState(is_valid=True, frame_id=i + 1, timestamp=0.04 * (i + 1), observations=(), target_observation=None, motion_score=5.0)
        dec = ctrl.compute(ps, m_search, 0.04)
        if dec.mode == "APPROACH_GATE" and dec.using_map_guidance:
            blind_approach_frames += 1
        st = phys.step(dec.command, 0.04)
        m_search.car_x, m_search.car_y, m_search.car_heading = st.x, st.y, st.heading
        max_drift_m = max(max_drift_m, math.hypot(st.x - 0.5, st.y - 0.5))
        cum_abs_yaw += abs(wrap_angle(st.heading - prev_h))
        prev_h = st.heading

    # Stale 2-obs gate must NEVER trigger blind forward map chasing!
    assert blind_approach_frames == 0
    # Car must pivot in-place (stay within 0.45 m of start instead of backing 1.5 m out of the arena!)
    assert max_drift_m < 0.45
    # Continuous one-direction 3-point sweep must rotate > 200 deg to actually scan behind itself!
    assert math.degrees(cum_abs_yaw) > 200.0


def test_tight_curve_close_exit_pass_and_next_gate_recovery() -> None:
    """Tight full-lock corner passes confirm via widened Check (A) or Gate k+1 recovery without falsely skipping unapproached gates."""
    from src.autonomy.gate_perception import GateObservation, GatePerceptionState

    mapper = GateArenaMapper(delay_steps=0)

    # 1. Exact reproduction of 135732 Gate 9 tight full-lock curve pass: fwd=0.16m, right=-0.089m, bear=-28.5 deg,
    #    followed by Gate 9 leaving FOV while Gate 10 appears ahead -> must enter COMMIT_PASS via Check (A) & confirm pass!
    ctrl1 = GateNavigationController(GateControllerConfig(wait_for_traffic_light=False, delay_compensation_s=0.0))
    ctrl1._target_gate = 9
    ctrl1._gates_passed = 8
    obs_g9_tight = GateObservation(
        gate_number=9, side="front", marker_ids=(40, 42),
        forward_m=0.16, right_m=-0.089, distance_m=math.hypot(0.16, 0.089),
        bearing_rad=math.atan2(-0.089, 0.16), rel_gate_yaw_rad=math.radians(-20.0),
        center_px=(180.0, 180.0), bbox_px=(120, 130, 240, 230), marker_corners_px=(), confidence=0.85,
    )
    obs_g10_next = GateObservation(
        gate_number=10, side="front", marker_ids=(45, 47),
        forward_m=0.52, right_m=-0.06, distance_m=math.hypot(0.52, 0.06),
        bearing_rad=math.atan2(-0.06, 0.52), rel_gate_yaw_rad=0.0,
        center_px=(290.0, 180.0), bbox_px=(240, 150, 340, 210), marker_corners_px=(), confidence=0.85,
    )
    dec_app = ctrl1.compute(
        GatePerceptionState(is_valid=True, frame_id=1, timestamp=0.04, observations=(obs_g9_tight,), target_observation=obs_g9_tight, motion_score=4.0),
        mapper, 0.04,
    )
    assert dec_app.mode == "APPROACH_GATE"
    assert dec_app.command.speed > 0.0

    # Gate 9 leaves FOV on next frame -> Check (A) enters COMMIT_PASS (instead of missing pass & spinning!)
    dec_exit = ctrl1.compute(
        GatePerceptionState(is_valid=True, frame_id=2, timestamp=0.08, observations=(obs_g10_next,), target_observation=None, motion_score=4.0),
        mapper, 0.04,
    )
    assert dec_exit.mode == "COMMIT_PASS"
    passed_g9 = False
    for k in range(10):
        dec_c = ctrl1.compute(
            GatePerceptionState(is_valid=True, frame_id=3 + k, timestamp=0.12 + 0.04 * k, observations=(obs_g10_next,), target_observation=None, motion_score=4.0),
            mapper, 0.04,
        )
        if dec_c.just_passed_gate == 9:
            passed_g9 = True
            break
    assert passed_g9 is True
    assert ctrl1._target_gate == 10

    # 2. Next-Gate Pass Recovery fallback: even if Gate 3 exited at extreme lateral offset (lat=-0.105m > Check A),
    #    driving close (0.24m) and then seeing Gate 4 front closely (<0.90m) for 3 consecutive frames confirms Gate 3!
    ctrl2 = GateNavigationController(GateControllerConfig(wait_for_traffic_light=False, delay_compensation_s=0.0))
    ctrl2._target_gate = 3
    ctrl2._gates_passed = 2
    obs_g3_edge = GateObservation(
        gate_number=3, side="front", marker_ids=(10, 12),
        forward_m=0.22, right_m=-0.105, distance_m=math.hypot(0.22, 0.105),
        bearing_rad=math.atan2(-0.105, 0.22), rel_gate_yaw_rad=0.0,
        center_px=(170.0, 180.0), bbox_px=(110, 130, 230, 230), marker_corners_px=(), confidence=0.80,
    )
    obs_g4_close = GateObservation(
        gate_number=4, side="front", marker_ids=(15, 17),
        forward_m=0.50, right_m=0.02, distance_m=0.50,
        bearing_rad=0.04, rel_gate_yaw_rad=0.0,
        center_px=(325.0, 180.0), bbox_px=(270, 150, 380, 210), marker_corners_px=(), confidence=0.85,
    )
    ctrl2.compute(
        GatePerceptionState(is_valid=True, frame_id=1, timestamp=0.04, observations=(obs_g3_edge,), target_observation=obs_g3_edge, motion_score=4.0),
        mapper, 0.04,
    )
    passed_g3 = False
    for k in range(4):
        dec_r = ctrl2.compute(
            GatePerceptionState(is_valid=True, frame_id=2 + k, timestamp=0.08 + 0.04 * k, observations=(obs_g4_close,), target_observation=None, motion_score=4.0),
            mapper, 0.04,
        )
        if dec_r.just_passed_gate == 3:
            passed_g3 = True
            assert k == 2  # Confirmed on 3rd consecutive frame seeing Gate 4!
            break
    assert passed_g3 is True
    assert ctrl2._target_gate == 4

    # 3. Anti-skip guard (140629 Gate 5 scenario): if Gate 5 was only seen far away (0.60m > 0.28m),
    #    seeing Gate 6 closely while searching MUST NOT falsely mark Gate 5 as passed!
    ctrl3 = GateNavigationController(GateControllerConfig(wait_for_traffic_light=False, delay_compensation_s=0.0))
    ctrl3._target_gate = 5
    ctrl3._gates_passed = 4
    obs_g5_far = GateObservation(
        gate_number=5, side="front", marker_ids=(20, 22),
        forward_m=0.60, right_m=-0.12, distance_m=math.hypot(0.60, 0.12),
        bearing_rad=math.atan2(-0.12, 0.60), rel_gate_yaw_rad=0.0,
        center_px=(260.0, 180.0), bbox_px=(220, 155, 300, 205), marker_corners_px=(), confidence=0.80,
    )
    obs_g6_close = GateObservation(
        gate_number=6, side="front", marker_ids=(25, 27),
        forward_m=0.72, right_m=0.0, distance_m=0.72,
        bearing_rad=0.0, rel_gate_yaw_rad=0.0,
        center_px=(320.0, 180.0), bbox_px=(280, 160, 360, 200), marker_corners_px=(), confidence=0.80,
    )
    ctrl3.compute(
        GatePerceptionState(is_valid=True, frame_id=1, timestamp=0.04, observations=(obs_g5_far,), target_observation=obs_g5_far, motion_score=4.0),
        mapper, 0.04,
    )
    for k in range(6):
        dec_no_skip = ctrl3.compute(
            GatePerceptionState(is_valid=True, frame_id=2 + k, timestamp=0.08 + 0.04 * k, observations=(obs_g6_close,), target_observation=None, motion_score=4.0),
            mapper, 0.04,
        )
        assert dec_no_skip.just_passed_gate is None
        assert ctrl3._target_gate == 5





