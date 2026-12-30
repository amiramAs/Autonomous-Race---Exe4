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
    # Background gates should also be detected for live 2D mapping!
    assert len(st_f.observations) >= 2

    # 2. Rear view (~0.40 m behind Gate 1 looking back)
    g1 = sim.layout.gate_by_number(1)
    fx, fy = g1.forward_xy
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


