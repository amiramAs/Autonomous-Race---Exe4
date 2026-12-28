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
