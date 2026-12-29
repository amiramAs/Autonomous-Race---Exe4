"""Closed-loop multi-seed benchmark & SLAM accuracy verifier for Phase 2 Gate Racing (M9.6).

Usage:
    py -m src.autonomy.gate_benchmark --seeds 42 7 99 --realism realistic --difficulty standard
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass

from src.autonomy.gate_controller import GateControllerConfig, GateNavigationController
from src.autonomy.gate_mapper import GateArenaMapper
from src.autonomy.gate_perception import GatePerception
from src.simulator.gate_arena import (
    SUPPORTED_DIFFICULTIES,
    SUPPORTED_FLOOR_THEMES,
    SUPPORTED_REALISM_PROFILES,
    ArenaFloorTheme,
    GateLayoutDifficulty,
    RealismProfile,
    TrafficLightMode,
)
from src.simulator.gate_env import GateArenaSimulator
from src.simulator.track import wrap_angle


@dataclass(frozen=True)
class GateBenchmarkResult:
    seed: int
    difficulty: GateLayoutDifficulty
    realism: RealismProfile
    gates_passed_gt: int
    gates_total: int
    race_finished: bool
    elapsed_time_s: float
    false_start: bool
    gate_collision_count: int
    gates_mapped_count: int
    mean_map_pos_error_m: float | None
    reverse_frames: int
    total_frames: int


def compute_map_position_error_vs_gt(
    sim: GateArenaSimulator,
    mapper: GateArenaMapper,
) -> tuple[int, float | None]:
    """Compare mapped gate (x, y) coordinates in start-relative frame against simulator Ground Truth."""
    sx, sy, sh = sim.layout.start_pose
    c, s = math.cos(-sh), math.sin(-sh)

    errors: list[float] = []
    for mapped in mapper.mapped_gates_sorted():
        gt_gate = sim.layout.gate_by_number(mapped.gate_id)
        dx = gt_gate.x - sx
        dy = gt_gate.y - sy
        # Transform GT gate into ego-start frame (start_pose = (0,0,0))
        gt_rel_x = dx * c - dy * s
        gt_rel_y = dx * s + dy * c
        errors.append(math.hypot(mapped.x_m - gt_rel_x, mapped.y_m - gt_rel_y))

    if not errors:
        return 0, None
    return len(errors), sum(errors) / float(len(errors))


def run_gate_benchmark_episode(
    *,
    seed: int = 42,
    difficulty: GateLayoutDifficulty = "standard",
    floor_theme: ArenaFloorTheme = "lab_tiles",
    realism_profile: RealismProfile = "realistic",
    traffic_light_mode: TrafficLightMode = "auto",
    max_duration_s: float = 90.0,
    controller_config: GateControllerConfig | None = None,
) -> tuple[GateBenchmarkResult, GateArenaMapper]:
    """Run one complete autonomous Phase 2 gate-racing episode and report GT + SLAM metrics."""
    sim = GateArenaSimulator(
        seed=seed,
        difficulty=difficulty,
        floor_theme=floor_theme,
        realism_profile=realism_profile,
        traffic_light_mode=traffic_light_mode,
    )
    perception = GatePerception(sim.spec)
    mapper = GateArenaMapper(
        physics_config=sim.physics.config,
        delay_steps=sim.physics.config.command_latency_steps,
    )
    cfg = controller_config or GateControllerConfig(
        gate_count=sim.spec.gate_count,
        wait_for_traffic_light=(traffic_light_mode != "green"),
        delay_compensation_s=sim.physics.config.command_latency_steps * sim.dt,
    )
    controller = GateNavigationController(cfg, physics_config=sim.physics.config)

    max_steps = int(round(max_duration_s * sim.fps))
    reverse_frames = 0
    total_frames = 0

    with sim:
        gt = sim.get_ground_truth()
        for _ in range(max_steps):
            frame = sim.read()
            assert frame is not None
            total_frames += 1

            p_state = perception.process(frame, target_gate=controller._target_gate, detect_rival=cfg.race_mode)
            mapper.update(p_state)
            decision = controller.compute(p_state, mapper, sim.dt)
            cmd = decision.command
            if cmd.speed < -0.5:
                reverse_frames += 1

            controller.notify_executed_command(cmd, sim.dt)
            mapper.predict_odometry(cmd, sim.dt)
            sim.send(cmd)
            gt = sim.get_ground_truth()

            if gt.race_finished or decision.mode == "FINISH":
                break

    mapped_cnt, mean_err = compute_map_position_error_vs_gt(sim, mapper)
    result = GateBenchmarkResult(
        seed=seed,
        difficulty=difficulty,
        realism=realism_profile,
        gates_passed_gt=gt.gates_passed,
        gates_total=sim.spec.gate_count,
        race_finished=gt.race_finished,
        elapsed_time_s=round(gt.elapsed_time, 2),
        false_start=gt.false_start,
        gate_collision_count=gt.gate_collision_count,
        gates_mapped_count=mapped_cnt,
        mean_map_pos_error_m=None if mean_err is None else round(mean_err, 4),
        reverse_frames=reverse_frames,
        total_frames=total_frames,
    )
    return result, mapper


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Phase 2 autonomous 10-gate racing & 2D SLAM.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 99], help="Arena layout seeds.")
    parser.add_argument("--difficulty", choices=SUPPORTED_DIFFICULTIES, default="standard")
    parser.add_argument("--floor", choices=SUPPORTED_FLOOR_THEMES, default="lab_tiles")
    parser.add_argument("--realism", choices=SUPPORTED_REALISM_PROFILES, default="realistic")
    parser.add_argument("--duration", type=float, default=90.0, help="Max episode duration in seconds.")
    args = parser.parse_args()

    print(f"Gate Benchmark | diff={args.difficulty} | floor={args.floor} | realism={args.realism}")
    for seed in args.seeds:
        res, _ = run_gate_benchmark_episode(
            seed=seed,
            difficulty=args.difficulty,
            floor_theme=args.floor,
            realism_profile=args.realism,
            max_duration_s=args.duration,
        )
        err_txt = f"{res.mean_map_pos_error_m*100:.1f} cm" if res.mean_map_pos_error_m is not None else "n/a"
        print(
            f"  seed={res.seed:4d} | passed={res.gates_passed_gt:2d}/{res.gates_total} "
            f"| finish={str(res.race_finished):5s} | time={res.elapsed_time_s:5.1f}s "
            f"| false_start={str(res.false_start):5s} | hits={res.gate_collision_count:2d} "
            f"| mapped={res.gates_mapped_count:2d} (err={err_txt}) | rev_frames={res.reverse_frames}/{res.total_frames}"
        )


if __name__ == "__main__":
    main()
