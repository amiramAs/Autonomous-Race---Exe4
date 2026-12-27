"""Automated controller parameter optimizer on the reality-calibrated FPV simulator (M4.4).

Searches PurePursuitConfig parameters under calibrated RC car dynamics (from CarPhysicsConfig:
wheelbase=0.04m, max_steer=21.5deg, max_speed=0.85m/s, 6-frame/0.24s RTSP latency) to maximize
laps/minute while minimizing off-track frames and steering oscillation.

Usage:
    py -m src.autonomy.optimize --trials 24 --output configs/controller.yaml
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from src.autonomy.control import (
    DEFAULT_CONTROLLER_CONFIG_PATH,
    PurePursuitConfig,
    PurePursuitController,
    save_controller_config,
)
from src.autonomy.perception import ContrastLanePerception
from src.core.models import ControlCommand
from src.simulator import CarPhysicsConfig, FpvSimulator, NoiseConfig, TrackTheme


@dataclass(frozen=True)
class CandidateScore:
    """Evaluation summary for one PurePursuitConfig candidate across validation scenarios."""

    config: PurePursuitConfig
    objective: float
    total_off_track: int
    avg_speed_mps: float
    mean_abs_lat: float
    mean_wheel_jerk: float
    total_laps: int


def evaluate_candidate(
    config: PurePursuitConfig,
    scenarios: list[tuple[Path, TrackTheme]],
    *,
    duration_s: float = 28.0,
    fps: float = 25.0,
    physics_config: CarPhysicsConfig | None = None,
    noise_config: NoiseConfig | None = None,
) -> CandidateScore:
    """Evaluate one PurePursuitConfig across multiple simulator tracks/themes under real latency."""
    phys = physics_config or CarPhysicsConfig()
    noise = noise_config or NoiseConfig(motion_blur_scale=1.2)
    steps = int(round(duration_s * fps))

    total_off = 0
    total_laps = 0
    speeds: list[float] = []
    lats: list[float] = []
    jerks: list[float] = []

    for track_path, theme in scenarios:
        sim = FpvSimulator.from_track_file(
            track_path,
            theme=theme,
            fps=fps,
            physics_config=phys,
            noise_config=noise,
            seed=7,
        )
        perc = ContrastLanePerception()
        ctrl = PurePursuitController(config)
        prev_wheel = 50.0

        with sim:
            for _ in range(steps):
                frame = sim.read()
                assert frame is not None
                state = perc.process(frame)
                cmd = ctrl.compute(state, sim.dt)
                _, gt = sim.step(cmd)

                if gt.is_off_track:
                    total_off += 1
                speeds.append(gt.speed)
                lats.append(abs(gt.lateral_offset))
                jerks.append(abs(cmd.wheel - prev_wheel))
                prev_wheel = cmd.wheel
                # Early-exit clearly broken candidates that fly far off-track
                if abs(gt.lateral_offset) > 2.2:
                    total_off += (steps - len(lats))
                    break

            total_laps += sim.get_ground_truth().lap_count

    avg_speed = float(np.mean(speeds)) if speeds else 0.0
    mean_lat = float(np.mean(lats)) if lats else 2.0
    mean_jerk = float(np.mean(jerks)) if jerks else 50.0

    # Objective: maximize forward speed (laps/min) with heavy penalty on off-track, drift & chatter
    objective = (
        avg_speed * 10.0
        + total_laps * 1.5
        - total_off * 0.50
        - mean_lat * 3.5
        - (mean_jerk / 20.0) * 1.2
    )
    return CandidateScore(
        config=config,
        objective=objective,
        total_off_track=total_off,
        avg_speed_mps=avg_speed,
        mean_abs_lat=mean_lat,
        mean_wheel_jerk=mean_jerk,
        total_laps=total_laps,
    )


def optimize_controller(
    *,
    trials: int = 20,
    duration_s: float = 28.0,
    seed: int = 42,
    scenarios: list[tuple[Path, TrackTheme]] | None = None,
    physics_config: CarPhysicsConfig | None = None,
    save_path: str | Path | None = DEFAULT_CONTROLLER_CONFIG_PATH,
) -> CandidateScore:
    """Run randomized + local refinement search on the reality-calibrated simulator."""
    rng = np.random.default_rng(seed)
    eval_scenarios = scenarios or [
        (Path("configs/tracks/c_circuit.yaml"), "white_board"),
        (Path("configs/tracks/lab_c_sharp.yaml"), "pink_board"),
        (Path("configs/tracks/gp_serpentine.yaml"), "dark_mat"),
    ]
    phys = physics_config or CarPhysicsConfig()

    base = PurePursuitConfig(wheelbase_m=phys.wheelbase_m, max_steer_deg=phys.max_steer_deg)
    best = evaluate_candidate(base, eval_scenarios, duration_s=duration_s, physics_config=phys)
    print(
        f"[init] obj={best.objective:+.3f} off={best.total_off_track:3d} "
        f"v={best.avg_speed_mps:.3f}m/s lat={best.mean_abs_lat:.3f} jerk={best.mean_wheel_jerk:.2f}"
    )

    for t in range(1, trials + 1):
        # Mix global exploration (first 60%) and local refinement around best (last 40%)
        if t <= int(trials * 0.6):
            cand = replace(
                base,
                steering_gain=float(rng.uniform(0.75, 1.65)),
                steer_expo=float(rng.uniform(0.25, 0.75)),
                lookahead_lateral_scale_m=float(rng.uniform(0.20, 0.38)),
                lateral_centering_gain=float(rng.uniform(0.02, 0.12)),
                error_kd=0.0,
                steer_ema_alpha=float(rng.uniform(0.25, 0.55)),
                steer_rate_limit=float(rng.uniform(160.0, 320.0)),
                min_speed_pct=float(rng.uniform(35.0, 55.0)),
                max_speed_pct=float(rng.uniform(82.0, 96.0)),
                speed_curvature_gain=float(rng.uniform(1.6, 3.0)),
                speed_steer_gain=float(rng.uniform(1.4, 2.8)),
            )
        else:
            b = best.config
            cand = replace(
                b,
                steering_gain=float(np.clip(b.steering_gain * rng.uniform(0.85, 1.15), 0.60, 2.00)),
                steer_expo=float(np.clip(b.steer_expo + rng.uniform(-0.10, 0.10), 0.15, 0.85)),
                lookahead_lateral_scale_m=float(np.clip(b.lookahead_lateral_scale_m * rng.uniform(0.85, 1.15), 0.16, 0.48)),
                lateral_centering_gain=float(np.clip(b.lateral_centering_gain * rng.uniform(0.80, 1.20), 0.02, 0.18)),
                error_kd=0.0,
                steer_ema_alpha=float(np.clip(b.steer_ema_alpha + rng.uniform(-0.08, 0.08), 0.20, 0.65)),
                steer_rate_limit=float(np.clip(b.steer_rate_limit * rng.uniform(0.85, 1.15), 140.0, 380.0)),
                min_speed_pct=float(np.clip(b.min_speed_pct + rng.uniform(-6.0, 8.0), 40.0, 85.0)),
                max_speed_pct=float(np.clip(b.max_speed_pct + rng.uniform(-4.0, 4.0), 80.0, 100.0)),
                speed_curvature_gain=float(np.clip(b.speed_curvature_gain * rng.uniform(0.85, 1.15), 0.4, 3.0)),
                speed_steer_gain=float(np.clip(b.speed_steer_gain * rng.uniform(0.85, 1.15), 0.4, 2.8)),
            )

        score = evaluate_candidate(cand, eval_scenarios, duration_s=duration_s, physics_config=phys)
        tag = " *BEST*" if score.objective > best.objective else ""
        if score.objective > best.objective:
            best = score
        print(
            f"[{t:2d}/{trials}] obj={score.objective:+.3f} off={score.total_off_track:3d} "
            f"v={score.avg_speed_mps:.3f}m/s lat={score.mean_abs_lat:.3f} jerk={score.mean_wheel_jerk:.2f}{tag}"
        )

    if save_path is not None:
        save_controller_config(save_path, best.config)
        print(f"\nSaved optimized controller config to {save_path}")
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize Pure Pursuit controller on reality-calibrated simulator.")
    parser.add_argument("--trials", type=int, default=20, help="Number of optimization trials.")
    parser.add_argument("--duration", type=float, default=28.0, help="Seconds per scenario evaluation.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--output", default=str(DEFAULT_CONTROLLER_CONFIG_PATH), help="Output YAML path.")
    args = parser.parse_args()
    optimize_controller(trials=args.trials, duration_s=args.duration, seed=args.seed, save_path=args.output)


if __name__ == "__main__":
    main()
