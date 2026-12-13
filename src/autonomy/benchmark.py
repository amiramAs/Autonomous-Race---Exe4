"""Repeatable simulator and real-video benchmark suite for M3.4.

Usage:
    py -m src.autonomy.benchmark --duration 60
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.autonomy.control import PurePursuitConfig, PurePursuitController
from src.autonomy.perception import ContrastLanePerception, PerceptionConfig
from src.core.models import ControlCommand
from src.simulator import SUPPORTED_THEMES, FpvSimulator, NoiseConfig, TrackTheme
from src.telemetry import OverlayRenderer, PassiveRunner, RaceRecorder, VideoFileSource


@dataclass(frozen=True)
class SimBenchmarkResult:
    """Performance metrics from one closed-loop autonomous simulator race."""

    track_name: str
    theme: TrackTheme
    duration_s: float
    laps_completed: int
    laps_per_min: float
    off_track_frames: int
    total_frames: int
    rejected_frames: int
    mean_abs_lateral_offset: float
    avg_speed_mps: float
    avg_fps: float

    def format_row(self) -> str:
        return (
            f"{self.track_name:14s} | {self.theme:11s} | laps={self.laps_completed:2d} "
            f"({self.laps_per_min:4.2f}/min) | off_track={self.off_track_frames:3d}/{self.total_frames} | "
            f"lat={self.mean_abs_lateral_offset:.3f} | v={self.avg_speed_mps:.2f}m/s | {self.avg_fps:5.1f} FPS"
        )


def run_sim_benchmark(
    track_path: str | Path,
    theme: TrackTheme = "dark_mat",
    duration_s: float = 60.0,
    fps: float = 25.0,
    perception_config: PerceptionConfig | None = None,
    controller_config: PurePursuitConfig | None = None,
    noise_config: NoiseConfig | None = None,
    record_dir: str | Path | None = None,
) -> SimBenchmarkResult:
    """Run closed-loop autonomous driving in FpvSimulator and return benchmark metrics."""
    sim = FpvSimulator.from_track_file(track_path, theme=theme, fps=fps, noise_config=noise_config)
    perception = ContrastLanePerception(perception_config)
    controller = PurePursuitController(controller_config)
    overlay = OverlayRenderer()

    total_steps = int(round(duration_s * fps))
    off_track_frames = 0
    rejected_frames = 0
    lat_offsets: list[float] = []
    speeds_mps: list[float] = []

    recorder: RaceRecorder | None = None
    t0 = time.perf_counter()
    try:
        if record_dir is not None:
            recorder = RaceRecorder(record_dir, fps=fps)
            recorder.open()

        with sim:
            cmd = ControlCommand.stop()
            for _ in range(total_steps):
                frame = sim.read()
                assert frame is not None
                state = perception.process(frame)
                if not state.is_valid:
                    rejected_frames += 1
                cmd = controller.compute(state, sim.dt)
                _, gt = sim.step(cmd)

                if gt.is_off_track:
                    off_track_frames += 1
                lat_offsets.append(abs(gt.lateral_offset))
                speeds_mps.append(gt.speed)

                if recorder is not None:
                    ovl_img = overlay.render(
                        frame,
                        state,
                        cmd,
                        measured_fps=fps,
                        mode=f"SIM:{theme}",
                        lap=gt.lap_count,
                        elapsed_time=gt.elapsed_time,
                    )
                    recorder.record(frame, ovl_img, cmd)
    finally:
        if recorder is not None:
            recorder.close()

    wall_s = max(time.perf_counter() - t0, 1e-6)
    final_gt = sim.get_ground_truth()
    return SimBenchmarkResult(
        track_name=sim.track.name,
        theme=theme,
        duration_s=duration_s,
        laps_completed=final_gt.lap_count,
        laps_per_min=final_gt.lap_count * (60.0 / max(duration_s, 1e-6)),
        off_track_frames=off_track_frames,
        total_frames=total_steps,
        rejected_frames=rejected_frames,
        mean_abs_lateral_offset=float(np.mean(lat_offsets)) if lat_offsets else 0.0,
        avg_speed_mps=float(np.mean(speeds_mps)) if speeds_mps else 0.0,
        avg_fps=total_steps / wall_s,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark M3 autonomy across simulator tracks, themes, and real videos.")
    parser.add_argument("--duration", type=float, default=60.0, help="Simulator race duration in seconds.")
    parser.add_argument("--themes", nargs="+", choices=SUPPORTED_THEMES, default=list(SUPPORTED_THEMES))
    parser.add_argument(
        "--tracks",
        nargs="+",
        default=[
            "configs/tracks/c_circuit.yaml",
            "configs/tracks/oval_hairpin.yaml",
            "configs/tracks/figure_s.yaml",
            "configs/tracks/gp_serpentine.yaml",
            "configs/tracks/technical_gp.yaml",
        ],
    )
    parser.add_argument("--real-videos", nargs="*", default=[], help="Optional real FPV videos to evaluate passively.")
    args = parser.parse_args()

    print("=== Simulator Closed-Loop Benchmark ===")
    for track_path in args.tracks:
        for theme in args.themes:
            res = run_sim_benchmark(track_path, theme=theme, duration_s=args.duration)
            print(res.format_row())

    if args.real_videos:
        print("\n=== Real Video Passive Benchmark ===")
        for vpath in args.real_videos:
            runner = PassiveRunner(ContrastLanePerception(), PurePursuitController())
            summary = runner.run(VideoFileSource(vpath))
            print(f"\n[{Path(vpath).name}]")
            print(summary.format_report())


if __name__ == "__main__":
    main()
