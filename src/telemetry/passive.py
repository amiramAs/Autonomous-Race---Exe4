"""Open-loop Passive Video Runner for evaluating perception + control on real FPV clips (FR-OVL-03).

Usage:
    py -m src.telemetry.passive --video data/sample_videos/raw.mp4 --output recordings/passive_demo --max-frames 150
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.core.display import enable_high_dpi
from src.core.interfaces import Controller, Perception, VideoSource
from src.core.models import WHEEL_CENTER, ControlCommand, Frame, LaneState
from src.telemetry.overlay import OverlayRenderer
from src.telemetry.recorder import RaceRecorder
from src.telemetry.video_source import VideoFileSource

PREVIEW_WINDOW = "Autonomous Race - Passive Video Evaluation"


@dataclass(frozen=True)
class PassiveSummary:
    """Quantitative summary of an open-loop passive video evaluation run."""

    total_frames: int
    valid_frames: int
    rejected_frames: int
    rejected_ratio: float
    avg_fps: float
    wheel_mean: float
    wheel_std: float
    speed_mean: float
    speed_std: float
    elapsed_wall_s: float
    output_dir: Path | None = None

    def format_report(self) -> str:
        lines = [
            "=== Passive Run Summary ===",
            f"Frames    : {self.total_frames} (valid={self.valid_frames}, rejected={self.rejected_frames}, {self.rejected_ratio * 100.0:.1f}%)",
            f"Speed     : {self.avg_fps:.1f} FPS ({self.elapsed_wall_s:.2f}s wall time)",
            f"Wheel (%) : mean={self.wheel_mean:.2f}, std={self.wheel_std:.2f}",
            f"Speed (%) : mean={self.speed_mean:.2f}, std={self.speed_std:.2f}",
        ]
        if self.output_dir is not None:
            lines.append(f"Recorded  : {self.output_dir}")
        return "\n".join(lines)


class PassthroughBaselinePerception(Perception):
    """Minimal smoke-test perception placeholder (used only before M3 algorithm is plugged in)."""

    def process(self, frame: Frame) -> LaneState:
        gray_mean = float(cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY).mean())
        if gray_mean < 10.0:
            return LaneState.invalid("black_frame")
        h, w = frame.height, frame.width
        pts = [(w // 2, int(h * 0.95)), (w // 2, int(h * 0.62))]
        return LaneState(is_valid=True, lateral_offset=0.0, heading_error=0.0, centerline_points=pts, confidence=1.0)


class PassthroughBaselineController(Controller):
    """Minimal neutral smoke-test controller placeholder (replaced in M3)."""

    def compute(self, state: LaneState, dt: float) -> ControlCommand:
        if not state.is_valid:
            return ControlCommand.stop()
        return ControlCommand(wheel=WHEEL_CENTER, speed=40.0)

    def reset(self) -> None:
        pass


class PassiveRunner:
    """Runs Perception + Controller open-loop over any VideoSource with Overlay & Recording."""

    def __init__(
        self,
        perception: Perception,
        controller: Controller,
        overlay: OverlayRenderer | None = None,
    ) -> None:
        self.perception = perception
        self.controller = controller
        self.overlay = overlay or OverlayRenderer()

    def run(
        self,
        source: VideoSource,
        *,
        output_dir: str | Path | None = None,
        show: bool = False,
        display_height: int = 540,
        mode_label: str = "PASSIVE",
    ) -> PassiveSummary:
        """Process all frames from source, optionally recording and showing a crisp 1:1 preview."""
        self.controller.reset()
        out_path = Path(output_dir) if output_dir is not None else None
        if show:
            enable_high_dpi()
            cv2.namedWindow(PREVIEW_WINDOW, cv2.WINDOW_AUTOSIZE)

        wheels: list[float] = []
        speeds: list[float] = []
        valid_frames = 0
        rejected_frames = 0

        t_start = time.perf_counter()
        recorder: RaceRecorder | None = None
        try:
            with source:
                dt = 1.0 / max(source.fps, 1.0)
                if out_path is not None:
                    recorder = RaceRecorder(out_path, fps=source.fps)
                    recorder.open()

                ema_fps = source.fps
                while True:
                    t0 = time.perf_counter()
                    frame = source.read()
                    if frame is None:
                        break

                    lane_state = self.perception.process(frame)
                    cmd = self.controller.compute(lane_state, dt)

                    if lane_state.is_valid:
                        valid_frames += 1
                    else:
                        rejected_frames += 1
                    wheels.append(cmd.wheel)
                    speeds.append(cmd.speed)

                    proc_s = max(time.perf_counter() - t0, 1e-6)
                    inst_fps = min(999.9, 1.0 / proc_s)
                    ema_fps = 0.85 * ema_fps + 0.15 * inst_fps

                    ovl_img = self.overlay.render(
                        frame,
                        lane_state,
                        cmd,
                        measured_fps=ema_fps,
                        mode=mode_label,
                        elapsed_time=frame.timestamp,
                    )

                    if recorder is not None:
                        recorder.record(frame, ovl_img, cmd)

                    if show:
                        scale = display_height / ovl_img.shape[0]
                        disp_w = int(round(ovl_img.shape[1] * scale))
                        disp = cv2.resize(ovl_img, (disp_w, display_height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
                        cv2.imshow(PREVIEW_WINDOW, disp)
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(PREVIEW_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                            break
        finally:
            if recorder is not None:
                recorder.close()
            if show:
                cv2.destroyAllWindows()

        wall_s = max(time.perf_counter() - t_start, 1e-6)
        total = valid_frames + rejected_frames
        return PassiveSummary(
            total_frames=total,
            valid_frames=valid_frames,
            rejected_frames=rejected_frames,
            rejected_ratio=(rejected_frames / total) if total > 0 else 0.0,
            avg_fps=(total / wall_s) if total > 0 else 0.0,
            wheel_mean=float(np.mean(wheels)) if wheels else WHEEL_CENTER,
            wheel_std=float(np.std(wheels)) if wheels else 0.0,
            speed_mean=float(np.mean(speeds)) if speeds else 0.0,
            speed_std=float(np.std(speeds)) if speeds else 0.0,
            elapsed_wall_s=wall_s,
            output_dir=out_path,
        )


def main() -> None:
    from src.autonomy import ContrastLanePerception, PurePursuitController

    parser = argparse.ArgumentParser(description="Run open-loop Passive Video evaluation with overlay and recording.")
    parser.add_argument("--video", required=True, help="Path to input FPV video file (e.g. data/sample_videos/raw.mp4).")
    parser.add_argument("--output", default=None, help="Optional directory to save original.mp4, overlay.mp4, commands.csv.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional limit on number of frames to process.")
    parser.add_argument("--show", action="store_true", help="Display live High-DPI preview window.")
    parser.add_argument("--baseline", action="store_true", help="Use neutral placeholder instead of M3 autonomy.")
    args = parser.parse_args()

    source = VideoFileSource(args.video, max_frames=args.max_frames)
    if args.baseline:
        perception: Perception = PassthroughBaselinePerception()
        controller: Controller = PassthroughBaselineController()
    else:
        perception = ContrastLanePerception()
        controller = PurePursuitController()

    runner = PassiveRunner(perception=perception, controller=controller)
    summary = runner.run(source, output_dir=args.output, show=args.show)
    print(summary.format_report())


if __name__ == "__main__":
    main()
