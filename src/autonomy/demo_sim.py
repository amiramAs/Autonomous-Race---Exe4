"""Live autonomous simulator demo viewer with Overlay (centerline + borders), minimap, and optional recording.

Usage:
    py -m src.autonomy.demo_sim --track configs/tracks/c_circuit.yaml --theme dark_mat
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from src.autonomy.control import PurePursuitController
from src.autonomy.perception import ContrastLanePerception
from src.core.display import enable_high_dpi
from src.simulator import SUPPORTED_THEMES, FpvSimulator, NoiseConfig, TrackTheme
from src.telemetry import OverlayRenderer, RaceRecorder

WINDOW_NAME = "Autonomous Race Simulator - Autonomous Mode"


def run_autonomous_demo(
    track_path: str | Path,
    theme: TrackTheme = "dark_mat",
    fps: float = 25.0,
    blur: float = 0.0,
    output_dir: str | Path | None = None,
    display_height: int = 450,
) -> None:
    """Launch crisp 1:1 High-DPI live autonomous driving demo in the FPV simulator."""
    enable_high_dpi()
    sim = FpvSimulator.from_track_file(
        track_path,
        theme=theme,
        fps=fps,
        noise_config=NoiseConfig(motion_blur_scale=blur),
    )
    perception = ContrastLanePerception()
    controller = PurePursuitController()
    overlay = OverlayRenderer()

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    frame_period = 1.0 / sim.fps
    ema_fps = sim.fps

    recorder: RaceRecorder | None = None
    try:
        if output_dir is not None:
            recorder = RaceRecorder(output_dir, fps=sim.fps)
            recorder.open()

        with sim:
            while True:
                t0 = time.perf_counter()
                frame = sim.read()
                assert frame is not None

                state = perception.process(frame)
                cmd = controller.compute(state, sim.dt)
                sim.send(cmd)
                gt = sim.get_ground_truth()

                proc_s = max(time.perf_counter() - t0, 1e-6)
                ema_fps = 0.85 * ema_fps + 0.15 * min(999.9, 1.0 / proc_s)

                ovl_img = overlay.render(
                    frame,
                    state,
                    cmd,
                    measured_fps=ema_fps,
                    mode=f"AUTO:{sim.track.theme}",
                    lap=gt.lap_count,
                    elapsed_time=gt.elapsed_time,
                )

                if recorder is not None:
                    recorder.record(frame, ovl_img, cmd)

                # Compose crisp 1:1 side-by-side (overlay FPV + top-down minimap)
                scale = display_height / ovl_img.shape[0]
                fpv_w = int(round(ovl_img.shape[1] * scale))
                fpv_disp = cv2.resize(ovl_img, (fpv_w, display_height), interpolation=cv2.INTER_LINEAR)
                mini = sim.render_top_down(size=display_height)

                bot_h = 30
                canvas = np.full((display_height + bot_h, fpv_w + display_height, 3), (22, 22, 26), dtype=np.uint8)
                canvas[:display_height, :fpv_w] = fpv_disp
                canvas[:display_height, fpv_w:] = mini
                cv2.line(canvas, (fpv_w, 0), (fpv_w, display_height), (55, 55, 62), 2)

                hint = (
                    f"Track: {sim.track.name} | LatGT: {gt.lateral_offset:+.2f} | "
                    f"Speed: {gt.speed:.2f} m/s | OffTrack: {'YES' if gt.is_off_track else 'NO'} | "
                    "T: Switch Theme | R: Reset | Q/Esc: Quit"
                )
                cv2.putText(
                    canvas,
                    hint,
                    (12, display_height + 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (210, 210, 215),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imshow(WINDOW_NAME, canvas)

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                wait_ms = max(1, int(round(frame_period * 1000.0 - elapsed_ms)))
                key = cv2.waitKey(wait_ms) & 0xFF
                if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
                elif key in (ord("t"), ord("T")):
                    sim.cycle_theme()
                    perception.reset()
                elif key in (ord("r"), ord("R")):
                    sim.reset()
                    perception.reset()
                    controller.reset()
    finally:
        if recorder is not None:
            recorder.close()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Live autonomous driving demo in the FPV Simulator.")
    parser.add_argument("--track", default="configs/tracks/c_circuit.yaml", help="Path to YAML track config.")
    parser.add_argument("--theme", choices=SUPPORTED_THEMES, default="dark_mat", help="Visual track surface theme.")
    parser.add_argument("--fps", type=float, default=25.0, help="Simulation frame rate.")
    parser.add_argument("--blur", type=float, default=0.0, help="Motion blur scale.")
    parser.add_argument("--output", default=None, help="Optional directory to record original.mp4, overlay.mp4, commands.csv.")
    args = parser.parse_args()
    run_autonomous_demo(
        track_path=args.track,
        theme=args.theme,
        fps=args.fps,
        blur=args.blur,
        output_dir=args.output,
    )


if __name__ == "__main__":
    main()
