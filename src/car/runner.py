"""Real-time autonomous runner for the physical WiFi FPV RC car.

Safety-first workflow: starts in STANDBY (car stopped) unless --armed is passed.
Press G to toggle autonomous driving, SPACE for instant Emergency Stop, Q/Esc to stop & quit.

Usage:
    py -m src.car.runner --ip 172.16.11.1 --output recordings/real_race_01
    py -m src.car.runner --ip 172.16.11.1 --dry-run
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from src.autonomy import ContrastLanePerception, PurePursuitController
from src.car.actuator import WifiCarActuator
from src.car.calibration import CarCalibration, load_car_calibration
from src.car.measure_delay import measure_startup_delay_s
from src.car.protocol import CarProtocolConfig
from src.car.video_source import RtspVideoSource
from src.car.wifi import (
    car_preset_display_name,
    extract_wifi_last4,
    get_connected_wifi_ssid,
    match_car_config_by_wifi,
)
from src.core.display import enable_high_dpi
from src.core.interfaces import CarActuator, Controller, Perception, VideoSource
from src.core.models import ControlCommand
from src.telemetry import OverlayRenderer, RaceRecorder

WINDOW_NAME = "Autonomous Race - Real RC Car Control"


class RealCarRunner:
    """Closed-loop real-car runner wiring RTSP video -> M3 autonomy -> UDP heartbeat + recording."""

    def __init__(
        self,
        source: VideoSource,
        actuator: CarActuator,
        perception: Perception | None = None,
        controller: Controller | None = None,
        overlay: OverlayRenderer | None = None,
        speed_scale: float = 1.0,
        car_name: str | None = None,
        wifi_last4: str | None = None,
    ) -> None:
        self.source = source
        self.actuator = actuator
        self.perception = perception or ContrastLanePerception()
        self.controller = controller or PurePursuitController()
        self.overlay = overlay or OverlayRenderer()
        self.speed_scale = max(0.1, min(1.5, float(speed_scale)))
        self.car_name = car_name
        self.wifi_last4 = wifi_last4

    def run(
        self,
        *,
        armed: bool = False,
        output_dir: str | Path | None = None,
        show: bool = True,
        display_height: int = 540,
        max_frames: int | None = None,
        auto_delay_calibration: bool = True,
    ) -> int:
        """Run the closed-loop real-car pipeline with automatic fail-safe stop on exit or stream loss."""
        self.controller.reset()
        if show:
            enable_high_dpi()
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)

        frames_processed = 0
        delay_calibrated = False
        recorder: RaceRecorder | None = None
        try:
            with self.source, self.actuator:
                dt = 1.0 / max(self.source.fps, 1.0)
                ema_fps = self.source.fps
                last_frame_t: float | None = None
                if output_dir is not None:
                    recorder = RaceRecorder(output_dir, fps=self.source.fps)
                    recorder.open()

                while max_frames is None or frames_processed < max_frames:
                    if armed and auto_delay_calibration and not delay_calibrated and not getattr(self.actuator, "dry_run", False):
                        delay_calibrated = True
                        measured_s = measure_startup_delay_s(self.source, self.actuator, pulse_speed=85.0)
                        if measured_s is not None and hasattr(self.controller, "set_delay_compensation"):
                            eff_delay_s = min(0.48, measured_s - (0.08 if measured_s > 0.35 else 0.0))
                            self.controller.set_delay_compensation(eff_delay_s)
                            d_frames = max(1, int(round(eff_delay_s * self.source.fps)))
                            print(f"[AutoDelay] Measured {measured_s * 1000:.0f} ms (using {eff_delay_s * 1000:.0f} ms / ~{d_frames} frames)")
                    t0 = time.perf_counter()
                    frame = self.source.read()
                    if frame is None:
                        # Stream disconnected or timed out -> immediately fail-safe stop!
                        self.actuator.stop()
                        break

                    now_t = time.perf_counter()
                    loop_dt = dt if last_frame_t is None else max(0.01, min(0.15, now_t - last_frame_t))
                    last_frame_t = now_t

                    state = self.perception.process(frame)
                    computed_cmd = self.controller.compute(state, loop_dt)
                    scaled_cmd = (
                        ControlCommand(wheel=computed_cmd.wheel, speed=computed_cmd.speed * self.speed_scale)
                        if computed_cmd.speed > 0.0
                        else computed_cmd
                    )
                    active_cmd = scaled_cmd if armed else ControlCommand.stop()
                    if hasattr(self.controller, "notify_executed_command"):
                        self.controller.notify_executed_command(active_cmd)

                    if armed:
                        self.actuator.send(active_cmd)
                    else:
                        self.actuator.send(ControlCommand.stop())

                    frames_processed += 1
                    proc_s = max(time.perf_counter() - t0, 1e-6)
                    ema_fps = 0.85 * ema_fps + 0.15 * min(999.9, 1.0 / proc_s)

                    mode_lbl = "REAL:ARMED" if armed else "REAL:STANDBY (G=Go, Space=E-Stop)"
                    ovl_img = self.overlay.render(
                        frame,
                        state,
                        active_cmd,
                        measured_fps=ema_fps,
                        mode=mode_lbl,
                        elapsed_time=frame.timestamp,
                        car_name=self.car_name,
                        wifi_last4=self.wifi_last4,
                    )

                    if recorder is not None:
                        recorder.record(frame, ovl_img, active_cmd)

                    if show:
                        scale = display_height / ovl_img.shape[0]
                        disp_w = int(round(ovl_img.shape[1] * scale))
                        disp = cv2.resize(
                            ovl_img,
                            (disp_w, display_height),
                            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
                        )
                        cv2.imshow(WINDOW_NAME, disp)
                        key = cv2.waitKey(1) & 0xFF
                        if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                            break
                        elif key == ord(" "):
                            armed = False
                            self.actuator.stop()
                            self.controller.reset()
                        elif key in (ord("g"), ord("G")):
                            armed = not armed
                            if not armed:
                                self.actuator.stop()
                                self.controller.reset()
        finally:
            if recorder is not None:
                recorder.close()
            if show:
                cv2.destroyAllWindows()

        return frames_processed


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomous WiFi FPV RC car controller (RTSP + UDP heartbeat).")
    parser.add_argument(
        "--config",
        default=None,
        help="Path to YAML car calibration file (omit to auto-detect car preset by connected WiFi SSID).",
    )
    parser.add_argument("--ip", default=None, help="Override RC car WiFi IP address.")
    parser.add_argument("--port", type=int, default=None, help="Override RC car UDP control port.")
    parser.add_argument("--rtsp", default=None, help="Override RTSP URL.")
    parser.add_argument("--speed-scale", type=float, default=None, help="Override Sim-to-Real speed multiplier.")
    parser.add_argument("--output", default=None, help="Optional directory to save original.mp4, overlay.mp4, commands.csv.")
    parser.add_argument("--armed", action="store_true", help="Start driving immediately (default starts in safe STANDBY).")
    parser.add_argument("--dry-run", action="store_true", help="Do not transmit UDP packets (safe video/CV check).")
    parser.add_argument("--no-auto-delay", action="store_true", help="Skip the 1-pulse startup delay calibration.")
    parser.add_argument("--no-show", action="store_true", help="Disable live preview window.")
    args = parser.parse_args()

    wifi_ssid = get_connected_wifi_ssid()
    if args.config is not None:
        cfg_path = Path(args.config)
    else:
        cfg_path, matched = match_car_config_by_wifi(wifi_ssid)
        if matched:
            print(f"[WiFi] Auto-matched SSID {wifi_ssid!r} -> {cfg_path}")
        else:
            print(f"[WiFi] Unknown/unmatched SSID {wifi_ssid!r} -> using default {cfg_path}")
    cal = load_car_calibration(cfg_path) if cfg_path.exists() else CarCalibration(protocol=CarProtocolConfig())
    proto = cal.protocol
    car_ip = args.ip or proto.car_ip
    port = args.port if args.port is not None else proto.control_port
    rtsp_url = args.rtsp or (f"rtsp://{car_ip}/live/ch00_1" if args.ip else proto.rtsp_url)
    speed_scale = args.speed_scale if args.speed_scale is not None else cal.speed_scale

    from dataclasses import replace

    proto = replace(proto, car_ip=car_ip, control_port=port, rtsp_url=rtsp_url)
    runner = RealCarRunner(
        source=RtspVideoSource(rtsp_url=proto.rtsp_url),
        actuator=WifiCarActuator(proto, dry_run=args.dry_run),
        speed_scale=speed_scale,
        car_name=car_preset_display_name(cfg_path),
        wifi_last4=extract_wifi_last4(wifi_ssid),
    )
    count = runner.run(
        armed=args.armed,
        output_dir=args.output,
        show=not args.no_show,
        auto_delay_calibration=not args.no_auto_delay,
    )
    print(f"RealCarRunner exited safely after {count} frame(s).")


if __name__ == "__main__":
    main()
