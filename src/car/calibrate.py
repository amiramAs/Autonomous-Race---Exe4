"""Interactive Sim-to-Real calibration & hardware sanity-check CLI for the WiFi RC car (M4.2).

Run with wheels lifted off the ground first!
Usage:
    py -m src.car.calibrate --config configs/car_calibration.yaml
    py -m src.car.calibrate --config configs/car_calibration.yaml --no-video
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from src.car.actuator import WifiCarActuator
from src.car.calibration import CarCalibration, load_car_calibration, save_car_calibration
from src.car.protocol import build_udp_packet
from src.car.video_source import RtspVideoSource
from src.core.display import enable_high_dpi

WINDOW_NAME = "Autonomous Race - Physical RC Car Calibration"


def _render_calibration_panel(
    video_img: np.ndarray | None,
    cal: CarCalibration,
    steer_byte: int,
    throttle_byte: int,
    status_msg: str,
) -> np.ndarray:
    """Draw a crisp 1:1 High-DPI calibration HUD over the live camera (or dark panel if --no-video)."""
    w, h = 800, 480
    if video_img is not None:
        canvas = cv2.resize(video_img, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        canvas = np.full((h, w, 3), (26, 28, 34), dtype=np.uint8)
        cv2.putText(
            canvas,
            "UDP-ONLY CALIBRATION MODE (--no-video)",
            (180, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (160, 165, 175),
            2,
            cv2.LINE_AA,
        )

    p = cal.protocol
    # Semi-transparent top info panel
    panel_h = 148
    roi = canvas[:panel_h, :]
    bg = np.full_like(roi, (18, 20, 26))
    cv2.addWeighted(bg, 0.80, roi, 0.20, 0.0, dst=roi)

    font = cv2.FONT_HERSHEY_SIMPLEX
    lines = [
        f"Target: {p.car_ip}:{p.control_port}  |  RTSP: {p.rtsp_url}",
        f"LIVE BYTES  ->  Steer: {steer_byte:3d} (0x{steer_byte:02X})   Throttle: {throttle_byte:3d} (0x{throttle_byte:02X})",
        f"STEERING    ->  center={p.steering_center} (0x{p.steering_center:02X})  min={p.steering_min}  max={p.steering_max}  invert={p.invert_steering}",
        f"THROTTLE    ->  stop={p.throttle_stop}  fwd=[{p.throttle_min_forward}..{p.throttle_max_forward}]  rev=[{p.throttle_min_reverse}..{p.throttle_max_reverse}]  inv={p.invert_throttle}  scale={cal.speed_scale:.2f}",
        f"STATUS: {status_msg}",
    ]
    colors = [(200, 205, 215), (0, 255, 255), (120, 235, 150), (120, 210, 255), (255, 220, 100)]
    for i, (txt, col) in enumerate(zip(lines, colors)):
        cv2.putText(canvas, txt, (14, 26 + i * 27), font, 0.52, col, 1, cv2.LINE_AA)

    # Bottom controls legend
    bot_h = 56
    bot_roi = canvas[h - bot_h :, :]
    bot_bg = np.full_like(bot_roi, (18, 20, 26))
    cv2.addWeighted(bot_bg, 0.85, bot_roi, 0.15, 0.0, dst=bot_roi)
    help1 = "A/D: Steer -/+4  |  1/2: Set Min/Max Steer  |  [/]: Trim Center  |  C: Center  |  I: Invert Steer  |  SPACE: STOP"
    help2 = "W/S: Throt +/-1 | M/X: Min/Max Fwd | N/V: Min/Max Rev | F: Inv Throt | K: SAVE | Q: Quit"
    cv2.putText(canvas, help1, (14, h - 34), font, 0.46, (220, 220, 225), 1, cv2.LINE_AA)
    cv2.putText(canvas, help2, (14, h - 12), font, 0.46, (220, 220, 225), 1, cv2.LINE_AA)
    return canvas


def _send_raw_bytes(actuator: WifiCarActuator, steer_byte: int, throttle_byte: int) -> None:
    """Directly transmit raw steering/throttle bytes through actuator heartbeat for calibration."""
    pkt = build_udp_packet(steer_byte, throttle_byte, actuator.config)
    with actuator._lock:
        actuator._latest_packet = pkt
    actuator._transmit(pkt)


def run_calibration(
    config_path: str | Path = "configs/car_calibration.yaml",
    *,
    no_video: bool = False,
    dry_run: bool = False,
) -> None:
    """Launch interactive hardware calibration window (lift wheels off the ground first!)."""
    enable_high_dpi()
    cfg_path = Path(config_path)
    cal = load_car_calibration(cfg_path) if cfg_path.exists() else CarCalibration(protocol=WifiCarActuator().config)

    actuator = WifiCarActuator(cal.protocol, dry_run=dry_run)
    video_src: RtspVideoSource | None = None
    if not no_video:
        print(f"Connecting to RTSP stream {cal.protocol.rtsp_url} ...")
        video_src = RtspVideoSource(cal.protocol.rtsp_url, read_timeout_s=0.35, first_frame_timeout_s=4.0)
        try:
            video_src.open()
            print(f"RTSP connected ({video_src.active_backend} / {video_src.active_transport}).")
        except ConnectionError as exc:
            print(f"[WARN] {exc} - continuing in UDP-only mode.")
            video_src = None

    steer_byte = cal.protocol.steering_center
    throttle_byte = cal.protocol.throttle_stop
    status_msg = "LIFT WHEELS OFF GROUND! Press A/D or W/S gently to verify direction."

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
    try:
        with actuator:
            while True:
                img = None
                if video_src is not None:
                    frame = video_src.read()
                    if frame is not None:
                        img = frame.image

                panel = _render_calibration_panel(img, cal, steer_byte, throttle_byte, status_msg)
                cv2.imshow(WINDOW_NAME, panel)

                key = cv2.waitKey(30) & 0xFF
                if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
                elif key == ord(" "):
                    steer_byte = cal.protocol.steering_center
                    throttle_byte = cal.protocol.throttle_stop
                    actuator.stop()
                    status_msg = "STOPPED (neutral 0x80)."
                elif key in (ord("a"), ord("A")):
                    steer_byte = max(0, steer_byte - 4)
                    _send_raw_bytes(actuator, steer_byte, throttle_byte)
                    status_msg = f"Steer nudged down -> 0x{steer_byte:02X}"
                elif key in (ord("d"), ord("D")):
                    steer_byte = min(255, steer_byte + 4)
                    _send_raw_bytes(actuator, steer_byte, throttle_byte)
                    status_msg = f"Steer nudged up -> 0x{steer_byte:02X}"
                elif key in (ord("c"), ord("C")):
                    steer_byte = cal.protocol.steering_center
                    _send_raw_bytes(actuator, steer_byte, throttle_byte)
                    status_msg = f"Steering centered -> 0x{steer_byte:02X}"
                elif key == ord("["):
                    new_c = max(0, cal.protocol.steering_center - 1)
                    cal = replace(cal, protocol=replace(cal.protocol, steering_center=new_c))
                    actuator.config = cal.protocol
                    steer_byte = new_c
                    _send_raw_bytes(actuator, steer_byte, throttle_byte)
                    status_msg = f"Trimmed steering center -> {new_c} (0x{new_c:02X})"
                elif key == ord("]"):
                    new_c = min(255, cal.protocol.steering_center + 1)
                    cal = replace(cal, protocol=replace(cal.protocol, steering_center=new_c))
                    actuator.config = cal.protocol
                    steer_byte = new_c
                    _send_raw_bytes(actuator, steer_byte, throttle_byte)
                    status_msg = f"Trimmed steering center -> {new_c} (0x{new_c:02X})"
                elif key == ord("1"):
                    cal = replace(cal, protocol=replace(cal.protocol, steering_min=steer_byte))
                    actuator.config = cal.protocol
                    status_msg = f"Set steering_min (full left) = {steer_byte} (0x{steer_byte:02X})"
                elif key == ord("2"):
                    cal = replace(cal, protocol=replace(cal.protocol, steering_max=steer_byte))
                    actuator.config = cal.protocol
                    status_msg = f"Set steering_max (full right) = {steer_byte} (0x{steer_byte:02X})"
                elif key in (ord("i"), ord("I")):
                    cal = replace(cal, protocol=replace(cal.protocol, invert_steering=not cal.protocol.invert_steering))
                    actuator.config = cal.protocol
                    status_msg = f"invert_steering = {cal.protocol.invert_steering}"
                elif key in (ord("w"), ord("W")):
                    throttle_byte = min(255, throttle_byte + 1)
                    _send_raw_bytes(actuator, steer_byte, throttle_byte)
                    status_msg = f"Throttle nudged up -> {throttle_byte} (0x{throttle_byte:02X})"
                elif key in (ord("s"), ord("S")):
                    throttle_byte = max(0, throttle_byte - 1)
                    _send_raw_bytes(actuator, steer_byte, throttle_byte)
                    status_msg = f"Throttle nudged down -> {throttle_byte} (0x{throttle_byte:02X})"
                elif key in (ord("m"), ord("M")):
                    cal = replace(cal, protocol=replace(cal.protocol, throttle_min_forward=throttle_byte))
                    actuator.config = cal.protocol
                    status_msg = f"Set throttle_min_forward = {throttle_byte} (0x{throttle_byte:02X})"
                elif key in (ord("x"), ord("X")):
                    cal = replace(cal, protocol=replace(cal.protocol, throttle_max_forward=throttle_byte))
                    actuator.config = cal.protocol
                    status_msg = f"Set throttle_max_forward = {throttle_byte} (0x{throttle_byte:02X})"
                elif key in (ord("n"), ord("N")):
                    cal = replace(cal, protocol=replace(cal.protocol, throttle_min_reverse=throttle_byte))
                    actuator.config = cal.protocol
                    status_msg = f"Set throttle_min_reverse = {throttle_byte} (0x{throttle_byte:02X})"
                elif key in (ord("v"), ord("V")):
                    cal = replace(cal, protocol=replace(cal.protocol, throttle_max_reverse=throttle_byte))
                    actuator.config = cal.protocol
                    status_msg = f"Set throttle_max_reverse = {throttle_byte} (0x{throttle_byte:02X})"
                elif key in (ord("f"), ord("F")):
                    cal = replace(cal, protocol=replace(cal.protocol, invert_throttle=not cal.protocol.invert_throttle))
                    actuator.config = cal.protocol
                    status_msg = f"invert_throttle = {cal.protocol.invert_throttle}"
                elif key in (ord("k"), ord("K")):
                    save_car_calibration(cfg_path, cal)
                    status_msg = f"SAVED calibration to {cfg_path}"
    finally:
        if video_src is not None:
            video_src.close()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive WiFi RC car hardware test & calibration tool.")
    parser.add_argument("--config", default="configs/car_calibration.yaml", help="Calibration YAML path.")
    parser.add_argument("--no-video", action="store_true", help="Skip RTSP video stream and test UDP control only.")
    parser.add_argument("--dry-run", action="store_true", help="Do not transmit UDP packets.")
    args = parser.parse_args()
    run_calibration(config_path=args.config, no_video=args.no_video, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
