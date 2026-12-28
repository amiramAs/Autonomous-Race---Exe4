"""Interactive manual keyboard driving CLI for the FPV simulator (FR-SIM-06).

Hold keys to drive; releasing keys smoothly returns throttle to 0% and steering to 50% (center).
HUD text is drawn at native 1:1 window pixels with High-DPI awareness for razor-sharp rendering.

Usage:
    py -m src.simulator.manual --track configs/tracks/c_circuit.yaml --theme white_board --speed 60
"""

from __future__ import annotations

import argparse
import ctypes
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from src.core.display import enable_high_dpi
from src.core.models import WHEEL_CENTER, ControlCommand
from src.simulator.env import FpvSimulator
from src.simulator.physics import CarPhysicsConfig
from src.simulator.renderer import NoiseConfig
from src.simulator.track import SUPPORTED_THEMES, TrackTheme

WINDOW_NAME = "Autonomous Race Simulator - Manual Drive"

# Windows Virtual-Key codes for real-time hold detection
_VK_LEFT = 0x25
_VK_UP = 0x26
_VK_RIGHT = 0x27
_VK_DOWN = 0x28
_VK_SPACE = 0x20
_VK_A = 0x41
_VK_D = 0x44
_VK_S = 0x53
_VK_W = 0x57


def _is_window_focused(window_title: str) -> bool:
    """Return True if the OpenCV simulator window currently has OS focus (Windows)."""
    if sys.platform != "win32":
        return True
    try:
        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return False
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, buf, 256)
        return buf.value == window_title
    except Exception:
        return True


def _win_key_down(vk_code: int) -> bool:
    """Check whether a virtual key is currently held down on Windows."""
    if sys.platform != "win32":
        return False
    try:
        return bool(ctypes.windll.user32.GetAsyncKeyState(vk_code) & 0x8000)
    except Exception:
        return False


def update_manual_controls(
    wheel: float,
    speed: float,
    *,
    forward: bool,
    brake: bool,
    left: bool,
    right: bool,
    dt: float,
    reverse: bool = False,
    throttle_rate: float = 180.0,
    steer_rate: float = 140.0,
    return_rate: float = 240.0,
    target_speed: float = 60.0,
) -> tuple[float, float]:
    """Update manual (wheel, speed) with smooth hold-to-drive and automatic return to neutral.

    - Holding forward ramps speed toward +target_speed; holding reverse ramps toward -target_speed.
    - Releasing throttle smoothly returns speed toward 0% from either direction.
    - Holding brake immediately zeros speed.
    - Holding left/right steers smoothly; releasing both returns steering smoothly to 50% (center).
    """
    target_speed = max(5.0, min(100.0, float(target_speed)))

    if brake:
        speed = 0.0
    elif forward and not reverse:
        if speed < target_speed:
            speed = min(target_speed, speed + throttle_rate * dt)
        else:
            speed = max(target_speed, speed - return_rate * dt)
    elif reverse and not forward:
        neg_target = -target_speed
        if speed > neg_target:
            speed = max(neg_target, speed - throttle_rate * dt)
        else:
            speed = min(neg_target, speed + return_rate * dt)
    else:
        if speed > 0.0:
            speed = max(0.0, speed - return_rate * dt)
        elif speed < 0.0:
            speed = min(0.0, speed + return_rate * dt)

    steer_dir = int(right) - int(left)  # -1 left, 0 release/both, +1 right
    if steer_dir < 0:
        wheel = max(0.0, wheel - steer_rate * dt)
    elif steer_dir > 0:
        wheel = min(100.0, wheel + steer_rate * dt)
    else:
        if wheel < WHEEL_CENTER:
            wheel = min(WHEEL_CENTER, wheel + return_rate * dt)
        elif wheel > WHEEL_CENTER:
            wheel = max(WHEEL_CENTER, wheel - return_rate * dt)

    return wheel, speed


def _compose_crisp_hud(
    fpv: np.ndarray,
    top_down: np.ndarray,
    cmd: ControlCommand,
    target_speed: float,
    speed_mps: float,
    track_name: str,
    theme: str,
    lap: int,
    elapsed: float,
    off_track: bool,
    lat_offset: float,
    display_height: int = 450,
) -> np.ndarray:
    """Resize imagery first, then draw HUD text at native 1:1 pixels so fonts stay razor-sharp."""
    scale = display_height / fpv.shape[0]
    fpv_w = int(round(fpv.shape[1] * scale))
    fpv_disp = cv2.resize(fpv, (fpv_w, display_height), interpolation=cv2.INTER_LINEAR)
    mini_disp = cv2.resize(top_down, (display_height, display_height), interpolation=cv2.INTER_AREA)

    top_bar_h = 38
    bot_bar_h = 34
    total_w = fpv_w + display_height
    total_h = top_bar_h + display_height + bot_bar_h

    canvas = np.full((total_h, total_w, 3), (22, 22, 26), dtype=np.uint8)
    canvas[top_bar_h : top_bar_h + display_height, :fpv_w] = fpv_disp
    canvas[top_bar_h : top_bar_h + display_height, fpv_w:] = mini_disp

    # Crisp divider between FPV and minimap
    cv2.line(canvas, (fpv_w, top_bar_h), (fpv_w, top_bar_h + display_height), (55, 55, 62), 2)

    # Full-width top status bar (never overflows)
    status = (
        f"Track: {track_name}  |  Theme: {theme}  |  Lap: {lap}  |  Time: {elapsed:5.1f}s  |  "
        f"Wheel: {cmd.wheel:5.1f}%  |  Speed: {cmd.speed:5.1f}% (Max: {target_speed:3.0f}%, {speed_mps:.2f} m/s)"
    )
    cv2.putText(canvas, status, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 240, 240), 1, cv2.LINE_AA)

    # Lane status badge inside FPV viewport
    if off_track:
        cv2.rectangle(canvas, (12, top_bar_h + 10), (170, top_bar_h + 44), (25, 25, 180), thickness=-1)
        cv2.putText(
            canvas, "OFF TRACK!", (22, top_bar_h + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA
        )
    else:
        cv2.rectangle(canvas, (12, top_bar_h + 10), (185, top_bar_h + 38), (24, 34, 26), thickness=-1)
        cv2.putText(
            canvas,
            f"Lat offset: {lat_offset:+.2f}",
            (20, top_bar_h + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (90, 235, 130),
            1,
            cv2.LINE_AA,
        )

    # Full-width bottom keybind hint bar
    help_txt = (
        "Hold W/Up: Gas  |  S/Down: Reverse  |  A/D or Left/Right: Steer  |  +/- or 1-9,0: Speed  |  "
        "Space: Brake  |  T: Theme  |  R: Reset  |  Q/Esc: Quit"
    )
    cv2.putText(
        canvas, help_txt, (12, total_h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (205, 205, 210), 1, cv2.LINE_AA
    )
    return canvas


def run_manual_simulator(
    track_path: str | Path,
    theme: TrackTheme = "dark_mat",
    fps: float = 25.0,
    blur: float = 0.0,
    target_speed: float = 60.0,
    max_speed_mps: float = 0.85,
    max_steer_deg: float = 21.5,
    display_height: int = 450,
) -> None:
    """Launch crisp 1:1 High-DPI interactive window for hold-to-drive manual RC driving."""
    enable_high_dpi()

    phys_cfg = CarPhysicsConfig(max_speed_mps=max_speed_mps, max_steer_deg=max_steer_deg)
    noise = NoiseConfig(motion_blur_scale=blur)
    sim = FpvSimulator.from_track_file(
        track_path,
        theme=theme,
        fps=fps,
        physics_config=phys_cfg,
        noise_config=noise,
    )

    wheel = WHEEL_CENTER
    speed = 0.0
    target_speed = max(10.0, min(100.0, float(target_speed)))
    frame_period = 1.0 / sim.fps

    # WINDOW_AUTOSIZE guarantees exact 1:1 pixel mapping with zero blurry OpenCV stretch
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)

    with sim:
        while True:
            t0 = time.perf_counter()

            focused = _is_window_focused(WINDOW_NAME)
            forward = focused and (_win_key_down(_VK_W) or _win_key_down(_VK_UP))
            reverse = focused and (_win_key_down(_VK_S) or _win_key_down(_VK_DOWN))
            brake = focused and _win_key_down(_VK_SPACE)
            left = focused and (_win_key_down(_VK_A) or _win_key_down(_VK_LEFT))
            right = focused and (_win_key_down(_VK_D) or _win_key_down(_VK_RIGHT))

            wheel, speed = update_manual_controls(
                wheel,
                speed,
                forward=forward,
                reverse=reverse,
                brake=brake,
                left=left,
                right=right,
                dt=sim.dt,
                target_speed=target_speed,
            )

            cmd = ControlCommand(wheel=wheel, speed=speed)
            frame, gt = sim.step(cmd)
            assert frame is not None
            minimap = sim.render_top_down(size=display_height)
            combined = _compose_crisp_hud(
                fpv=frame.image,
                top_down=minimap,
                cmd=cmd,
                target_speed=target_speed,
                speed_mps=gt.speed,
                track_name=sim.track.name,
                theme=sim.track.theme,
                lap=gt.lap_count,
                elapsed=gt.elapsed_time,
                off_track=gt.is_off_track,
                lat_offset=gt.lateral_offset,
                display_height=display_height,
            )
            cv2.imshow(WINDOW_NAME, combined)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            wait_ms = max(1, int(round(frame_period * 1000.0 - elapsed_ms)))
            key = cv2.waitKeyEx(wait_ms) & 0xFF

            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("r"), ord("R")):
                sim.reset()
                wheel = WHEEL_CENTER
                speed = 0.0
            elif key in (ord("t"), ord("T")):
                sim.cycle_theme()
            elif key in (ord("+"), ord("=")):
                target_speed = min(100.0, target_speed + 10.0)
            elif key in (ord("-"), ord("_")):
                target_speed = max(10.0, target_speed - 10.0)
            elif ord("1") <= key <= ord("9"):
                target_speed = float((key - ord("0")) * 10)
            elif key == ord("0"):
                target_speed = 100.0

    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive manual driving in the FPV Race Simulator.")
    parser.add_argument("--track", default="configs/tracks/c_circuit.yaml", help="Path to YAML track config.")
    parser.add_argument("--theme", choices=SUPPORTED_THEMES, default="dark_mat", help="Visual track surface theme.")
    parser.add_argument("--fps", type=float, default=25.0, help="Simulation frame rate.")
    parser.add_argument("--speed", type=float, default=60.0, help="Target manual drive speed %% (10..100).")
    parser.add_argument("--max-speed", type=float, default=0.85, help="Car physical max speed in m/s (at 100%%).")
    parser.add_argument("--max-steer", type=float, default=21.5, help="Car max front wheel steering angle in degrees.")
    parser.add_argument("--blur", type=float, default=0.0, help="Motion blur scale (e.g. 2.5 for realistic turn blur).")
    parser.add_argument("--height", type=int, default=450, help="Native viewport height in pixels (crisp 1:1 DPI).")
    args = parser.parse_args()
    run_manual_simulator(
        track_path=args.track,
        theme=args.theme,
        fps=args.fps,
        blur=args.blur,
        target_speed=args.speed,
        max_speed_mps=args.max_speed,
        max_steer_deg=args.max_steer,
        display_height=args.height,
    )


if __name__ == "__main__":
    main()
