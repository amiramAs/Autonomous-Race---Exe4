"""Interactive RTSP video & end-to-end motor latency measurement tool.

Supports two safe measurement modes on the physical WiFi FPV RC car:
1. Visual Millisecond Clock (default, zero motor movement):
   Displays a high-contrast live millisecond clock (SS.mmm) beside the car's live RTSP feed.
   Point the car's camera at the clock on your screen and press SPACE to freeze both sides
   and save a PNG snapshot. Exact glass-to-glass video delay = Left Clock - Right Clock.
   Press L to toggle FFmpeg low-latency flags and T to toggle UDP/TCP transport live.

2. Automated End-to-End Motion Delay (--motor-test):
   Connects both RTSP and the UDP car actuator (starts safely STOPPED). Press P to send a
   brief forward pulse at t_send; the tool detects the first moving RTSP frame at t_seen,
   stops the car immediately, and reports Total End-to-End Delay = (t_seen - t_send) in ms.

Usage:
    py -m src.car.measure_delay
    py -m src.car.measure_delay --transport tcp
    py -m src.car.measure_delay --motor-test --pulse-speed 55
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import replace
from datetime import datetime
from pathlib import Path
import shutil
import threading
import time
from typing import Callable

import cv2
import numpy as np

from src.car.actuator import WifiCarActuator
from src.car.calibration import CarCalibration, load_car_calibration
from src.car.protocol import CarProtocolConfig
from src.car.video_source import VALID_RTSP_BACKENDS, VALID_RTSP_TRANSPORTS, RtspVideoSource
from src.core.display import enable_high_dpi
from src.core.interfaces import CarActuator, VideoSource
from src.core.models import ControlCommand, Frame

WINDOW_NAME = "Autonomous Race - Latency & Delay Measurement"
PANEL_W = 560
PANEL_H = 420
TOP_BAR_H = 42
BOTTOM_BAR_H = 46


def compute_frame_diff(prev_bgr: np.ndarray, curr_bgr: np.ndarray, size: tuple[int, int] = (160, 90)) -> float:
    """Compute mean absolute grayscale pixel difference between two frames (downsampled for noise resilience)."""
    prev_small = cv2.resize(prev_bgr, size, interpolation=cv2.INTER_AREA)
    curr_small = cv2.resize(curr_bgr, size, interpolation=cv2.INTER_AREA)
    prev_gray = cv2.cvtColor(prev_small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    curr_gray = cv2.cvtColor(curr_small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(np.mean(np.abs(curr_gray - prev_gray)))


class MotionSpikeDetector:
    """Adaptive stationary-baseline motion detector for measuring UDP->motion->RTSP latency."""

    def __init__(
        self,
        *,
        baseline_window: int = 20,
        min_abs_diff: float = 3.5,
        sigma_multiplier: float = 5.0,
    ) -> None:
        self.min_abs_diff = float(min_abs_diff)
        self.sigma_multiplier = float(sigma_multiplier)
        self._baseline_diffs: deque[float] = deque(maxlen=max(5, int(baseline_window)))

    def reset(self) -> None:
        self._baseline_diffs.clear()

    def update_baseline(self, frame_diff: float) -> None:
        """Record a stationary inter-frame difference sample to track sensor/compression noise."""
        self._baseline_diffs.append(max(0.0, float(frame_diff)))

    @property
    def threshold(self) -> float:
        """Current adaptive motion threshold."""
        if not self._baseline_diffs:
            return self.min_abs_diff
        arr = np.asarray(self._baseline_diffs, dtype=np.float32)
        mean = float(np.mean(arr))
        std = float(np.std(arr))
        adaptive = mean + self.sigma_multiplier * max(std, 0.5)
        return max(self.min_abs_diff, adaptive)

    def is_motion_detected(self, frame_diff: float) -> bool:
        """Return True when frame_diff exceeds the stationary noise threshold."""
        return float(frame_diff) >= self.threshold


def measure_startup_delay_s(
    source: VideoSource,
    actuator: CarActuator,
    *,
    pulse_speed: float = 85.0,
    baseline_frames: int = 6,
    max_wait_s: float = 0.85,
    settle_frames: int = 4,
    min_delay_s: float = 0.12,
    max_delay_s: float = 0.75,
    stop_event: threading.Event | None = None,
    on_frame: Callable[[Frame, str], None] | None = None,
) -> float | None:
    """Measure real-car end-to-end loop delay via a single brief startup pulse.

    1. Stops the car and collects `baseline_frames` stationary frames to learn sensor noise.
    2. Fires one short forward pulse at `t_send` and watches for the first moving frame at `t_seen`.
    3. Immediately stops the car, lets it settle briefly, and returns clamped `(t_seen - t_send)` in seconds,
       or `None` if no motion was detected before `max_wait_s` or `stop_event` was triggered.
    """
    detector = MotionSpikeDetector(baseline_window=max(6, baseline_frames), min_abs_diff=3.0, sigma_multiplier=4.5)
    actuator.stop()
    prev_img: np.ndarray | None = None

    # 1. Stationary baseline
    for _ in range(max(2, int(baseline_frames))):
        if stop_event is not None and stop_event.is_set():
            actuator.stop()
            return None
        frame = source.read()
        if frame is None:
            actuator.stop()
            return None
        if prev_img is not None:
            detector.update_baseline(compute_frame_diff(prev_img, frame.image))
        prev_img = frame.image
        if on_frame is not None:
            on_frame(frame, "DELAY CHECK: BASELINE...")

    if prev_img is None:
        return None

    # 2. Single short forward pulse -> detect first moving frame
    t_send = time.perf_counter()
    measured_s: float | None = None
    try:
        actuator.send(ControlCommand(wheel=50.0, speed=max(20.0, min(100.0, float(pulse_speed)))))
        while (time.perf_counter() - t_send) < max_wait_s:
            if stop_event is not None and stop_event.is_set():
                return None
            frame = source.read()
            if frame is None:
                return None
            diff = compute_frame_diff(prev_img, frame.image)
            prev_img = frame.image
            if on_frame is not None:
                on_frame(frame, "DELAY CHECK: PULSE...")
            if detector.is_motion_detected(diff):
                raw_s = time.perf_counter() - t_send
                measured_s = max(min_delay_s, min(max_delay_s, raw_s))
                break
    finally:
        actuator.stop()

    # 3. Brief settle while stopped so autonomous control begins cleanly
    for _ in range(max(0, int(settle_frames))):
        if stop_event is not None and stop_event.is_set():
            break
        frame = source.read()
        if frame is None:
            break
        if on_frame is not None:
            label = f"DELAY MEASURED: {int(round(measured_s * 1000))}ms" if measured_s is not None else "DELAY: DEFAULT"
            on_frame(frame, label)

    return measured_s


def _fit_frame_to_panel(image: np.ndarray, width: int = PANEL_W, height: int = PANEL_H) -> np.ndarray:
    """Letterbox a BGR frame cleanly into (width, height) while preserving aspect ratio."""
    canvas = np.full((height, width, 3), (16, 18, 24), dtype=np.uint8)
    h, w = image.shape[:2]
    if h <= 0 or w <= 0:
        return canvas
    scale = min(width / float(w), height / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_w, new_h), interpolation=interp)
    x0 = (width - new_w) // 2
    y0 = (height - new_h) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def render_clock_panel(
    elapsed_s: float,
    frame_count: int,
    *,
    width: int = PANEL_W,
    height: int = PANEL_H,
    status_lines: list[str] | None = None,
    highlight_pulse: bool = False,
) -> np.ndarray:
    """Render a high-contrast millisecond clock panel readable through the car's FPV camera."""
    bg = (22, 34, 24) if highlight_pulse else (16, 18, 24)
    panel = np.full((height, width, 3), bg, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Wrapping 00.000 .. 99.999 keeps digits huge and unmistakable in low-res FPV video
    wrapped_s = elapsed_s % 100.0
    clock_text = f"{wrapped_s:06.3f}"

    cv2.putText(
        panel,
        "LIVE REFERENCE CLOCK (SS.mmm)",
        (24, 38),
        font,
        0.62,
        (160, 175, 195),
        1,
        cv2.LINE_AA,
    )

    # Huge primary millisecond digits
    scale = 3.15
    thickness = 7
    (tw, th), _ = cv2.getTextSize(clock_text, font, scale, thickness)
    tx = max(12, (width - tw) // 2)
    ty = 165
    cv2.putText(panel, clock_text, (tx, ty), font, scale, (245, 252, 255), thickness, cv2.LINE_AA)

    # 10 x 100ms high-contrast visual timing blocks (survives motion blur / defocus)
    active_tenth = int((elapsed_s * 10.0) % 10)
    bar_x0 = 28
    bar_y0 = 205
    bar_gap = 6
    block_w = (width - 2 * bar_x0 - 9 * bar_gap) // 10
    block_h = 44
    for idx in range(10):
        bx = bar_x0 + idx * (block_w + bar_gap)
        is_active = idx == active_tenth
        fill = (60, 230, 110) if is_active else (38, 44, 56)
        border = (210, 255, 220) if is_active else (70, 80, 96)
        cv2.rectangle(panel, (bx, bar_y0), (bx + block_w, bar_y0 + block_h), fill, -1)
        cv2.rectangle(panel, (bx, bar_y0), (bx + block_w, bar_y0 + block_h), border, 1)
        lbl = str(idx)
        (lw, lh), _ = cv2.getTextSize(lbl, font, 0.58, 2)
        txt_col = (12, 24, 16) if is_active else (145, 158, 178)
        cv2.putText(
            panel,
            lbl,
            (bx + (block_w - lw) // 2, bar_y0 + (block_h + lh) // 2),
            font,
            0.58,
            txt_col,
            2,
            cv2.LINE_AA,
        )

    # 10ms fine progress bar inside the current 100ms bucket
    sub_frac = (elapsed_s * 10.0) % 1.0
    sub_y = bar_y0 + block_h + 10
    total_bar_w = width - 2 * bar_x0
    cv2.rectangle(panel, (bar_x0, sub_y), (bar_x0 + total_bar_w, sub_y + 10), (38, 44, 56), -1)
    fill_w = max(2, int(round(total_bar_w * sub_frac)))
    cv2.rectangle(panel, (bar_x0, sub_y), (bar_x0 + fill_w, sub_y + 10), (70, 200, 255), -1)

    # Status lines & instructions
    lines = status_lines or [
        "1. Point the car camera at this clock on your screen.",
        "2. Press SPACE to freeze & save a PNG snapshot.",
        "3. Video Delay (ms) = (Left Clock - Right Clock) * 1000.",
    ]
    y_cursor = sub_y + 42
    for line in lines[:4]:
        cv2.putText(panel, line, (24, y_cursor), font, 0.50, (205, 216, 232), 1, cv2.LINE_AA)
        y_cursor += 26

    cv2.putText(
        panel,
        f"UI Frame #{frame_count}",
        (24, height - 16),
        font,
        0.48,
        (120, 134, 154),
        1,
        cv2.LINE_AA,
    )
    return panel


def _render_placeholder_panel(message: str, subtitle: str = "") -> np.ndarray:
    panel = np.full((PANEL_H, PANEL_W, 3), (20, 22, 30), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, _), _ = cv2.getTextSize(message, font, 0.72, 2)
    cv2.putText(panel, message, ((PANEL_W - tw) // 2, PANEL_H // 2 - 8), font, 0.72, (235, 240, 248), 2, cv2.LINE_AA)
    if subtitle:
        (sw, _), _ = cv2.getTextSize(subtitle, font, 0.50, 1)
        cv2.putText(
            panel, subtitle, ((PANEL_W - sw) // 2, PANEL_H // 2 + 26), font, 0.50, (150, 165, 185), 1, cv2.LINE_AA
        )
    return panel


def _compose_dashboard(
    left_panel: np.ndarray,
    right_panel: np.ndarray,
    *,
    header_text: str,
    footer_text: str,
    frozen: bool = False,
) -> np.ndarray:
    total_w = PANEL_W * 2
    total_h = TOP_BAR_H + PANEL_H + BOTTOM_BAR_H
    canvas = np.full((total_h, total_w, 3), (12, 14, 18), dtype=np.uint8)

    # Top header bar
    top_bg = (30, 88, 128) if frozen else (24, 28, 38)
    cv2.rectangle(canvas, (0, 0), (total_w, TOP_BAR_H), top_bg, -1)
    cv2.putText(
        canvas,
        header_text,
        (16, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        (240, 246, 255),
        1,
        cv2.LINE_AA,
    )

    # Panels + center divider
    canvas[TOP_BAR_H : TOP_BAR_H + PANEL_H, 0:PANEL_W] = left_panel
    canvas[TOP_BAR_H : TOP_BAR_H + PANEL_H, PANEL_W : total_w] = right_panel
    cv2.line(canvas, (PANEL_W, TOP_BAR_H), (PANEL_W, TOP_BAR_H + PANEL_H), (64, 72, 88), 2)

    # Bottom footer controls bar
    by = TOP_BAR_H + PANEL_H
    cv2.rectangle(canvas, (0, by), (total_w, total_h), (24, 28, 38), -1)
    cv2.putText(
        canvas,
        footer_text,
        (16, by + 29),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (195, 208, 224),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _open_rtsp(url: str, *, low_latency: bool, transport: str, backend: str) -> RtspVideoSource:
    source = RtspVideoSource(
        rtsp_url=url,
        read_timeout_s=0.012,
        low_latency=low_latency,
        rtsp_transport=transport,
        backend=backend,
    )
    source.open()
    return source


def run_delay_tool(
    *,
    rtsp_url: str,
    low_latency: bool = True,
    transport: str = "udp",
    backend: str = "ffmpeg_pipe",
    output_dir: Path = Path("recordings/delay_check"),
    motor_test: bool = False,
    protocol: CarProtocolConfig | None = None,
    pulse_speed: float = 55.0,
    pulse_max_s: float = 0.8,
) -> None:
    """Run the interactive delay measurement UI."""
    enable_high_dpi()
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)

    actuator: WifiCarActuator | None = None
    if motor_test:
        actuator = WifiCarActuator(protocol or CarProtocolConfig())
        actuator.connect()
        actuator.stop()

    source: RtspVideoSource | None = None
    connect_error: str = ""
    try:
        source = _open_rtsp(rtsp_url, low_latency=low_latency, transport=transport, backend=backend)
        print(
            f"Connected! backend={source.active_backend}, transport={source.active_transport}, "
            f"low_latency={low_latency}"
        )
    except Exception as exc:
        connect_error = str(exc)

    t_origin = time.perf_counter()
    ui_frame_idx = 0
    latest_rtsp_img: np.ndarray | None = None
    prev_rtsp_img: np.ndarray | None = None
    last_rtsp_arrival: float | None = None
    ema_stream_fps: float = 0.0
    reported_stream_end = False

    frozen = False
    frozen_canvas: np.ndarray | None = None
    last_saved_msg: str = ""

    # Motor end-to-end test state
    detector = MotionSpikeDetector()
    pulse_active = False
    pulse_start_t = 0.0
    measured_e2e_ms: list[float] = []
    last_e2e_status = "Ready: place car on textured track and press P to measure."
    last_frame_diff = 0.0

    try:
        while True:
            now = time.perf_counter()
            new_frame = None
            if source is not None and not frozen:
                new_frame = source.read()
                if new_frame is not None:
                    if last_rtsp_arrival is not None:
                        dt = max(now - last_rtsp_arrival, 1e-4)
                        inst_fps = min(120.0, 1.0 / dt)
                        ema_stream_fps = inst_fps if ema_stream_fps <= 0.0 else (0.85 * ema_stream_fps + 0.15 * inst_fps)
                    last_rtsp_arrival = now

                    if prev_rtsp_img is not None:
                        last_frame_diff = compute_frame_diff(prev_rtsp_img, new_frame.image)
                        if motor_test:
                            if pulse_active:
                                if detector.is_motion_detected(last_frame_diff):
                                    delay_ms = (now - pulse_start_t) * 1000.0
                                    if actuator is not None:
                                        actuator.stop()
                                    pulse_active = False
                                    measured_e2e_ms.append(delay_ms)
                                    avg_ms = sum(measured_e2e_ms) / len(measured_e2e_ms)
                                    last_e2e_status = (
                                        f"Last E2E: {delay_ms:.0f} ms | Avg ({len(measured_e2e_ms)}): "
                                        f"{avg_ms:.0f} ms (min {min(measured_e2e_ms):.0f} / max {max(measured_e2e_ms):.0f})"
                                    )
                                    print(
                                        f"[E2E Trial #{len(measured_e2e_ms)}] {delay_ms:.1f} ms "
                                        f"(diff={last_frame_diff:.2f} >= thresh={detector.threshold:.2f}) | "
                                        f"Avg={avg_ms:.1f} ms"
                                    )
                            else:
                                detector.update_baseline(last_frame_diff)

                    prev_rtsp_img = new_frame.image
                    latest_rtsp_img = new_frame.image

            # Safety timeout for motor pulse
            if motor_test and pulse_active and (now - pulse_start_t) >= pulse_max_s:
                if actuator is not None:
                    actuator.stop()
                pulse_active = False
                last_e2e_status = f"Timeout ({pulse_max_s:.1f}s): no motion seen (try higher --pulse-speed)."
                print(f"[E2E] {last_e2e_status}")

            if frozen and frozen_canvas is not None:
                display_img = frozen_canvas
            else:
                ui_frame_idx += 1
                elapsed_s = now - t_origin
                if motor_test:
                    status_lines = [
                        last_e2e_status,
                        f"Motion diff: {last_frame_diff:.2f}  |  Trigger thresh: {detector.threshold:.2f}",
                        f"Pulse speed: {pulse_speed:.0f}%  (Max {pulse_max_s:.1f}s, auto-stops on first motion)",
                        last_saved_msg or "Press P for pulse test, SPACE for E-Stop / Snapshot.",
                    ]
                else:
                    status_lines = [
                        "1. Aim the car camera directly at this clock.",
                        "2. Press SPACE to freeze both clocks & save PNG.",
                        "3. Video Delay = (Left Clock - Right Clock) x 1000 ms.",
                        last_saved_msg or "Press L to compare Low-Latency ON vs OFF live!",
                    ]

                left_panel = render_clock_panel(
                    elapsed_s,
                    ui_frame_idx,
                    status_lines=status_lines,
                    highlight_pulse=pulse_active,
                )

                if latest_rtsp_img is not None:
                    right_panel = _fit_frame_to_panel(latest_rtsp_img)
                    if source is not None and not source.is_alive:
                        if not reported_stream_end:
                            err_txt = source.last_error
                            print(f"[RTSP] Stream ended! {err_txt or '(no stderr)'}")
                            reported_stream_end = True
                        cv2.rectangle(right_panel, (0, 0), (PANEL_W, 44), (35, 35, 190), -1)
                        cv2.putText(
                            right_panel,
                            "STREAM ENDED - Press B (OpenCV) or T (UDP/TCP)",
                            (14, 28),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.52,
                            (255, 255, 255),
                            1,
                            cv2.LINE_AA,
                        )
                    elif last_rtsp_arrival is not None and (now - last_rtsp_arrival) > 1.5:
                        cv2.rectangle(right_panel, (0, 0), (PANEL_W, 40), (20, 110, 180), -1)
                        cv2.putText(
                            right_panel,
                            f"STALLED ({now - last_rtsp_arrival:.1f}s) - Press B (OpenCV) or T (UDP/TCP)",
                            (14, 26),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.50,
                            (255, 255, 255),
                            1,
                            cv2.LINE_AA,
                        )
                elif connect_error:
                    right_panel = _render_placeholder_panel("RTSP CONNECTION FAILED", connect_error[:62])
                elif source is not None and not source.is_alive:
                    if not reported_stream_end:
                        err_txt = source.last_error
                        print(f"[RTSP] Stream exited before first frame! {err_txt or '(no stderr)'}")
                        reported_stream_end = True
                    right_panel = _render_placeholder_panel(
                        "STREAM ENDED BEFORE FIRST FRAME",
                        "Press B (OpenCV) or T (UDP/TCP)",
                    )
                else:
                    right_panel = _render_placeholder_panel("WAITING FOR RTSP FRAMES...", rtsp_url)

                ll_tag = "LOW-LATENCY" if low_latency else "DEFAULT"
                active_bk = source.active_backend.upper() if source is not None else backend.upper()
                active_tr = source.active_transport.upper() if source is not None else transport.upper()
                dropped = source.frames_dropped if source is not None else 0
                header = (
                    f"{active_bk} | {ll_tag} [{active_tr}] | "
                    f"FPS: {ema_stream_fps:4.1f} | Dropped: {dropped} | {rtsp_url}"
                )
                footer = (
                    "[P] Pulse E2E | [SPACE] E-Stop/Freeze | [B] FFmpeg/OpenCV | [L] Low-Lat | [T] UDP/TCP | [Q] Quit"
                    if motor_test
                    else "[SPACE] Freeze & Save PNG | [B] FFmpeg/OpenCV | [L] Low-Lat | [T] UDP/TCP | [Q/Esc] Quit"
                )
                display_img = _compose_dashboard(
                    left_panel,
                    right_panel,
                    header_text=header,
                    footer_text=footer,
                    frozen=False,
                )

            cv2.imshow(WINDOW_NAME, display_img)
            key = cv2.waitKey(1 if not frozen else 25) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break

            if key == ord(" "):
                if pulse_active:
                    if actuator is not None:
                        actuator.stop()
                    pulse_active = False
                    last_e2e_status = "EMERGENCY STOP triggered."
                elif frozen:
                    frozen = False
                    frozen_canvas = None
                else:
                    # Freeze exact snapshot and save to disk for easy millisecond subtraction
                    output_dir.mkdir(parents=True, exist_ok=True)
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    snap_path = output_dir / f"delay_{stamp}.png"
                    frozen_header = (
                        f"FROZEN SNAPSHOT - Subtract: Left Clock - Right Clock = Delay (ms) | "
                        f"Saved: {snap_path.name} | SPACE=Resume"
                    )
                    # Re-banner the exact frozen frame so user sees confirmation clearly
                    frozen_canvas = display_img.copy()
                    cv2.rectangle(frozen_canvas, (0, 0), (PANEL_W * 2, TOP_BAR_H), (30, 88, 128), -1)
                    cv2.putText(
                        frozen_canvas,
                        frozen_header,
                        (16, 27),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.50,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.imwrite(str(snap_path), frozen_canvas)
                    last_saved_msg = f"Saved snapshot: {snap_path}"
                    print(f"Saved frozen delay snapshot -> {snap_path}")
                    frozen = True

            elif key in (ord("p"), ord("P")) and motor_test and not frozen and not pulse_active:
                if actuator is not None and latest_rtsp_img is not None:
                    pulse_start_t = time.perf_counter()
                    pulse_active = True
                    actuator.send(ControlCommand(wheel=50.0, speed=pulse_speed))
                    last_e2e_status = f"PULSE SENT ({pulse_speed:.0f}%) - waiting for first visual motion..."

            elif key in (ord("l"), ord("L"), ord("t"), ord("T"), ord("b"), ord("B")):
                if pulse_active and actuator is not None:
                    actuator.stop()
                    pulse_active = False
                frozen = False
                frozen_canvas = None
                if key in (ord("l"), ord("L")):
                    low_latency = not low_latency
                elif key in (ord("t"), ord("T")):
                    transport = "tcp" if transport == "udp" else "udp"
                else:
                    backend = "opencv" if backend == "ffmpeg_pipe" else "ffmpeg_pipe"

                if source is not None:
                    source.close()
                    source = None
                latest_rtsp_img = None
                prev_rtsp_img = None
                last_rtsp_arrival = None
                ema_stream_fps = 0.0
                reported_stream_end = False
                detector.reset()
                connect_error = ""
                print(f"Reconnecting RTSP (backend={backend}, low_latency={low_latency}, transport={transport})...")
                try:
                    source = _open_rtsp(rtsp_url, low_latency=low_latency, transport=transport, backend=backend)
                    print(
                        f"Connected! backend={source.active_backend}, active_transport={source.active_transport}"
                    )
                except Exception as exc:
                    connect_error = str(exc)
                    print(f"RTSP reconnect failed: {exc}")
    finally:
        if actuator is not None:
            actuator.close()
        if source is not None:
            source.close()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure RTSP video delay (visual ms clock) or full UDP->motion->RTSP end-to-end delay."
    )
    parser.add_argument("--config", default="configs/car_calibration.yaml", help="Path to YAML car calibration file.")
    parser.add_argument("--ip", default=None, help="Override RC car WiFi IP address.")
    parser.add_argument("--rtsp", default=None, help="Override RTSP stream URL.")
    parser.add_argument(
        "--transport",
        choices=VALID_RTSP_TRANSPORTS,
        default="udp",
        help="Preferred RTSP transport protocol (default: udp, auto-falls back to tcp).",
    )
    parser.add_argument(
        "--backend",
        choices=VALID_RTSP_BACKENDS,
        default="ffmpeg_pipe" if shutil.which("ffmpeg") else "opencv",
        help="RTSP decode backend: ffmpeg_pipe (single-thread low-delay) or opencv (press B to toggle live).",
    )
    parser.add_argument(
        "--no-low-latency",
        action="store_true",
        help="Start with default FFmpeg buffering (press L in window to toggle live).",
    )
    parser.add_argument(
        "--output",
        default="recordings/delay_check",
        help="Directory to save frozen delay snapshots (default: recordings/delay_check).",
    )
    parser.add_argument(
        "--motor-test",
        action="store_true",
        help="Enable safe pulse-and-detect end-to-end (UDP -> motor -> RTSP) delay measurement (press P).",
    )
    parser.add_argument(
        "--pulse-speed",
        type=float,
        default=55.0,
        help="Forward speed %% used during --motor-test pulses (default: 55).",
    )
    parser.add_argument(
        "--pulse-max-s",
        type=float,
        default=0.8,
        help="Safety auto-stop timeout in seconds for --motor-test pulses (default: 0.8).",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config)
    cal = load_car_calibration(cfg_path) if cfg_path.exists() else CarCalibration(protocol=CarProtocolConfig())
    proto = cal.protocol
    car_ip = args.ip or proto.car_ip
    rtsp_url = args.rtsp or (f"rtsp://{car_ip}/live/ch00_1" if args.ip else proto.rtsp_url)
    proto = replace(proto, car_ip=car_ip, rtsp_url=rtsp_url)

    run_delay_tool(
        rtsp_url=rtsp_url,
        low_latency=not args.no_low_latency,
        transport=args.transport,
        backend=args.backend,
        output_dir=Path(args.output),
        motor_test=args.motor_test,
        protocol=proto,
        pulse_speed=args.pulse_speed,
        pulse_max_s=args.pulse_max_s,
    )


if __name__ == "__main__":
    main()
