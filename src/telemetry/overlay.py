"""Real-time resolution-adaptive visual overlay renderer (FR-OVL-01)."""

from __future__ import annotations

import cv2
import numpy as np

from src.core.models import WHEEL_CENTER, ControlCommand, Frame, LaneState


def _blend_rect(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color_bgr: tuple[int, int, int],
    alpha: float = 0.65,
) -> None:
    """Blend a filled rectangle onto img in-place using ROI-only weighting (fast even at 1080p)."""
    h, w = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    overlay = np.empty_like(roi)
    overlay[:] = color_bgr
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)


def _steer_label(wheel: float) -> str:
    if abs(wheel - WHEEL_CENTER) < 1.5:
        return "CENTER"
    return "RIGHT" if wheel > WHEEL_CENTER else "LEFT"


class OverlayRenderer:
    """Draws detected yellow lane centerline, Wheel %, Speed %, FPS, and frame status."""

    def __init__(
        self,
        centerline_bgr: tuple[int, int, int] = (0, 255, 255),  # Bright yellow
        border_bgr: tuple[int, int, int] = (255, 220, 40),  # Bright cyan
    ) -> None:
        self.centerline_bgr = centerline_bgr
        self.border_bgr = border_bgr

    @staticmethod
    def _draw_outlined_polyline(
        canvas: np.ndarray,
        points: list[tuple[int, int]],
        color_bgr: tuple[int, int, int],
        scale: float,
        base_thickness: float = 3.0,
    ) -> None:
        if not points:
            return
        pts = np.asarray(points, dtype=np.int32).reshape((-1, 1, 2))
        if len(pts) >= 2:
            cv2.polylines(
                canvas,
                [pts],
                isClosed=False,
                color=(18, 18, 18),
                thickness=max(3, int(round((base_thickness + 2.5) * scale))),
                lineType=cv2.LINE_AA,
            )
            cv2.polylines(
                canvas,
                [pts],
                isClosed=False,
                color=color_bgr,
                thickness=max(2, int(round(base_thickness * scale))),
                lineType=cv2.LINE_AA,
            )
        else:
            pt = (int(pts[0, 0, 0]), int(pts[0, 0, 1]))
            cv2.circle(canvas, pt, max(4, int(round((base_thickness + 2.5) * scale))), (18, 18, 18), -1, cv2.LINE_AA)
            cv2.circle(canvas, pt, max(2, int(round((base_thickness + 0.5) * scale))), color_bgr, -1, cv2.LINE_AA)

    def render(
        self,
        frame: Frame,
        lane_state: LaneState,
        command: ControlCommand,
        *,
        measured_fps: float | None = None,
        mode: str | None = None,
        lap: int | None = None,
        elapsed_time: float | None = None,
    ) -> np.ndarray:
        """Return a new annotated BGR image without mutating frame.image."""
        canvas = frame.image.copy()
        h, w = canvas.shape[:2]
        s = max(0.75, h / 360.0)  # Resolution scale factor (1.0 at 360p, 3.0 at 1080p)

        # 1. Draw detected solid left/right borders (cyan) and dashed centerline (yellow)
        if lane_state.is_valid:
            if lane_state.left_border_points:
                self._draw_outlined_polyline(canvas, lane_state.left_border_points, self.border_bgr, s, base_thickness=2.2)
            if lane_state.right_border_points:
                self._draw_outlined_polyline(canvas, lane_state.right_border_points, self.border_bgr, s, base_thickness=2.2)
            if lane_state.centerline_points:
                self._draw_outlined_polyline(canvas, lane_state.centerline_points, self.centerline_bgr, s, base_thickness=3.2)

        # 2. Unified top HUD panel (placed over sky/ceiling so the lower road area stays 100% unobstructed)
        pad = int(round(8 * s))
        row1_h = int(round(26 * s))
        bar_h = max(8, int(round(11 * s)))
        hud_h = int(round(78 * s))
        _blend_rect(canvas, 0, 0, w, hud_h, (18, 18, 22), alpha=0.70)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_sm = 0.46 * s
        thick = max(1, int(round(1.1 * s)))

        if lane_state.is_valid:
            badge_text = f"FRAME: OK ({lane_state.confidence:.2f})"
            badge_col = (80, 235, 120)
        else:
            reason = lane_state.rejection_reason or "invalid"
            badge_text = f"FRAME: REJECTED ({reason})"
            badge_col = (70, 80, 255)

        text_y = int(round(19 * s))
        cv2.putText(canvas, badge_text, (pad, text_y), font, font_sm, badge_col, thick, cv2.LINE_AA)

        fps_val = frame.fps if measured_fps is None else measured_fps
        meta_parts = [f"FPS: {fps_val:4.1f}", f"F#{frame.frame_id}"]
        if mode:
            meta_parts.insert(0, mode)
        if lap is not None:
            meta_parts.append(f"Lap: {lap}")
        if elapsed_time is not None:
            meta_parts.append(f"{elapsed_time:5.1f}s")
        meta_str = " | ".join(meta_parts)
        (mw, _), _ = cv2.getTextSize(meta_str, font, font_sm, thick)
        cv2.putText(canvas, meta_str, (max(pad, w - mw - pad), text_y), font, font_sm, (235, 235, 235), thick, cv2.LINE_AA)

        # Subtle horizontal divider between status row and control gauges
        cv2.line(canvas, (pad, row1_h), (w - pad, row1_h), (70, 70, 78), max(1, int(round(s))))

        # 3. Wheel % gauge (left 60%) + Speed % bar (right 40%) inside top HUD
        split_x = int(round(w * 0.60))
        label_y = row1_h + int(round(19 * s))
        bar_y1 = hud_h - pad - bar_h
        bar_y2 = hud_h - pad

        # --- Wheel Gauge ---
        w_x1 = pad
        w_x2 = split_x - pad * 2
        wheel_lbl = f"WHEEL: {command.wheel:5.1f}% ({_steer_label(command.wheel)})"
        cv2.putText(canvas, wheel_lbl, (w_x1, label_y), font, font_sm, (245, 245, 245), thick, cv2.LINE_AA)

        cv2.rectangle(canvas, (w_x1, bar_y1), (w_x2, bar_y2), (65, 65, 72), thickness=-1)
        center_x = (w_x1 + w_x2) // 2
        marker_x = int(round(w_x1 + (command.wheel / 100.0) * (w_x2 - w_x1)))
        fill_l, fill_r = sorted((center_x, marker_x))
        if fill_r > fill_l:
            cv2.rectangle(canvas, (fill_l, bar_y1), (fill_r, bar_y2), (0, 215, 255), thickness=-1)
        # Center 50% tick and marker handle
        cv2.line(canvas, (center_x, bar_y1 - int(round(3 * s))), (center_x, bar_y2 + int(round(3 * s))), (210, 210, 210), max(1, int(round(1.5 * s))))
        cv2.circle(canvas, (marker_x, (bar_y1 + bar_y2) // 2), max(4, int(round(6 * s))), (0, 255, 255), -1, cv2.LINE_AA)
        cv2.rectangle(canvas, (w_x1, bar_y1), (w_x2, bar_y2), (140, 140, 150), thickness=max(1, int(round(s))))

        # --- Speed Bar ---
        s_x1 = split_x
        s_x2 = w - pad
        speed_lbl = f"SPEED: {command.speed:5.1f}%"
        cv2.putText(canvas, speed_lbl, (s_x1, label_y), font, font_sm, (245, 245, 245), thick, cv2.LINE_AA)

        cv2.rectangle(canvas, (s_x1, bar_y1), (s_x2, bar_y2), (65, 65, 72), thickness=-1)
        fill_x = int(round(s_x1 + (command.speed / 100.0) * (s_x2 - s_x1)))
        if command.speed < 50.0:
            speed_col = (80, 220, 100)
        elif command.speed < 80.0:
            speed_col = (40, 200, 245)
        else:
            speed_col = (60, 100, 250)
        if fill_x > s_x1:
            cv2.rectangle(canvas, (s_x1, bar_y1), (fill_x, bar_y2), speed_col, thickness=-1)
        cv2.rectangle(canvas, (s_x1, bar_y1), (s_x2, bar_y2), (140, 140, 150), thickness=max(1, int(round(s))))

        return canvas
