"""Real-time resolution-adaptive racing-game HUD & perception visual overlay renderer (FR-OVL-01)."""

from __future__ import annotations

import math
import re
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.core.models import WHEEL_CENTER, ControlCommand, Frame, LaneState

_DEFAULT_CONTROLLER_YAML = Path("configs/controller.yaml")
_DEFAULT_SAFETY_MARGIN_RATIO = 0.38


def _load_default_safety_margin_ratio() -> float:
    """Read border_guard_start from configs/controller.yaml without importing src.autonomy."""
    try:
        if _DEFAULT_CONTROLLER_YAML.exists():
            with _DEFAULT_CONTROLLER_YAML.open("r", encoding="utf-8") as fh:
                data = yaml.safe_load(fh) or {}
            if isinstance(data, dict) and "border_guard_start" in data:
                return float(data["border_guard_start"])
    except Exception:
        pass
    return _DEFAULT_SAFETY_MARGIN_RATIO

try:
    from PIL import Image, ImageDraw, ImageFont, features as _pil_features

    _HAS_PIL = True
    _HAS_RAQM = bool(_pil_features.check("raqm"))
except Exception:  # pragma: no cover - optional fallback when Pillow is absent
    _HAS_PIL = False
    _HAS_RAQM = False

_HEBREW_RE = re.compile(r"[\u0590-\u05FF]")
_FONT_CANDIDATES = (
    Path("C:/Windows/Fonts/segoeuib.ttf"),
    Path("C:/Windows/Fonts/arialbd.ttf"),
    Path("C:/Windows/Fonts/tahomabd.ttf"),
    Path("C:/Windows/Fonts/segoeui.ttf"),
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
)
_RESOLVED_FONT_PATH: Path | None = next((p for p in _FONT_CANDIDATES if p.exists()), None)


def _to_visual_text(text: str) -> str:
    """Convert logical Hebrew strings to visual LTR order when Pillow lacks libraqm."""
    if _HAS_RAQM or not _HEBREW_RE.search(text):
        return text
    # Split into runs: Hebrew runs (reversed), digit/latin runs (kept LTR), and separators.
    # For predominantly Hebrew car names (e.g. "אביה_ישן", "בניה_2"), order tokens right-to-left
    # while keeping numeric/Latin tokens internally left-to-right.
    tokens = re.findall(r"[\u0590-\u05FF]+|[A-Za-z0-9]+|[^\u0590-\u05FFA-Za-z0-9]+", text)
    visual_parts: list[str] = []
    for tok in reversed(tokens):
        if _HEBREW_RE.search(tok):
            visual_parts.append(tok[::-1])
        else:
            visual_parts.append(tok)
    return "".join(visual_parts)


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


def _draw_dashed_line(
    canvas: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color_bgr: tuple[int, int, int],
    thickness: int,
    dash_len: float,
    gap_len: float,
) -> None:
    """Draw an anti-aliased dashed line segment between two points."""
    x1, y1 = pt1
    x2, y2 = pt2
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 1.0:
        return
    dx = (x2 - x1) / dist
    dy = (y2 - y1) / dist
    step = max(2.0, dash_len + gap_len)
    pos = 0.0
    while pos < dist:
        end_pos = min(dist, pos + dash_len)
        a = (int(round(x1 + dx * pos)), int(round(y1 + dy * pos)))
        b = (int(round(x1 + dx * end_pos)), int(round(y1 + dy * end_pos)))
        cv2.line(canvas, a, b, color_bgr, thickness, cv2.LINE_AA)
        pos += step


def _draw_dashed_polyline(
    canvas: np.ndarray,
    points: list[tuple[int, int]],
    color_bgr: tuple[int, int, int],
    thickness: int,
    dash_len: float,
    gap_len: float,
) -> None:
    for i in range(len(points) - 1):
        _draw_dashed_line(canvas, points[i], points[i + 1], color_bgr, thickness, dash_len, gap_len)


def _steer_label(wheel: float) -> str:
    if abs(wheel - WHEEL_CENTER) < 1.5:
        return "CENTER"
    return "RIGHT" if wheel > WHEEL_CENTER else "LEFT"


def _compact_mode_label(mode: str) -> str:
    """Shorten verbose mode tags for clean racing-HUD chips."""
    out = mode.replace("AUTONOMOUS", "AUTO").replace("RECORDING", "REC")
    return out.replace(":", " / ")


class OverlayRenderer:
    """Draws racing-game telemetry HUD, translucent lane & safety margins, midline, and Pure Pursuit target."""

    def __init__(
        self,
        centerline_bgr: tuple[int, int, int] = (0, 255, 255),  # Bright yellow
        border_bgr: tuple[int, int, int] = (255, 220, 40),  # Bright cyan
        safety_margin_ratio: float | None = None,
    ) -> None:
        self.centerline_bgr = centerline_bgr
        self.border_bgr = border_bgr
        if safety_margin_ratio is None:
            safety_margin_ratio = _load_default_safety_margin_ratio()
        self.safety_margin_ratio = max(0.15, min(0.85, float(safety_margin_ratio)))
        self._font_cache: dict[int, object] = {}
        self._unicode_bitmap_cache: dict[tuple[str, int, tuple[int, int, int]], tuple[np.ndarray, np.ndarray]] = {}

    def _get_pil_font(self, size_px: int):
        if not _HAS_PIL or _RESOLVED_FONT_PATH is None:
            return None
        sz = max(10, int(size_px))
        cached = self._font_cache.get(sz)
        if cached is not None:
            return cached
        try:
            font = ImageFont.truetype(str(_RESOLVED_FONT_PATH), sz)
            self._font_cache[sz] = font
            return font
        except Exception:
            return None

    def _measure_and_blit_text(
        self,
        canvas: np.ndarray,
        text: str,
        x: int,
        baseline_y: int,
        font_scale: float,
        color_bgr: tuple[int, int, int],
        thickness: int,
        *,
        draw: bool = True,
    ) -> int:
        """Draw ASCII via OpenCV or Unicode (e.g. Hebrew car names) via cached Pillow bitmaps; return width."""
        if not text:
            return 0
        if text.isascii() or not _HAS_PIL or _RESOLVED_FONT_PATH is None:
            safe_txt = text if text.isascii() else text.encode("ascii", errors="replace").decode("ascii")
            (tw, _), _ = cv2.getTextSize(safe_txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            if draw:
                cv2.putText(
                    canvas,
                    safe_txt,
                    (x, baseline_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale,
                    color_bgr,
                    thickness,
                    cv2.LINE_AA,
                )
            return int(tw)

        size_px = max(11, int(round(font_scale * 28.0)))
        cache_key = (text, size_px, color_bgr)
        cached = self._unicode_bitmap_cache.get(cache_key)
        if cached is None:
            pil_font = self._get_pil_font(size_px)
            if pil_font is None:
                return self._measure_and_blit_text(
                    canvas, text.encode("ascii", errors="replace").decode("ascii"), x, baseline_y, font_scale, color_bgr, thickness, draw=draw
                )
            vis_text = _to_visual_text(text)
            dummy = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
            ddraw = ImageDraw.Draw(dummy)
            bbox = ddraw.textbbox((0, 0), vis_text, font=pil_font)
            tw = max(1, int(bbox[2] - bbox[0]) + 4)
            th = max(1, int(bbox[3] - bbox[1]) + 4)
            img_rgba = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
            idraw = ImageDraw.Draw(img_rgba)
            r, g, b = color_bgr[2], color_bgr[1], color_bgr[0]
            idraw.text((-bbox[0] + 2, -bbox[1] + 2), vis_text, font=pil_font, fill=(r, g, b, 255))
            arr = np.asarray(img_rgba, dtype=np.uint8)
            bgr = arr[:, :, [2, 1, 0]].copy()
            alpha = (arr[:, :, 3:4].astype(np.float32)) / 255.0
            if len(self._unicode_bitmap_cache) > 64:
                self._unicode_bitmap_cache.clear()
            cached = (bgr, alpha)
            self._unicode_bitmap_cache[cache_key] = cached

        bgr, alpha = cached
        bh, bw = bgr.shape[:2]
        if draw:
            h, w = canvas.shape[:2]
            top = baseline_y - int(round(bh * 0.80))
            left = x
            src_y1 = max(0, -top)
            src_x1 = max(0, -left)
            dst_y1 = max(0, top)
            dst_x1 = max(0, left)
            dst_y2 = min(h, top + bh)
            dst_x2 = min(w, left + bw)
            if dst_y2 > dst_y1 and dst_x2 > dst_x1:
                sh = dst_y2 - dst_y1
                sw = dst_x2 - dst_x1
                roi = canvas[dst_y1:dst_y2, dst_x1:dst_x2]
                sub_bgr = bgr[src_y1 : src_y1 + sh, src_x1 : src_x1 + sw]
                sub_a = alpha[src_y1 : src_y1 + sh, src_x1 : src_x1 + sw]
                blended = sub_bgr.astype(np.float32) * sub_a + roi.astype(np.float32) * (1.0 - sub_a)
                canvas[dst_y1:dst_y2, dst_x1:dst_x2] = np.clip(blended, 0, 255).astype(np.uint8)
        return int(bw)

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
                color=(16, 18, 22),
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
            cv2.circle(canvas, pt, max(4, int(round((base_thickness + 2.5) * scale))), (16, 18, 22), -1, cv2.LINE_AA)
            cv2.circle(canvas, pt, max(2, int(round((base_thickness + 0.5) * scale))), color_bgr, -1, cv2.LINE_AA)

    def _draw_lane_and_safety_zones(
        self,
        canvas: np.ndarray,
        lane_state: LaneState,
        scale: float,
        margin_ratio: float,
    ) -> None:
        """Fill translucent detected lane corridor + wide left/right border-guard safety shoulders."""
        center_pts = lane_state.centerline_points
        left_edges = lane_state.lane_left_edge_points
        right_edges = lane_state.lane_right_edge_points

        if len(center_pts) < 2:
            return
        if len(left_edges) != len(center_pts) or len(right_edges) != len(center_pts):
            # Fallback if a custom perception only populated equal-length left/right borders
            if (
                len(lane_state.left_border_points) == len(center_pts)
                and len(lane_state.right_border_points) == len(center_pts)
            ):
                left_edges = lane_state.left_border_points
                right_edges = lane_state.right_border_points
            else:
                return

        safe_left: list[tuple[int, int]] = []
        safe_right: list[tuple[int, int]] = []
        for (cx, cy), (lx, ly), (rx, ry) in zip(center_pts, left_edges, right_edges):
            slx = int(round(cx + margin_ratio * (lx - cx)))
            sly = int(round(cy + margin_ratio * (ly - cy)))
            srx = int(round(cx + margin_ratio * (rx - cx)))
            sry = int(round(cy + margin_ratio * (ry - cy)))
            safe_left.append((slx, sly))
            safe_right.append((srx, sry))

        all_pts = left_edges + right_edges
        h, w = canvas.shape[:2]
        y_min = max(0, min(p[1] for p in all_pts) - 2)
        y_max = min(h, max(p[1] for p in all_pts) + 2)
        x_min = max(0, min(p[0] for p in all_pts) - 2)
        x_max = min(w, max(p[0] for p in all_pts) + 2)
        if y_max <= y_min or x_max <= x_min:
            return

        roi = canvas[y_min:y_max, x_min:x_max]
        rh, rw = roi.shape[:2]

        def _shift(pts: list[tuple[int, int]]) -> np.ndarray:
            return np.array([(p[0] - x_min, p[1] - y_min) for p in pts], dtype=np.int32)

        # 1. Build combined tinted overlay buffer on cropped road ROI (fast C++ cv2.addWeighted)
        lat = float(lane_state.lateral_offset)
        left_alert = lat < -margin_ratio
        right_alert = lat > margin_ratio

        safe_poly = _shift(safe_left + list(reversed(safe_right)))
        left_shoulder_poly = _shift(left_edges + list(reversed(safe_left)))
        right_shoulder_poly = _shift(safe_right + list(reversed(right_edges)))

        tinted = roi.copy()
        cv2.fillPoly(tinted, [safe_poly], (150, 225, 50))
        cv2.fillPoly(tinted, [left_shoulder_poly], (40, 75, 255) if left_alert else (20, 145, 255))
        cv2.fillPoly(tinted, [right_shoulder_poly], (40, 75, 255) if right_alert else (20, 145, 255))
        cv2.addWeighted(tinted, 0.24, roi, 0.76, 0.0, dst=roi)
        if left_alert or right_alert:
            alert_layer = roi.copy()
            if left_alert:
                cv2.fillPoly(alert_layer, [left_shoulder_poly], (40, 75, 255))
            if right_alert:
                cv2.fillPoly(alert_layer, [right_shoulder_poly], (40, 75, 255))
            cv2.addWeighted(alert_layer, 0.18, roi, 0.82, 0.0, dst=roi)

        # 3. Subtle dashed inner safety-boundary lines
        dash_t = max(1, int(round(1.3 * scale)))
        _draw_dashed_polyline(
            canvas,
            safe_left,
            (75, 110, 255) if left_alert else (60, 190, 255),
            dash_t,
            dash_len=7.0 * scale,
            gap_len=5.0 * scale,
        )
        _draw_dashed_polyline(
            canvas,
            safe_right,
            (75, 110, 255) if right_alert else (60, 190, 255),
            dash_t,
            dash_len=7.0 * scale,
            gap_len=5.0 * scale,
        )

    @staticmethod
    def _resolve_lookahead_point(lane_state: LaneState) -> tuple[int, int] | None:
        if lane_state.lookahead_point is not None:
            return lane_state.lookahead_point
        pts = lane_state.centerline_points
        if len(pts) < 2:
            return None
        # Fallback interpolation (~65% from bottom toward horizon along centerline)
        idx = int(round((len(pts) - 1) * 0.65))
        return pts[max(0, min(len(pts) - 1, idx))]

    def _draw_midline_and_vector(
        self,
        canvas: np.ndarray,
        lane_state: LaneState,
        scale: float,
        hud_h: int,
    ) -> tuple[int, int, float] | None:
        """Draw straight-ahead midline, lookahead row guide, steering vector & angle arc; return (tx, ty, angle_deg)."""
        h, w = canvas.shape[:2]
        cx = w // 2
        nose_pt = (cx, h - 1)
        target_pt = self._resolve_lookahead_point(lane_state)

        # Vertical straight-ahead car center reference line ("midline")
        top_y = max(hud_h + int(round(8 * scale)), int(round(h * 0.56)))
        if target_pt is not None:
            top_y = max(hud_h + int(round(8 * scale)), min(top_y, target_pt[1] - int(round(12 * scale))))

        _draw_dashed_line(
            canvas,
            (cx, h - int(round(10 * scale))),
            (cx, top_y),
            (225, 235, 245),
            max(1, int(round(1.3 * scale))),
            dash_len=6.0 * scale,
            gap_len=5.0 * scale,
        )

        # Small crisp car-nose reference chevron at bottom-center
        ch_w = int(round(7 * scale))
        ch_h = int(round(7 * scale))
        nose_tri = np.array(
            [(cx, h - 2 - ch_h), (cx - ch_w, h - 2), (cx + ch_w, h - 2)],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(canvas, nose_tri, (240, 248, 255), cv2.LINE_AA)
        cv2.polylines(canvas, [nose_tri], True, (20, 22, 28), max(1, int(round(scale))), cv2.LINE_AA)

        if target_pt is None:
            return None

        tx, ty = int(target_pt[0]), int(target_pt[1])
        tx = max(4, min(w - 5, tx))
        ty = max(hud_h + 6, min(h - 6, ty))

        # Horizontal dashed lookahead row guide across the road width at y = ty
        row_l = max(12, cx - int(round(w * 0.28)))
        row_r = min(w - 12, cx + int(round(w * 0.28)))
        if lane_state.lane_left_edge_points and lane_state.lane_right_edge_points:
            nearest_l = min(lane_state.lane_left_edge_points, key=lambda p: abs(p[1] - ty))
            nearest_r = min(lane_state.lane_right_edge_points, key=lambda p: abs(p[1] - ty))
            row_l = max(8, nearest_l[0])
            row_r = min(w - 8, nearest_r[0])
        _draw_dashed_line(
            canvas,
            (row_l, ty),
            (row_r, ty),
            (195, 130, 255),
            max(1, int(round(1.1 * scale))),
            dash_len=5.0 * scale,
            gap_len=5.0 * scale,
        )

        # Steering angle vector from car nose to fixed lookahead target point
        vec_col = (120, 95, 255)  # Electric coral-magenta
        cv2.line(canvas, nose_pt, (tx, ty), (18, 18, 24), max(3, int(round(4.0 * scale))), cv2.LINE_AA)
        cv2.line(canvas, nose_pt, (tx, ty), vec_col, max(2, int(round(2.0 * scale))), cv2.LINE_AA)

        # Angle arc between straight-ahead midline (-90 deg) and target vector
        dx = float(tx - cx)
        dy = float((h - 1) - ty)
        angle_deg = math.degrees(math.atan2(dx, max(1.0, dy)))
        arc_r = int(round(36 * scale))
        if abs(angle_deg) >= 1.2 and dy > arc_r * 0.8:
            start_a = -90.0
            end_a = -90.0 + angle_deg
            a1, a2 = sorted((start_a, end_a))
            cv2.ellipse(
                canvas,
                nose_pt,
                (arc_r, arc_r),
                0.0,
                a1,
                a2,
                (140, 230, 255),
                max(1, int(round(1.8 * scale))),
                cv2.LINE_AA,
            )

        return tx, ty, angle_deg

    @staticmethod
    def _draw_lookahead_reticle(
        canvas: np.ndarray,
        tx: int,
        ty: int,
        angle_deg: float,
        scale: float,
        hud_h: int,
    ) -> None:
        """Draw crisp racing crosshair reticle and angle pill on top of the yellow centerline."""
        h, w = canvas.shape[:2]
        vec_col = (120, 95, 255)  # Electric coral-magenta

        # Target reticle (racing crosshair) at fixed lookahead point
        r_outer = max(6, int(round(8.5 * scale)))
        r_inner = max(3, int(round(3.2 * scale)))
        tick_out = r_outer + max(3, int(round(4.5 * scale)))
        tick_in = max(2, r_outer - int(round(2.0 * scale)))

        cv2.circle(canvas, (tx, ty), r_outer + max(1, int(round(1.5 * scale))), (16, 18, 24), -1, cv2.LINE_AA)
        cv2.circle(canvas, (tx, ty), r_outer, vec_col, max(2, int(round(2.0 * scale))), cv2.LINE_AA)
        for ox, oy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            cv2.line(
                canvas,
                (tx + ox * tick_in, ty + oy * tick_in),
                (tx + ox * tick_out, ty + oy * tick_out),
                (255, 255, 255),
                max(1, int(round(1.4 * scale))),
                cv2.LINE_AA,
            )
        cv2.circle(canvas, (tx, ty), r_inner, (255, 255, 255), -1, cv2.LINE_AA)

        # Compact angle tag pill near target point
        sign = "+" if angle_deg > 0.05 else ""
        ang_txt = f"{sign}{angle_deg:.1f} deg"
        font_ang = 0.37 * scale
        th_ang = max(1, int(round(1.0 * scale)))
        (aw, ah), _ = cv2.getTextSize(ang_txt, cv2.FONT_HERSHEY_SIMPLEX, font_ang, th_ang)
        tag_pad_x = int(round(5 * scale))
        tag_pad_y = int(round(3 * scale))
        tag_x1 = tx + r_outer + int(round(8 * scale))
        if tag_x1 + aw + tag_pad_x * 2 > w - 6:
            tag_x1 = max(6, tx - r_outer - int(round(8 * scale)) - aw - tag_pad_x * 2)
        tag_y1 = max(hud_h + 4, ty - ah // 2 - tag_pad_y)
        tag_y2 = min(h - 4, tag_y1 + ah + tag_pad_y * 2)
        tag_x2 = min(w - 4, tag_x1 + aw + tag_pad_x * 2)
        _blend_rect(canvas, tag_x1, tag_y1, tag_x2, tag_y2, (16, 18, 26), alpha=0.78)
        cv2.rectangle(canvas, (tag_x1, tag_y1), (tag_x2, tag_y2), vec_col, max(1, int(round(scale))))
        cv2.putText(
            canvas,
            ang_txt,
            (tag_x1 + tag_pad_x, tag_y2 - tag_pad_y - 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_ang,
            (245, 248, 255),
            th_ang,
            cv2.LINE_AA,
        )

    @staticmethod
    def _draw_wifi_icon(
        canvas: np.ndarray,
        cx: int,
        cy: int,
        scale: float,
        color_bgr: tuple[int, int, int],
    ) -> None:
        """Draw a crisp 3-arc mini WiFi signal icon."""
        thick = max(1, int(round(1.3 * scale)))
        cv2.circle(canvas, (cx, cy), max(1, int(round(1.5 * scale))), color_bgr, -1, cv2.LINE_AA)
        for rad in (4.5, 7.8, 11.0):
            r = max(2, int(round(rad * scale)))
            cv2.ellipse(canvas, (cx, cy), (r, r), 0.0, -135.0, -45.0, color_bgr, thick, cv2.LINE_AA)

    @staticmethod
    def _draw_steering_wheel_icon(
        canvas: np.ndarray,
        cx: int,
        cy: int,
        radius: int,
        wheel_pct: float,
        scale: float,
        accent_bgr: tuple[int, int, int],
    ) -> None:
        """Draw a live-rotating racing steering wheel icon with 12-o'clock yellow stripe."""
        angle_deg = ((wheel_pct - WHEEL_CENTER) / 50.0) * 80.0
        angle_rad = math.radians(angle_deg)
        rim_t = max(2, int(round(3.0 * scale)))

        # Subtle dark backdrop + metallic outer rim
        cv2.circle(canvas, (cx, cy), radius + max(1, int(round(scale))), (12, 14, 18), -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), radius, (190, 200, 215), rim_t, cv2.LINE_AA)

        # 3 rotating spokes (left, right, bottom)
        spoke_t = max(2, int(round(2.0 * scale)))
        for base_deg in (180.0, 0.0, 90.0):
            rad = math.radians(base_deg) + angle_rad
            ex = int(round(cx + math.cos(rad) * (radius - rim_t * 0.4)))
            ey = int(round(cy + math.sin(rad) * (radius - rim_t * 0.4)))
            cv2.line(canvas, (cx, cy), (ex, ey), (145, 155, 170), spoke_t, cv2.LINE_AA)

        # Racing top-dead-center stripe (rotates with wheel!)
        top_deg = -90.0 + angle_deg
        cv2.ellipse(
            canvas,
            (cx, cy),
            (radius, radius),
            0.0,
            top_deg - 12.0,
            top_deg + 12.0,
            accent_bgr,
            rim_t + max(1, int(round(0.8 * scale))),
            cv2.LINE_AA,
        )

        # Center hub
        hub_r = max(3, int(round(3.8 * scale)))
        cv2.circle(canvas, (cx, cy), hub_r, (28, 32, 40), -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), hub_r, accent_bgr, max(1, int(round(1.1 * scale))), cv2.LINE_AA)

    @staticmethod
    def _draw_skewed_segment(
        canvas: np.ndarray,
        x1: float,
        x2: float,
        y1: float,
        y2: float,
        skew: float,
        fill_bgr: tuple[int, int, int],
        *,
        lit: bool,
        highlight: bool = False,
        scale: float = 1.0,
    ) -> None:
        poly = np.array(
            [
                (int(round(x1 + skew)), int(round(y1))),
                (int(round(x2 + skew)), int(round(y1))),
                (int(round(x2)), int(round(y2))),
                (int(round(x1)), int(round(y2))),
            ],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(canvas, poly, fill_bgr, cv2.LINE_AA)
        if lit:
            # Crisp specular top highlight strip inside each lit racing LED segment
            top_h = max(1.5, (y2 - y1) * 0.28)
            hi_col = tuple(min(255, int(c) + (75 if highlight else 45)) for c in fill_bgr)
            hi_poly = np.array(
                [
                    (int(round(x1 + skew)), int(round(y1))),
                    (int(round(x2 + skew)), int(round(y1))),
                    (int(round(x2 + skew * 0.72)), int(round(y1 + top_h))),
                    (int(round(x1 + skew * 0.72)), int(round(y1 + top_h))),
                ],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(canvas, hi_poly, hi_col, cv2.LINE_AA)
            if highlight:
                cv2.polylines(canvas, [poly], True, (255, 255, 255), max(1, int(round(scale))), cv2.LINE_AA)
        else:
            cv2.polylines(canvas, [poly], True, (58, 64, 78), max(1, int(round(0.8 * scale))), cv2.LINE_AA)

    def _draw_racing_steering_gauge(
        self,
        canvas: np.ndarray,
        x1: int,
        x2: int,
        row_top: int,
        hud_bottom: int,
        wheel: float,
        scale: float,
    ) -> None:
        """Draw arcade/F1 steering gauge with rotating wheel icon and bidirectional LED segments."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_xs = 0.39 * scale
        font_val = 0.46 * scale
        thick = max(1, int(round(1.1 * scale)))
        thick_b = max(1, int(round(1.4 * scale)))

        steer_dir = _steer_label(wheel)
        dev_norm = abs(wheel - WHEEL_CENTER) / 50.0  # 0..1
        if steer_dir == "CENTER":
            accent = (55, 235, 255)  # Electric gold-yellow
        elif dev_norm < 0.55:
            accent = (255, 215, 45)  # Neon cyan
        elif dev_norm < 0.82:
            accent = (35, 195, 255)  # Racing amber
        else:
            accent = (55, 85, 255)  # Hot red-orange

        # Rotating steering wheel icon on left
        icon_r = max(11, int(round(15.5 * scale)))
        icon_cx = x1 + icon_r + int(round(3 * scale))
        icon_cy = (row_top + hud_bottom) // 2 + int(round(1 * scale))
        self._draw_steering_wheel_icon(canvas, icon_cx, icon_cy, icon_r, wheel, scale, accent)

        gx1 = icon_cx + icon_r + int(round(10 * scale))
        gx2 = x2
        if gx2 <= gx1 + 40:
            return

        # Header row: STEER label + glowing numeric readout
        lbl_y = row_top + int(round(16 * scale))
        cv2.putText(canvas, "STEER", (gx1, lbl_y), font, font_xs, (155, 168, 188), thick, cv2.LINE_AA)
        val_txt = f"{wheel:4.1f}% {steer_dir}"
        (vw, _), _ = cv2.getTextSize(val_txt, font, font_val, thick_b)
        cv2.putText(canvas, val_txt, (max(gx1 + int(round(46 * scale)), gx2 - vw), lbl_y), font, font_val, accent, thick_b, cv2.LINE_AA)

        # Segmented arcade bar with left/right arrows & center diamond
        bar_y1 = row_top + int(round(23 * scale))
        bar_y2 = hud_bottom - int(round(8 * scale))
        bar_cy = (bar_y1 + bar_y2) // 2
        arrow_w = int(round(9 * scale))
        arrow_gap = int(round(4 * scale))

        # Left/right directional chevron indicators
        left_active = wheel < WHEEL_CENTER - 1.5
        right_active = wheel > WHEEL_CENTER + 1.5
        l_col = accent if left_active else (62, 68, 82)
        r_col = accent if right_active else (62, 68, 82)
        l_tri = np.array(
            [(gx1, bar_cy), (gx1 + arrow_w, bar_y1 + 1), (gx1 + arrow_w, bar_y2 - 1)],
            dtype=np.int32,
        )
        r_tri = np.array(
            [(gx2, bar_cy), (gx2 - arrow_w, bar_y1 + 1), (gx2 - arrow_w, bar_y2 - 1)],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(canvas, l_tri, l_col, cv2.LINE_AA)
        cv2.fillConvexPoly(canvas, r_tri, r_col, cv2.LINE_AA)

        track_l = gx1 + arrow_w + arrow_gap
        track_r = gx2 - arrow_w - arrow_gap
        mid_x = 0.5 * (track_l + track_r)
        center_gap = max(3.0, 4.5 * scale)
        n_half = 8
        seg_gap = max(1.5, 2.2 * scale)
        half_span = max(8.0, (mid_x - center_gap) - track_l)
        seg_w = (half_span - seg_gap * (n_half - 1)) / n_half
        skew = 2.8 * scale

        lit_count = int(math.ceil(dev_norm * n_half - 1e-6)) if dev_norm > 0.03 else 0

        def _seg_color(idx: int) -> tuple[int, int, int]:
            frac = (idx + 1) / float(n_half)
            if frac <= 0.40:
                return (255, 220, 45)  # Electric cyan
            if frac <= 0.76:
                return (35, 210, 255)  # Racing amber-gold
            return (50, 85, 255)  # Redline orange-red

        unlit_bgr = (34, 38, 48)
        for i in range(n_half):
            # Right side segments (skewed forward /)
            rx1 = mid_x + center_gap + i * (seg_w + seg_gap)
            rx2 = rx1 + seg_w
            r_lit = right_active and (i < lit_count)
            r_tip = right_active and (i == lit_count - 1)
            self._draw_skewed_segment(
                canvas,
                rx1,
                rx2,
                bar_y1,
                bar_y2,
                skew,
                _seg_color(i) if r_lit else unlit_bgr,
                lit=r_lit,
                highlight=r_tip,
                scale=scale,
            )

            # Left side segments (mirrored skew \)
            lx2 = mid_x - center_gap - i * (seg_w + seg_gap)
            lx1 = lx2 - seg_w
            l_lit = left_active and (i < lit_count)
            l_tip = left_active and (i == lit_count - 1)
            self._draw_skewed_segment(
                canvas,
                lx1,
                lx2,
                bar_y1,
                bar_y2,
                -skew,
                _seg_color(i) if l_lit else unlit_bgr,
                lit=l_lit,
                highlight=l_tip,
                scale=scale,
            )

        # Glowing center neutral diamond
        dm = max(3, int(round(4.0 * scale)))
        mid_i = int(round(mid_x))
        diamond = np.array(
            [
                (mid_i, bar_y1 - int(round(2 * scale))),
                (mid_i + dm, bar_cy),
                (mid_i, bar_y2 + int(round(2 * scale))),
                (mid_i - dm, bar_cy),
            ],
            dtype=np.int32,
        )
        c_col = (55, 245, 255) if steer_dir == "CENTER" else (185, 195, 210)
        cv2.fillConvexPoly(canvas, diamond, c_col, cv2.LINE_AA)
        cv2.polylines(canvas, [diamond], True, (18, 20, 26), max(1, int(round(scale))), cv2.LINE_AA)

    def _draw_racing_throttle_gauge(
        self,
        canvas: np.ndarray,
        x1: int,
        x2: int,
        row_top: int,
        hud_bottom: int,
        speed: float,
        scale: float,
    ) -> None:
        """Draw F1 / arcade rising-wedge segmented RPM/throttle tachometer bar."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_xs = 0.39 * scale
        font_val = 0.48 * scale
        thick = max(1, int(round(1.1 * scale)))
        thick_b = max(1, int(round(1.5 * scale)))

        is_reverse = speed < -0.5
        abs_speed = abs(speed)

        if abs_speed <= 0.5:
            val_col = (145, 155, 172)
        elif is_reverse:
            val_col = (245, 130, 255)  # Bright violet-magenta for reverse gear
        elif abs_speed < 45.0:
            val_col = (95, 235, 85)
        elif abs_speed < 70.0:
            val_col = (240, 225, 55)
        elif abs_speed < 85.0:
            val_col = (35, 195, 255)
        else:
            val_col = (60, 80, 255)

        lbl_y = row_top + int(round(16 * scale))
        gauge_lbl = "REVERSE" if is_reverse else "THROTTLE"
        cv2.putText(canvas, gauge_lbl, (x1, lbl_y), font, font_xs, val_col if is_reverse else (155, 168, 188), thick, cv2.LINE_AA)
        spd_txt = f"{speed:+5.1f}%" if is_reverse else f"{speed:4.1f}%"
        (sw, _), _ = cv2.getTextSize(spd_txt, font, font_val, thick_b)
        cv2.putText(canvas, spd_txt, (max(x1 + int(round(68 * scale)), x2 - sw), lbl_y), font, font_val, val_col, thick_b, cv2.LINE_AA)

        bar_y_bot = hud_bottom - int(round(8 * scale))
        bar_y_top_min = row_top + int(round(20 * scale))
        bar_y_top_max = row_top + int(round(28 * scale))

        n_segs = 14
        seg_gap = max(1.8, 2.5 * scale)
        skew = 3.2 * scale
        usable_w = max(20.0, (x2 - x1) - skew - seg_gap * (n_segs - 1))
        seg_w = usable_w / n_segs

        spd_frac = max(0.0, min(1.0, abs_speed / 100.0))
        lit_count = int(math.ceil(spd_frac * n_segs - 1e-6)) if abs_speed > 0.5 else 0
        unlit_bgr = (34, 38, 48)

        for i in range(n_segs):
            frac = (i + 1) / float(n_segs)
            sx1 = x1 + i * (seg_w + seg_gap)
            sx2 = sx1 + seg_w
            # Gently ramp segment height upward left-to-right like an F1/arcade RPM bar
            t_ramp = i / float(max(1, n_segs - 1))
            sy1 = bar_y_top_max - t_ramp * (bar_y_top_max - bar_y_top_min)

            if is_reverse:
                seg_col = (245, 130, 255) if frac <= 0.70 else (180, 75, 255)
            elif frac <= 0.42:
                seg_col = (95, 235, 80)  # Neon green
            elif frac <= 0.68:
                seg_col = (235, 225, 55)  # Electric cyan-lime
            elif frac <= 0.85:
                seg_col = (30, 195, 255)  # Racing amber
            else:
                seg_col = (55, 70, 255)  # Redline crimson

            is_lit = i < lit_count
            is_tip = i == lit_count - 1
            self._draw_skewed_segment(
                canvas,
                sx1,
                sx2,
                sy1,
                bar_y_bot,
                skew,
                seg_col if is_lit else unlit_bgr,
                lit=is_lit,
                highlight=is_tip,
                scale=scale,
            )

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
        car_name: str | None = None,
        wifi_last4: str | None = None,
        safety_margin_ratio: float | None = None,
    ) -> np.ndarray:
        """Return a new annotated BGR image without mutating frame.image."""
        canvas = frame.image.copy()
        h, w = canvas.shape[:2]
        s = max(0.75, h / 360.0)  # Resolution scale factor (1.0 at 360p, 3.0 at 1080p)

        hud_h = int(round(82 * s))
        margin_ratio = self.safety_margin_ratio if safety_margin_ratio is None else max(0.15, min(0.85, float(safety_margin_ratio)))

        # 1. Road Perception Layer (translucent lane + wide safety margins + borders + midline + centerline + reticle)
        if lane_state.is_valid:
            self._draw_lane_and_safety_zones(canvas, lane_state, s, margin_ratio)
            if lane_state.left_border_points:
                self._draw_outlined_polyline(canvas, lane_state.left_border_points, self.border_bgr, s, base_thickness=2.1)
            if lane_state.right_border_points:
                self._draw_outlined_polyline(canvas, lane_state.right_border_points, self.border_bgr, s, base_thickness=2.1)
            target_info = self._draw_midline_and_vector(canvas, lane_state, s, hud_h)
            if lane_state.centerline_points:
                self._draw_outlined_polyline(canvas, lane_state.centerline_points, self.centerline_bgr, s, base_thickness=3.0)
            if target_info is not None:
                self._draw_lookahead_reticle(canvas, target_info[0], target_info[1], target_info[2], s, hud_h)

        # 2. Racing-Game Top HUD Panel (placed over sky/ceiling so lower road area stays 100% unobstructed)
        pad = int(round(8 * s))
        row1_h = int(round(28 * s))
        _blend_rect(canvas, 0, 0, w, row1_h, (12, 14, 20), alpha=0.84)
        _blend_rect(canvas, 0, row1_h, w, hud_h, (16, 19, 27), alpha=0.76)

        # Racing neon accent bottom trim + subtle row divider
        cv2.line(canvas, (pad, row1_h), (w - pad, row1_h), (48, 56, 72), max(1, int(round(s))))
        trim_t = max(2, int(round(2.0 * s)))
        cv2.line(canvas, (0, hud_h - 1), (w, hud_h - 1), (225, 185, 35), trim_t)
        cv2.line(canvas, (0, hud_h - 1), (int(w * 0.22), hud_h - 1), (255, 235, 95), trim_t)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_sm = 0.43 * s
        thick = max(1, int(round(1.1 * s)))
        text_y = int(round(19.5 * s))

        # --- Row 1 Left: Frame Status Pill ---
        if lane_state.is_valid:
            badge_text = f"OK {int(round(lane_state.confidence * 100)):d}%"
            badge_col = (95, 240, 125)
            pill_bg = (22, 52, 32)
        else:
            reason = (lane_state.rejection_reason or "invalid")[:14]
            badge_text = f"REJ: {reason}"
            badge_col = (80, 95, 255)
            pill_bg = (30, 22, 62)

        (bw, _), _ = cv2.getTextSize(badge_text, font, font_sm, thick)
        dot_r = max(3, int(round(3.6 * s)))
        pill_x1 = pad
        pill_x2 = pill_x1 + int(round(18 * s)) + bw + int(round(8 * s))
        pill_y1 = int(round(5 * s))
        pill_y2 = row1_h - int(round(5 * s))
        _blend_rect(canvas, pill_x1, pill_y1, pill_x2, pill_y2, pill_bg, alpha=0.90)
        cv2.rectangle(canvas, (pill_x1, pill_y1), (pill_x2, pill_y2), badge_col, max(1, int(round(s))))
        cv2.circle(canvas, (pill_x1 + int(round(9 * s)), (pill_y1 + pill_y2) // 2), dot_r, badge_col, -1, cv2.LINE_AA)
        cv2.putText(canvas, badge_text, (pill_x1 + int(round(17 * s)), text_y), font, font_sm, badge_col, thick, cv2.LINE_AA)
        left_cursor = pill_x2 + int(round(8 * s))

        # --- Row 1 Middle-Left: Real Car Name & WiFi Last-4 Badge (only when connected to a real car) ---
        if car_name or wifi_last4:
            car_x1 = left_cursor
            inner_x = car_x1 + int(round(7 * s))
            parts_width = 0
            car_prefix = "CAR: " if car_name else ""
            is_usb_tag = wifi_last4 == "USB"
            wifi_label = "USB" if is_usb_tag else (f"..{wifi_last4}" if wifi_last4 else "")

            prefix_w = (
                self._measure_and_blit_text(canvas, car_prefix, 0, text_y, font_sm, (165, 195, 220), thick, draw=False)
                if car_prefix
                else 0
            )
            car_w = (
                self._measure_and_blit_text(canvas, car_name, 0, text_y, font_sm, (160, 238, 255), thick, draw=False)
                if car_name
                else 0
            )
            wifi_w = (
                self._measure_and_blit_text(canvas, wifi_label, 0, text_y, font_sm, (255, 225, 110), thick, draw=False)
                if wifi_label
                else 0
            )
            parts_width += prefix_w + car_w
            if car_name and wifi_label:
                parts_width += int(round(10 * s))
            if wifi_label:
                parts_width += (0 if is_usb_tag else int(round(18 * s))) + wifi_w

            car_x2 = min(w - pad, car_x1 + int(round(14 * s)) + parts_width)
            _blend_rect(canvas, car_x1, pill_y1, car_x2, pill_y2, (46, 36, 18), alpha=0.90)
            cv2.rectangle(canvas, (car_x1, pill_y1), (car_x2, pill_y2), (60, 200, 255), max(1, int(round(s))))

            cx_draw = inner_x
            if car_name:
                cx_draw += self._measure_and_blit_text(canvas, car_prefix, cx_draw, text_y, font_sm, (175, 205, 230), thick, draw=True)
                cx_draw += self._measure_and_blit_text(canvas, car_name, cx_draw, text_y, font_sm, (160, 238, 255), thick, draw=True)
            if car_name and wifi_label:
                sep_x = cx_draw + int(round(5 * s))
                cv2.line(canvas, (sep_x, pill_y1 + int(round(3 * s))), (sep_x, pill_y2 - int(round(3 * s))), (110, 120, 140), max(1, int(round(s))))
                cx_draw += int(round(10 * s))
            if wifi_label:
                if not is_usb_tag:
                    self._draw_wifi_icon(canvas, cx_draw + int(round(7 * s)), pill_y2 - int(round(4 * s)), s * 0.85, (255, 220, 75))
                    cx_draw += int(round(17 * s))
                self._measure_and_blit_text(canvas, wifi_label, cx_draw, text_y, font_sm, (120, 245, 190) if is_usb_tag else (255, 225, 110), thick, draw=True)

            left_cursor = car_x2 + int(round(8 * s))

        # --- Row 1 Right: Compact Racing Telemetry Metadata (auto-fits without colliding) ---
        fps_val = frame.fps if measured_fps is None else measured_fps
        meta_parts: list[str] = []
        if mode:
            meta_parts.append(_compact_mode_label(mode))
        if lap is not None:
            meta_parts.append(f"LAP {lap}")
        if elapsed_time is not None:
            meta_parts.append(f"{elapsed_time:4.1f}s")
        meta_parts.append(f"{fps_val:4.1f} FPS")
        meta_parts.append(f"F#{frame.frame_id}")

        avail_w = max(40, w - pad - left_cursor)
        meta_str = " | ".join(meta_parts)
        (mw, _), _ = cv2.getTextSize(meta_str, font, font_sm, thick)
        while mw > avail_w and len(meta_parts) > 2:
            # Drop lowest-priority field first (frame counter, then verbose mode) to prevent overlap
            if meta_parts[-1].startswith("F#"):
                meta_parts.pop()
            else:
                meta_parts.pop(0)
            meta_str = " | ".join(meta_parts)
            (mw, _), _ = cv2.getTextSize(meta_str, font, font_sm, thick)
        cv2.putText(canvas, meta_str, (max(left_cursor, w - mw - pad), text_y), font, font_sm, (228, 234, 244), thick, cv2.LINE_AA)

        # --- Row 2: Racing-Game Steering (left 56%) + Throttle/RPM (right 44%) ---
        split_x = int(round(w * 0.56))
        cv2.line(canvas, (split_x - pad // 2, row1_h + int(round(6 * s))), (split_x - pad // 2, hud_h - int(round(7 * s))), (55, 62, 78), max(1, int(round(s))))

        self._draw_racing_steering_gauge(canvas, pad, split_x - int(round(12 * s)), row1_h, hud_h, command.wheel, s)
        self._draw_racing_throttle_gauge(canvas, split_x + int(round(4 * s)), w - pad, row1_h, hud_h, command.speed, s)

        return canvas
