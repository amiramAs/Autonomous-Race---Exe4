"""Modern PC racing-game HUD overlay + realistic live 2D SLAM minimap for Phase 2 (M9.5)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np

from src.core.models import ControlCommand, Frame
from src.simulator.track import draw_car_top_sprite
from src.telemetry.overlay import (
    OverlayRenderer,
    _blend_rect,
    _compact_mode_label,
    _draw_dashed_line,
)

if TYPE_CHECKING:
    from src.autonomy.gate_controller import GateControlDecision
    from src.autonomy.gate_mapper import MapSnapshot
    from src.autonomy.gate_perception import GatePerceptionState

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_MAP_SPRITE_FILES: dict[str, str] = {
    "gate_arch": "gate_arch_top.png",
    "gate_finish": "gate_finish_top.png",
    "start_pad": "start_pad_top.png",
    "floor_tile": "map_floor_tile.png",
}

_RAW_ASSET_CACHE: dict[str, np.ndarray | None] = {}
_TINTED_GATE_CACHE: dict[str, np.ndarray | None] = {}
_RESIZED_SPRITE_CACHE: dict[tuple[str, int, int], np.ndarray] = {}
_VIGNETTE_CACHE: dict[tuple[int, int], np.ndarray] = {}

GateSpriteStatus = Literal["passed", "target", "upcoming"]


def _load_asset(name: str) -> np.ndarray | None:
    """Lazily load a PNG asset using Unicode-safe byte decoding."""
    if name in _RAW_ASSET_CACHE:
        return _RAW_ASSET_CACHE[name]
    fname = _MAP_SPRITE_FILES.get(name)
    if fname is None:
        _RAW_ASSET_CACHE[name] = None
        return None
    path = _ASSETS_DIR / fname
    img: np.ndarray | None = None
    if path.exists():
        raw = np.frombuffer(path.read_bytes(), dtype=np.uint8)
        loaded = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
        if loaded is not None and loaded.ndim == 3 and loaded.shape[2] in (3, 4):
            img = loaded
    _RAW_ASSET_CACHE[name] = img
    return img


def _get_tinted_gate_sprite(status: GateSpriteStatus) -> np.ndarray | None:
    """Return realistic top-down gate arch BGRA sprite glazed cleanly by gate status."""
    if status in _TINTED_GATE_CACHE:
        return _TINTED_GATE_CACHE[status]
    base = _load_asset("gate_arch")
    if base is None or base.shape[2] != 4:
        _TINTED_GATE_CACHE[status] = None
        return None

    bgr = base[:, :, :3].astype(np.float32)
    alpha = base[:, :, 3]
    lum = (0.114 * bgr[:, :, 0] + 0.587 * bgr[:, :, 1] + 0.299 * bgr[:, :, 2])

    # Apply metallic glaze only to the light brushed-silver arch lintel, leaving dark charcoal feet realistic
    lintel_w = np.clip((lum - 110.0) / 55.0, 0.0, 1.0) * (alpha > 20).astype(np.float32)
    if status == "passed":
        tint = np.array([92.0, 232.0, 110.0], dtype=np.float32)   # Anodized emerald green
        strength = 0.68
    elif status == "target":
        tint = np.array([255.0, 215.0, 48.0], dtype=np.float32)   # Stage 1 electric cyan
        strength = 0.78
    else:
        tint = np.array([150.0, 198.0, 235.0], dtype=np.float32)  # Warm titanium-gold
        strength = 0.36

    # Multiply-blend preserves brushed metallic highlights and bevel shading
    glaze = (lum[:, :, None] / 215.0) * tint[None, None, :]
    w_map = (lintel_w * strength)[:, :, None]
    out_bgr = np.clip(bgr * (1.0 - w_map) + glaze * w_map, 0.0, 255.0).astype(np.uint8)
    out = np.dstack([out_bgr, alpha])
    _TINTED_GATE_CACHE[status] = out
    return out


def _blit_rotated_bgra(
    canvas: np.ndarray,
    sprite_bgra: np.ndarray,
    cache_id: str,
    cx: float,
    cy: float,
    angle_deg_ccw: float,
    width_px: float,
    height_px: float,
    *,
    shadow_alpha: float = 0.42,
    opacity: float = 1.0,
    clip_rect: tuple[int, int, int, int] | None = None,
) -> None:
    """Composite a rotated BGRA sprite onto `canvas` with realistic drop shadow and clip bounds."""
    w_s = max(4, int(round(width_px)))
    h_s = max(3, int(round(height_px)))
    ckey = (cache_id, w_s, h_s)
    resized = _RESIZED_SPRITE_CACHE.get(ckey)
    if resized is None:
        if len(_RESIZED_SPRITE_CACHE) > 256:
            _RESIZED_SPRITE_CACHE.clear()
        resized = cv2.resize(sprite_bgra, (w_s, h_s), interpolation=cv2.INTER_AREA)
        _RESIZED_SPRITE_CACHE[ckey] = resized

    diag = int(math.ceil(math.hypot(w_s, h_s))) + 4
    pad_box = np.zeros((diag, diag, 4), dtype=np.uint8)
    px0 = (diag - w_s) // 2
    py0 = (diag - h_s) // 2
    pad_box[py0 : py0 + h_s, px0 : px0 + w_s] = resized

    rot_mat = cv2.getRotationMatrix2D((diag * 0.5, diag * 0.5), float(angle_deg_ccw), 1.0)
    rotated = cv2.warpAffine(
        pad_box,
        rot_mat,
        (diag, diag),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    h_img, w_img = canvas.shape[:2]
    if clip_rect is not None:
        min_x, min_y, max_x, max_y = clip_rect
        min_x, min_y = max(0, min_x), max(0, min_y)
        max_x, max_y = min(w_img, max_x), min(h_img, max_y)
    else:
        min_x, min_y, max_x, max_y = 0, 0, w_img, h_img

    dst_x1 = int(round(cx - diag * 0.5))
    dst_y1 = int(round(cy - diag * 0.5))
    eff_op = max(0.0, min(1.0, float(opacity)))
    passes = ((2, 2, True), (0, 0, False)) if shadow_alpha > 0.01 else ((0, 0, False),)

    for off_x, off_y, is_shadow in passes:
        x1 = dst_x1 + off_x
        y1 = dst_y1 + off_y
        x2 = x1 + diag
        y2 = y1 + diag
        cx1 = max(min_x, x1)
        cy1 = max(min_y, y1)
        cx2 = min(max_x, x2)
        cy2 = min(max_y, y2)
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        sx1 = cx1 - x1
        sy1 = cy1 - y1
        sh_h = cy2 - cy1
        sh_w = cx2 - cx1
        patch = rotated[sy1 : sy1 + sh_h, sx1 : sx1 + sh_w]
        a = (patch[:, :, 3:4].astype(np.float32) / 255.0) * (shadow_alpha * eff_op if is_shadow else eff_op)
        roi = canvas[cy1:cy2, cx1:cx2]
        fg = np.zeros_like(patch[:, :, :3], dtype=np.float32) if is_shadow else patch[:, :, :3].astype(np.float32)
        roi[:] = np.clip(fg * a + roi.astype(np.float32) * (1.0 - a), 0.0, 255.0).astype(np.uint8)


def _get_vignette_mask(width: int, height: int) -> np.ndarray:
    """Precomputed soft inner-edge darkening mask for the minimap viewport."""
    key = (width, height)
    cached = _VIGNETTE_CACHE.get(key)
    if cached is not None:
        return cached
    xs = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    ys = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    edge = np.maximum(np.abs(xs), np.abs(ys))
    vig = np.clip(1.0 - 0.34 * np.maximum(0.0, (edge - 0.62) / 0.38) ** 2, 0.66, 1.0)
    mask = vig[:, :, None]
    if len(_VIGNETTE_CACHE) > 32:
        _VIGNETTE_CACHE.clear()
    _VIGNETTE_CACHE[key] = mask
    return mask


def _format_ctrl_pill(
    ctrl_mode: str,
    *,
    is_valid: bool,
    rejection_reason: str | None,
    traffic_light_color: str,
) -> tuple[str, tuple[int, int, int], tuple[int, int, int]]:
    """Return (label, accent_bgr, pill_bg_bgr) in Stage 1 HUD palette."""
    if not is_valid:
        reason = (rejection_reason or "invalid")[:12]
        return f"REJ: {reason}", (80, 95, 255), (30, 22, 62)

    m = ctrl_mode.upper()
    if m == "FINISH":
        return "FINISH", (95, 245, 135), (20, 56, 32)
    if m == "WAIT_GREEN":
        if traffic_light_color == "yellow":
            return "WAIT LIGHT", (35, 215, 255), (48, 42, 18)
        return "WAIT LIGHT", (70, 90, 255), (34, 22, 60)
    if m == "COMMIT_PASS":
        return "COMMIT", (255, 220, 45), (44, 38, 18)
    if m == "SEARCH_REVERSE":
        return "SEARCH", (245, 130, 255), (48, 22, 54)
    if m == "STUCK_RECOVERY":
        return "RECOVERY", (45, 115, 255), (48, 26, 20)
    if m == "MANUAL":
        return "MANUAL", (255, 215, 65), (36, 34, 18)
    return "APPROACH", (95, 240, 125), (22, 52, 32)


class GateOverlayRenderer:
    """Renders Stage 1-styled modern PC racing HUD, AR gate reticles, checkpoint toast, and realistic 2D minimap."""

    def __init__(
        self,
        *,
        gate_count: int = 10,
        pass_anim_duration_s: float = 0.95,
    ) -> None:
        self.gate_count = max(1, int(gate_count))
        self.pass_anim_duration_s = max(0.25, float(pass_anim_duration_s))
        self._base_hud = OverlayRenderer()

        self._last_anim_gate: int | None = None
        self._last_anim_split: float | None = None
        self._anim_start_t: float = -10.0
        self._announced_gates: set[int] = set()
        self._last_render_ts: float = -1.0

        # Smooth rival heading estimate for realistic top-down rival car sprite orientation
        self._prev_rival_xy: tuple[float, float] | None = None
        self._rival_heading_rad: float | None = None

    def reset(self) -> None:
        self._last_anim_gate = None
        self._last_anim_split = None
        self._anim_start_t = -10.0
        self._announced_gates.clear()
        self._last_render_ts = -1.0
        self._prev_rival_xy = None
        self._rival_heading_rad = None

    def trigger_pass_animation(self, gate_number: int, timestamp: float, split_time: float | None = None) -> bool:
        """Start gate-pass toast once per gate number; ignores duplicate triggers for the same gate."""
        gid = int(gate_number)
        ts = float(timestamp)
        if ts < self._anim_start_t - 0.5:
            self._announced_gates.clear()
        if gid in self._announced_gates:
            return False
        self._announced_gates.add(gid)
        self._last_anim_gate = gid
        self._last_anim_split = split_time
        self._anim_start_t = ts
        return True

    @staticmethod
    def _draw_mini_traffic_light(
        canvas: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        color: str,
        scale: float,
    ) -> None:
        """Draw a sleek horizontal 3-lens traffic light indicator housing in Row 1."""
        _blend_rect(canvas, x1, y1, x2, y2, (18, 22, 30), alpha=0.92)
        border_col = (
            (95, 240, 125) if color == "green"
            else (35, 215, 255) if color == "yellow"
            else (75, 90, 255) if color == "red"
            else (68, 78, 96)
        )
        cv2.rectangle(canvas, (x1, y1), (x2, y2), border_col, max(1, int(round(scale))))

        cy = (y1 + y2) // 2
        w_box = max(6, x2 - x1)
        r = max(2, int(round(min((y2 - y1) * 0.28, w_box * 0.11))))
        lamps = (
            ("red", x1 + int(round(w_box * 0.22)), (55, 60, 255), (32, 34, 68)),
            ("yellow", (x1 + x2) // 2, (35, 225, 255), (28, 54, 68)),
            ("green", x1 + int(round(w_box * 0.78)), (85, 245, 115), (28, 60, 36)),
        )
        for name, cx_l, lit_col, dim_col in lamps:
            if color == name:
                cv2.circle(canvas, (cx_l, cy), r + max(1, int(round(scale))), lit_col, -1, cv2.LINE_AA)
                cv2.circle(canvas, (cx_l, cy), max(1, r // 2), (245, 252, 255), -1, cv2.LINE_AA)
            else:
                cv2.circle(canvas, (cx_l, cy), r, dim_col, -1, cv2.LINE_AA)

    def _draw_top_hud(
        self,
        canvas: np.ndarray,
        *,
        frame: Frame,
        perception: GatePerceptionState,
        command: ControlCommand,
        mode_text: str,
        ctrl_mode: str,
        target_gate: int | None,
        gates_passed: int,
        elapsed_time: float,
        fps: float,
        traffic_light_color: str,
        car_name: str | None,
        wifi_last4: str | None,
        scale: float,
    ) -> int:
        """Draw the Stage 1-styled 2-row modern PC racing HUD panel and return its total height."""
        h, w = canvas.shape[:2]
        s = scale
        hud_h = int(round(82 * s))
        row1_h = int(round(28 * s))
        pad = int(round(8 * s))

        # Translucent dark slate carbon panels (exact Stage 1 layering)
        _blend_rect(canvas, 0, 0, w, row1_h, (12, 14, 20), alpha=0.86)
        _blend_rect(canvas, 0, row1_h, w, hud_h, (16, 19, 27), alpha=0.78)

        # Subtle row divider + signature Stage 1 cyan bottom trim line
        cv2.line(canvas, (pad, row1_h), (w - pad, row1_h), (48, 56, 72), max(1, int(round(s))))
        trim_t = max(2, int(round(2.0 * s)))
        cv2.line(canvas, (0, hud_h - 1), (w, hud_h - 1), (225, 185, 35), trim_t)
        cv2.line(canvas, (0, hud_h - 1), (int(w * 0.22), hud_h - 1), (255, 235, 95), trim_t)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_sm = 0.42 * s
        thick = max(1, int(round(1.1 * s)))
        text_y = int(round(19.5 * s))
        pill_y1 = int(round(5 * s))
        pill_y2 = row1_h - int(round(5 * s))

        # --- Row 1 Left: Stage 1 Status Pill ---
        badge_text, badge_col, pill_bg = _format_ctrl_pill(
            ctrl_mode,
            is_valid=perception.is_valid,
            rejection_reason=perception.rejection_reason,
            traffic_light_color=traffic_light_color,
        )
        (bw, _), _ = cv2.getTextSize(badge_text, font, font_sm, thick)
        dot_r = max(3, int(round(3.4 * s)))
        pill_x1 = pad
        pill_x2 = pill_x1 + int(round(17 * s)) + bw + int(round(8 * s))
        _blend_rect(canvas, pill_x1, pill_y1, pill_x2, pill_y2, pill_bg, alpha=0.90)
        cv2.rectangle(canvas, (pill_x1, pill_y1), (pill_x2, pill_y2), badge_col, max(1, int(round(s))))
        cv2.circle(canvas, (pill_x1 + int(round(8.5 * s)), (pill_y1 + pill_y2) // 2), dot_r, badge_col, -1, cv2.LINE_AA)
        cv2.putText(canvas, badge_text, (pill_x1 + int(round(16 * s)), text_y), font, font_sm, badge_col, thick, cv2.LINE_AA)
        left_cursor = pill_x2 + int(round(8 * s))

        # --- Row 1 Middle-Left: Real Car Name & WiFi Last-4 Badge (identical to Stage 1) ---
        if car_name or wifi_last4:
            car_x1 = left_cursor
            inner_x = car_x1 + int(round(7 * s))
            car_prefix = "CAR: " if car_name else ""
            is_usb_tag = wifi_last4 == "USB"
            wifi_label = "USB" if is_usb_tag else (f"..{wifi_last4}" if wifi_last4 else "")

            prefix_w = (
                self._base_hud._measure_and_blit_text(canvas, car_prefix, 0, text_y, font_sm, (165, 195, 220), thick, draw=False)
                if car_prefix
                else 0
            )
            car_w = (
                self._base_hud._measure_and_blit_text(canvas, car_name, 0, text_y, font_sm, (160, 238, 255), thick, draw=False)
                if car_name
                else 0
            )
            wifi_w = (
                self._base_hud._measure_and_blit_text(canvas, wifi_label, 0, text_y, font_sm, (255, 225, 110), thick, draw=False)
                if wifi_label
                else 0
            )
            parts_width = prefix_w + car_w
            if car_name and wifi_label:
                parts_width += int(round(10 * s))
            if wifi_label:
                parts_width += (0 if is_usb_tag else int(round(18 * s))) + wifi_w

            car_x2 = min(w - pad, car_x1 + int(round(14 * s)) + parts_width)
            _blend_rect(canvas, car_x1, pill_y1, car_x2, pill_y2, (46, 36, 18), alpha=0.90)
            cv2.rectangle(canvas, (car_x1, pill_y1), (car_x2, pill_y2), (60, 200, 255), max(1, int(round(s))))

            cx_draw = inner_x
            if car_name:
                cx_draw += self._base_hud._measure_and_blit_text(canvas, car_prefix, cx_draw, text_y, font_sm, (175, 205, 230), thick, draw=True)
                cx_draw += self._base_hud._measure_and_blit_text(canvas, car_name, cx_draw, text_y, font_sm, (160, 238, 255), thick, draw=True)
            if car_name and wifi_label:
                sep_x = cx_draw + int(round(5 * s))
                cv2.line(canvas, (sep_x, pill_y1 + int(round(3 * s))), (sep_x, pill_y2 - int(round(3 * s))), (110, 120, 140), max(1, int(round(s))))
                cx_draw += int(round(10 * s))
            if wifi_label:
                if not is_usb_tag:
                    self._base_hud._draw_wifi_icon(canvas, cx_draw + int(round(7 * s)), pill_y2 - int(round(4 * s)), s * 0.85, (255, 220, 75))
                    cx_draw += int(round(17 * s))
                self._base_hud._measure_and_blit_text(canvas, wifi_label, cx_draw, text_y, font_sm, (120, 245, 190) if is_usb_tag else (255, 225, 110), thick, draw=True)
            left_cursor = car_x2 + int(round(8 * s))

        # --- Row 1 Right: Mini Traffic Light Housing + Stage 1 Metadata ---
        meta_parts: list[str] = []
        if mode_text:
            meta_parts.append(_compact_mode_label(mode_text))
        meta_parts.append(f"{elapsed_time:4.1f}s")
        meta_parts.append(f"{fps:4.1f} FPS")
        meta_parts.append(f"F#{frame.frame_id}")

        tl_box_w = int(round(36 * s))
        tl_gap = int(round(7 * s))
        # Reserve space for the gate progress widget in the middle
        min_gate_widget_w = int(round(126 * s))
        max_meta_w = max(70, w - pad - left_cursor - min_gate_widget_w - tl_box_w - tl_gap * 2)

        meta_str = " | ".join(meta_parts)
        (mw, _), _ = cv2.getTextSize(meta_str, font, font_sm, thick)
        while mw > max_meta_w and len(meta_parts) > 2:
            if meta_parts[-1].startswith("F#"):
                meta_parts.pop()
            else:
                meta_parts.pop(0)
            meta_str = " | ".join(meta_parts)
            (mw, _), _ = cv2.getTextSize(meta_str, font, font_sm, thick)

        meta_x = max(left_cursor + tl_box_w + tl_gap, w - mw - pad)
        cv2.putText(canvas, meta_str, (meta_x, text_y), font, font_sm, (228, 234, 244), thick, cv2.LINE_AA)

        tl_x2 = meta_x - tl_gap
        tl_x1 = tl_x2 - tl_box_w
        if tl_x1 > left_cursor + int(round(12 * s)):
            self._draw_mini_traffic_light(canvas, tl_x1, pill_y1, tl_x2, pill_y2, traffic_light_color, s)
            right_limit = tl_x1 - int(round(8 * s))
        else:
            right_limit = meta_x - int(round(8 * s))

        # --- Row 1 Center: Stage 1 Skewed-LED Gate Progress Strip ---
        avail_center = right_limit - left_cursor
        if avail_center >= int(round(72 * s)):
            cnt_txt = f"{gates_passed}/{self.gate_count}"
            cnt_col = (95, 245, 135) if gates_passed >= self.gate_count else (232, 240, 250)
            (cw, _), _ = cv2.getTextSize(cnt_txt, font, 0.39 * s, thick)
            lbl_prefix = "GATES " if avail_center >= int(round(158 * s)) else ""
            (lpw, _), _ = cv2.getTextSize(lbl_prefix, font, 0.37 * s, thick) if lbl_prefix else ((0, 0), 0)

            skew = 2.0 * s
            gap = max(1.5, 2.0 * s)
            n = self.gate_count
            max_strip_w = min(int(round(118 * s)), avail_center - cw - lpw - int(round(14 * s)))
            if max_strip_w >= n * 4:
                total_w = lpw + max_strip_w + int(round(7 * s)) + cw
                gx = left_cursor + max(0, (avail_center - total_w) // 2)
                if lbl_prefix:
                    cv2.putText(canvas, lbl_prefix, (gx, text_y), font, 0.37 * s, (150, 166, 188), thick, cv2.LINE_AA)
                    gx += lpw

                seg_w = (max_strip_w - skew - gap * (n - 1)) / float(n)
                sy1 = float(pill_y1 + int(round(3 * s)))
                sy2 = float(pill_y2 - int(round(3 * s)))
                unlit_bgr = (34, 38, 48)
                for i in range(n):
                    g_num = i + 1
                    sx1 = gx + i * (seg_w + gap)
                    sx2 = sx1 + seg_w
                    if g_num <= gates_passed:
                        col = (95, 235, 105)
                        lit, hi = True, False
                    elif g_num == target_gate:
                        col = (255, 220, 45)
                        lit, hi = True, True
                    else:
                        col = unlit_bgr
                        lit, hi = False, False
                    self._base_hud._draw_skewed_segment(
                        canvas, sx1, sx2, sy1, sy2, skew, col, lit=lit, highlight=hi, scale=s * 0.85
                    )
                cv2.putText(
                    canvas,
                    cnt_txt,
                    (int(round(gx + max_strip_w + 6 * s)), text_y),
                    font,
                    0.39 * s,
                    cnt_col,
                    thick,
                    cv2.LINE_AA,
                )
            else:
                # Ultra-narrow fallback: crisp gate counter chip
                chip_txt = f"G {cnt_txt}"
                (tw_c, _), _ = cv2.getTextSize(chip_txt, font, 0.39 * s, thick)
                cv2.putText(
                    canvas,
                    chip_txt,
                    (left_cursor + max(0, (avail_center - tw_c) // 2), text_y),
                    font,
                    0.39 * s,
                    cnt_col,
                    thick,
                    cv2.LINE_AA,
                )

        # --- Row 2: Exact Stage 1 Dual Racing Gauges (Steering 56% | Throttle/Reverse 44%) ---
        split_x = int(round(w * 0.56))
        cv2.line(
            canvas,
            (split_x - pad // 2, row1_h + int(round(6 * s))),
            (split_x - pad // 2, hud_h - int(round(7 * s))),
            (55, 62, 78),
            max(1, int(round(s))),
        )
        self._base_hud._draw_racing_steering_gauge(canvas, pad, split_x - int(round(12 * s)), row1_h, hud_h, command.wheel, s)
        self._base_hud._draw_racing_throttle_gauge(canvas, split_x + int(round(4 * s)), w - pad, row1_h, hud_h, command.speed, s)
        return hud_h

    def _draw_ar_detections(
        self,
        canvas: np.ndarray,
        perception: GatePerceptionState,
        target_gate: int | None,
        scale: float,
        hud_h: int,
    ) -> None:
        """Render clean Stage 1-styled modern PC AR reticles, steering vector, and dark telemetry tags."""
        h, w = canvas.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        thick = max(1, int(round(1.1 * scale)))
        thick_b = max(1, int(round(1.4 * scale)))
        min_label_y = hud_h + int(round(16 * scale))

        # Subtle car-nose reference chevron at bottom-center (signature Stage 1 touch)
        cx_car = w // 2
        ch_w = int(round(6 * scale))
        ch_h = int(round(6 * scale))
        nose_tri = np.array(
            [(cx_car, h - 2 - ch_h), (cx_car - ch_w, h - 2), (cx_car + ch_w, h - 2)],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(canvas, nose_tri, (235, 244, 255), cv2.LINE_AA)
        cv2.polylines(canvas, [nose_tri], True, (18, 22, 28), max(1, int(round(scale))), cv2.LINE_AA)

        for obs in perception.observations:
            is_target = (obs.gate_number == target_gate)
            x1, y1, x2, y2 = obs.bbox_px
            x1, y1 = max(2, x1 - 4), max(hud_h + 2, y1 - 4)
            x2, y2 = min(w - 3, x2 + 4), min(h - 3, y2 + 4)
            if x2 <= x1 or y2 <= y1:
                continue

            if is_target:
                col = (255, 220, 45) if obs.side == "front" else (35, 185, 255)
                blen = max(8, int(round(13 * scale)))
                # Dark outer shadow + crisp colored corner brackets
                for stroke_col, stroke_t in (((14, 18, 24), thick_b + 2), (col, thick_b)):
                    cv2.line(canvas, (x1, y1), (min(x2, x1 + blen), y1), stroke_col, stroke_t, cv2.LINE_AA)
                    cv2.line(canvas, (x1, y1), (x1, min(y2, y1 + blen)), stroke_col, stroke_t, cv2.LINE_AA)
                    cv2.line(canvas, (x2, y1), (max(x1, x2 - blen), y1), stroke_col, stroke_t, cv2.LINE_AA)
                    cv2.line(canvas, (x2, y1), (x2, min(y2, y1 + blen)), stroke_col, stroke_t, cv2.LINE_AA)
                    cv2.line(canvas, (x1, y2), (min(x2, x1 + blen), y2), stroke_col, stroke_t, cv2.LINE_AA)
                    cv2.line(canvas, (x1, y2), (x1, max(y1, y2 - blen)), stroke_col, stroke_t, cv2.LINE_AA)
                    cv2.line(canvas, (x2, y2), (max(x1, x2 - blen), y2), stroke_col, stroke_t, cv2.LINE_AA)
                    cv2.line(canvas, (x2, y2), (x2, max(y1, y2 - blen)), stroke_col, stroke_t, cv2.LINE_AA)

                cx_g, cy_g = int(round(obs.center_px[0])), int(round(obs.center_px[1]))
                if 6 <= cx_g < w - 6 and hud_h + 6 <= cy_g < h - 6:
                    # Subtle Stage 1 dashed targeting vector from car nose to front target gate opening
                    if obs.side == "front":
                        _draw_dashed_line(
                            canvas,
                            (cx_car, h - ch_h - 4),
                            (cx_g, cy_g),
                            (235, 195, 75),
                            max(1, int(round(1.3 * scale))),
                            dash_len=7.0 * scale,
                            gap_len=6.0 * scale,
                        )
                    # Stage 1-style racing crosshair reticle
                    r_out = max(6, int(round(8.0 * scale)))
                    r_in = max(2, int(round(2.8 * scale)))
                    t_out = r_out + max(3, int(round(4.0 * scale)))
                    t_in = max(2, r_out - int(round(2.0 * scale)))
                    cv2.circle(canvas, (cx_g, cy_g), r_out + max(1, int(round(1.4 * scale))), (14, 18, 24), -1, cv2.LINE_AA)
                    cv2.circle(canvas, (cx_g, cy_g), r_out, col, max(2, int(round(1.8 * scale))), cv2.LINE_AA)
                    for ox, oy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        cv2.line(
                            canvas,
                            (cx_g + ox * t_in, cy_g + oy * t_in),
                            (cx_g + ox * t_out, cy_g + oy * t_out),
                            (255, 255, 255),
                            max(1, int(round(1.2 * scale))),
                            cv2.LINE_AA,
                        )
                    cv2.circle(canvas, (cx_g, cy_g), r_in, (255, 255, 255), -1, cv2.LINE_AA)

                # Stage 1-style dark bordered telemetry tag
                tag = f"G{obs.gate_number}  {obs.distance_m * 100:.0f}cm  {math.degrees(obs.bearing_rad):+.0f}deg"
                if obs.side == "back":
                    tag += " [BACK]"
                f_tag = 0.39 * scale
                (tw, th), _ = cv2.getTextSize(tag, font, f_tag, thick)
                px_pad = int(round(5 * scale))
                py_pad = int(round(3 * scale))
                ty = max(min_label_y, y1 - int(round(5 * scale)))
                tx1 = max(4, min(w - tw - px_pad * 2 - 4, x1))
                _blend_rect(canvas, tx1, ty - th - py_pad, tx1 + tw + px_pad * 2, ty + py_pad, (14, 18, 26), alpha=0.82)
                cv2.rectangle(canvas, (tx1, ty - th - py_pad), (tx1 + tw + px_pad * 2, ty + py_pad), col, max(1, int(round(scale))))
                cv2.putText(canvas, tag, (tx1 + px_pad, ty), font, f_tag, (242, 248, 255), thick, cv2.LINE_AA)
            else:
                # Subtle background mapped gate tag
                bg_col = (165, 198, 218)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), (16, 20, 28), 2, cv2.LINE_AA)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), bg_col, 1, cv2.LINE_AA)
                lbl = f"G{obs.gate_number} {obs.distance_m * 100:.0f}cm"
                f_bg = 0.34 * scale
                (tw, th), _ = cv2.getTextSize(lbl, font, f_bg, 1)
                ty = max(min_label_y, y1 - int(round(4 * scale)))
                tx1 = max(4, min(w - tw - 8, x1))
                _blend_rect(canvas, tx1, ty - th - 2, tx1 + tw + 6, ty + 2, (14, 18, 26), alpha=0.72)
                cv2.putText(canvas, lbl, (tx1 + 3, ty), font, f_bg, bg_col, 1, cv2.LINE_AA)

        # ArUco #60 traffic light anchor highlight
        tl = perception.traffic_light
        if tl.anchor_detected and tl.anchor_corners_px is not None:
            pts = np.round(tl.anchor_corners_px).astype(np.int32)
            if int(np.max(pts[:, 1])) > hud_h:
                pts_clipped = pts.copy()
                pts_clipped[:, 1] = np.maximum(hud_h + 1, pts_clipped[:, 1])
                tl_col = (
                    (85, 245, 115) if tl.debounced_color == "green"
                    else (35, 220, 255) if tl.debounced_color == "yellow"
                    else (65, 75, 255) if tl.debounced_color == "red"
                    else (170, 182, 198)
                )
                cv2.polylines(canvas, [pts_clipped], True, (14, 18, 24), thick_b + 2, cv2.LINE_AA)
                cv2.polylines(canvas, [pts_clipped], True, tl_col, thick_b, cv2.LINE_AA)
                for lname, (lx, ly) in tl.lamp_centers_px.items():
                    if lname == tl.raw_color and ly > hud_h:
                        cv2.circle(canvas, (lx, ly), max(4, int(round(6 * scale))), tl_col, thick_b, cv2.LINE_AA)
                tl_txt = f"SIGNAL: {tl.debounced_color.upper()}"
                (tw, th), _ = cv2.getTextSize(tl_txt, font, 0.37 * scale, thick)
                tx = max(4, min(w - tw - 12, int(np.min(pts[:, 0]))))
                ty = max(min_label_y, int(np.min(pts_clipped[:, 1])) - int(round(5 * scale)))
                _blend_rect(canvas, tx, ty - th - 3, tx + tw + 8, ty + 3, (14, 18, 26), alpha=0.82)
                cv2.rectangle(canvas, (tx, ty - th - 3), (tx + tw + 8, ty + 3), tl_col, 1)
                cv2.putText(canvas, tl_txt, (tx + 4, ty), font, 0.37 * scale, tl_col, thick, cv2.LINE_AA)

        # Rival RC car tactical warning bracket (M11)
        rival = perception.rival
        if rival.detected and rival.bbox_px is not None:
            rx1, ry1, rx2, ry2 = rival.bbox_px
            rx1, ry1 = max(2, rx1), max(hud_h + 2, ry1)
            rx2, ry2 = min(w - 3, rx2), min(h - 3, ry2)
            if rx2 > rx1 and ry2 > ry1:
                r_col = (60, 90, 255)
                cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (16, 18, 26), thick_b + 2, cv2.LINE_AA)
                cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), r_col, thick_b, cv2.LINE_AA)
                rlbl = f"RIVAL {rival.distance_m * 100:.0f}cm"
                if rival.source == "aruco" and rival.marker_id is not None:
                    rlbl += f" #{rival.marker_id}"
                (rtw, rth), _ = cv2.getTextSize(rlbl, font, 0.37 * scale, thick)
                rtx = max(4, min(w - rtw - 10, rx1))
                rty = max(min_label_y, ry1 - int(round(5 * scale)))
                _blend_rect(canvas, rtx, rty - rth - 3, rtx + rtw + 8, rty + 3, (18, 16, 30), alpha=0.84)
                cv2.rectangle(canvas, (rtx, rty - rth - 3), (rtx + rtw + 8, rty + 3), r_col, 1)
                cv2.putText(canvas, rlbl, (rtx + 4, rty), font, 0.37 * scale, (140, 170, 255), thick, cv2.LINE_AA)

    def _draw_pass_animation(self, canvas: np.ndarray, timestamp: float, scale: float, hud_h: int) -> None:
        """Render green full-screen flash pulse + modern PC checkpoint toast (persistent & enlarged for FINISH)."""
        if self._last_anim_gate is None:
            return
        age = timestamp - self._anim_start_t
        is_finish = self._last_anim_gate >= self.gate_count
        if age < 0.0:
            return
        if (not is_finish) and age > self.pass_anim_duration_s:
            return

        h, w = canvas.shape[:2]

        # 1. Green full-screen flash pulse on gate pass (subtle full-frame tint + bright perimeter glow)
        flash_dur = 0.45 * self.pass_anim_duration_s
        if age < flash_dur:
            ft = age / max(1e-4, flash_dur)  # 0.0 -> 1.0
            flash_fade = (1.0 - ft) * (1.0 - ft)
            flash_col = (65, 245, 125)
            # Subtle full-screen green pulse tint
            tint_alpha = 0.22 * flash_fade
            if tint_alpha > 0.01:
                _blend_rect(canvas, 0, 0, w, h, (35, 195, 75), alpha=tint_alpha)
            # Crisp expanding green border glow around entire screen
            border_t = max(2, int(round((1.0 - ft) * 12.0 * scale)))
            edge_ov = canvas.copy()
            cv2.rectangle(
                edge_ov,
                (border_t // 2, border_t // 2),
                (w - 1 - border_t // 2, h - 1 - border_t // 2),
                flash_col,
                border_t,
            )
            cv2.addWeighted(edge_ov, 0.70 * flash_fade, canvas, 1.0 - 0.70 * flash_fade, 0.0, dst=canvas)

        # 2. Banner opacity & slide envelope (FINISH stays pinned at alpha=1.0 until reset!)
        t = min(1.0, age / self.pass_anim_duration_s)
        if t < 0.14:
            u = t / 0.14
            alpha = u * u * (3.0 - 2.0 * u)
            slide_px = int(round((1.0 - alpha) * 10.0 * scale))
        elif is_finish or t < 0.72:
            alpha = 1.0
            slide_px = 0
        else:
            u = (t - 0.72) / 0.28
            alpha = max(0.0, 1.0 - u * u * (3.0 - 2.0 * u))
            slide_px = -int(round(u * 4.0 * scale))

        if alpha <= 0.02:
            return

        accent = (95, 245, 135) if is_finish else (95, 240, 125)
        top_trim = (255, 225, 65) if is_finish else (225, 185, 35)
        eyebrow = "RACE COMPLETE" if is_finish else "CHECKPOINT"
        headline = f"FINISH  {self.gate_count}/{self.gate_count}" if is_finish else f"GATE {self._last_anim_gate}/{self.gate_count}"
        split_txt = (
            f"TIME  {self._last_anim_split:.2f}s" if (is_finish and self._last_anim_split is not None)
            else f"SPLIT  {self._last_anim_split:.2f}s" if self._last_anim_split is not None
            else ""
        )

        font = cv2.FONT_HERSHEY_SIMPLEX
        if is_finish:
            # Enlarged prominent modern PC finish banner (stays visible until the end)
            f_eye = 0.48 * scale
            f_head = 0.96 * scale
            f_spl = 0.54 * scale
            th_eye = max(1, int(round(1.3 * scale)))
            th_head = max(2, int(round(2.5 * scale)))
            th_spl = max(1, int(round(1.4 * scale)))
            (ew, eh), _ = cv2.getTextSize(eyebrow, font, f_eye, th_eye)
            (hw, hh), _ = cv2.getTextSize(headline, font, f_head, th_head)
            (sw, sh), _ = cv2.getTextSize(split_txt, font, f_spl, th_spl) if split_txt else ((0, 0), 0)

            pad_x = int(round(24 * scale))
            pad_y = int(round(14 * scale))
            stripe_w = max(5, int(round(6 * scale)))
            inner_w = max(ew, hw, sw)
            box_w = stripe_w + pad_x + inner_w + pad_x
            spl_extra = (int(round(10 * scale)) + sh) if split_txt else 0
            box_h = pad_y + eh + int(round(10 * scale)) + hh + spl_extra + pad_y

            bx1 = max(8, (w - box_w) // 2)
            base_y = hud_h + max(int(round(14 * scale)), int(round((h - hud_h - box_h) * 0.28)))
            by1 = max(hud_h + int(round(6 * scale)), base_y - slide_px)
            bx2 = min(w - 8, bx1 + box_w)
            by2 = min(h - 8, by1 + box_h)
            if bx2 <= bx1 + 24 or by2 <= by1 + 24:
                return

            roi = canvas[by1:by2, bx1:bx2]
            toast = roi.copy()
            rw, rh = bx2 - bx1, by2 - by1

            _blend_rect(toast, 0, 0, rw, rh, (12, 18, 26), alpha=0.90)
            cv2.rectangle(toast, (0, 0), (stripe_w, rh), accent, -1)
            cv2.line(toast, (stripe_w, 0), (rw - 1, 0), top_trim, max(2, int(round(2.2 * scale))))
            cv2.rectangle(toast, (0, 0), (rw - 1, rh - 1), (75, 115, 95), max(1, int(round(1.2 * scale))))

            center_x = stripe_w + (rw - stripe_w) // 2
            eye_y = pad_y + eh
            head_y = eye_y + int(round(10 * scale)) + hh
            cv2.putText(toast, eyebrow, (center_x - ew // 2, eye_y), font, f_eye, top_trim, th_eye, cv2.LINE_AA)
            cv2.putText(toast, headline, (center_x - hw // 2, head_y), font, f_head, (245, 252, 255), th_head, cv2.LINE_AA)
            if split_txt:
                spl_y = head_y + int(round(10 * scale)) + sh
                cv2.putText(toast, split_txt, (center_x - sw // 2, spl_y), font, f_spl, (140, 250, 185), th_spl, cv2.LINE_AA)

            cv2.addWeighted(toast, alpha, roi, 1.0 - alpha, 0.0, dst=roi)
            return

        # Compact sleek checkpoint toast for intermediate gates (1..N-1)
        f_eye = 0.33 * scale
        f_head = 0.56 * scale
        f_spl = 0.42 * scale
        th_eye = max(1, int(round(1.0 * scale)))
        th_head = max(1, int(round(1.6 * scale)))
        th_spl = max(1, int(round(1.1 * scale)))

        (ew, eh), _ = cv2.getTextSize(eyebrow, font, f_eye, th_eye)
        (hw, hh), _ = cv2.getTextSize(headline, font, f_head, th_head)
        (sw, sh), _ = cv2.getTextSize(split_txt, font, f_spl, th_spl) if split_txt else ((0, 0), 0)

        left_col_w = max(ew, hw)
        pad_x = int(round(14 * scale))
        pad_y = int(round(7 * scale))
        stripe_w = max(3, int(round(4 * scale)))
        sep_block = (int(round(20 * scale)) + sw) if split_txt else 0
        box_w = stripe_w + pad_x + left_col_w + sep_block + pad_x
        box_h = pad_y + eh + int(round(6 * scale)) + hh + pad_y

        bx1 = max(8, (w - box_w) // 2)
        by1 = max(hud_h + int(round(6 * scale)), hud_h + int(round(10 * scale)) - slide_px)
        bx2 = min(w - 8, bx1 + box_w)
        by2 = min(h - 8, by1 + box_h)
        if bx2 <= bx1 + 20 or by2 <= by1 + 16:
            return

        roi = canvas[by1:by2, bx1:bx2]
        toast = roi.copy()
        rw, rh = bx2 - bx1, by2 - by1

        _blend_rect(toast, 0, 0, rw, rh, (14, 18, 26), alpha=0.88)
        cv2.rectangle(toast, (0, 0), (stripe_w, rh), accent, -1)
        cv2.line(toast, (stripe_w, 0), (rw - 1, 0), top_trim, max(1, int(round(1.5 * scale))))
        cv2.rectangle(toast, (0, 0), (rw - 1, rh - 1), (58, 72, 94), 1)

        tx = stripe_w + pad_x
        eye_y = pad_y + eh
        head_y = eye_y + int(round(6 * scale)) + hh
        cv2.putText(toast, eyebrow, (tx, eye_y), font, f_eye, accent, th_eye, cv2.LINE_AA)
        cv2.putText(toast, headline, (tx, head_y), font, f_head, (242, 248, 255), th_head, cv2.LINE_AA)

        if split_txt:
            sep_x = tx + left_col_w + int(round(10 * scale))
            cv2.line(toast, (sep_x, pad_y), (sep_x, rh - pad_y), (62, 74, 94), max(1, int(round(scale))))
            spl_y = (rh + sh) // 2
            cv2.putText(toast, split_txt, (sep_x + int(round(10 * scale)), spl_y), font, f_spl, (215, 242, 255), th_spl, cv2.LINE_AA)

        cv2.addWeighted(toast, alpha, roi, 1.0 - alpha, 0.0, dst=roi)

    def _draw_world_floor_tiles(
        self,
        canvas: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        *,
        cx_w: float,
        cy_w: float,
        ppm: float,
        mid_u: float,
        mid_v: float,
    ) -> None:
        """Render realistic world-anchored architectural floor tiles inside the minimap viewport."""
        vp_w = x2 - x1
        vp_h = y2 - y1
        if vp_w <= 4 or vp_h <= 4:
            return
        floor_tile = _load_asset("floor_tile")
        if floor_tile is None:
            _blend_rect(canvas, x1, y1, x2, y2, (18, 22, 30), alpha=0.35)
            return

        # One 256x256 tile image contains a 4x4 grid of 33.3cm lab tiles -> 1.333m real-world span
        tile_world_m = 1.333
        scale_tex = ppm * (tile_world_m / float(floor_tile.shape[1]))
        tx_shift = (mid_u - x1) - cy_w * ppm
        ty_shift = (mid_v - y1) + cx_w * ppm
        mat = np.array(
            [[scale_tex, 0.0, tx_shift], [0.0, scale_tex, ty_shift]],
            dtype=np.float32,
        )
        warped = cv2.warpAffine(
            floor_tile,
            mat,
            (vp_w, vp_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP,
        )
        vig = _get_vignette_mask(vp_w, vp_h)
        shaded = np.clip(warped.astype(np.float32) * vig, 0.0, 255.0).astype(np.uint8)
        roi = canvas[y1:y2, x1:x2]
        cv2.addWeighted(shaded, 0.35, roi, 0.65, 0.0, dst=roi)

    def _draw_bottom_right_live_map(
        self,
        canvas: np.ndarray,
        map_snap: MapSnapshot | None,
        *,
        target_gate: int | None,
        gates_passed: int,
        scale: float,
    ) -> None:
        """Render the realistic bottom-right 2D SLAM minimap with real element sprites."""
        h, w = canvas.shape[:2]
        pad = int(round(8 * scale))
        map_sz = max(108, int(round(min(h * 0.43, 152 * scale))))
        hdr_h = int(round(18 * scale))
        x2 = w - pad
        y2 = h - pad
        x1 = x2 - map_sz
        y1 = y2 - map_sz
        vp_y1 = y1 + hdr_h

        # Stage 1-styled map header bar
        _blend_rect(canvas, x1, y1, x2, vp_y1, (12, 15, 22), alpha=0.90)
        font = cv2.FONT_HERSHEY_SIMPLEX
        n_mapped = len(map_snap.gates) if map_snap is not None else 0
        dot_r = max(2, int(round(2.4 * scale)))
        cv2.circle(canvas, (x1 + int(round(8 * scale)), (y1 + vp_y1) // 2), dot_r, (255, 220, 45), -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            "SLAM MAP",
            (x1 + int(round(15 * scale)), y1 + int(round(13 * scale))),
            font,
            0.34 * scale,
            (215, 228, 242),
            1,
            cv2.LINE_AA,
        )
        cnt_lbl = f"{n_mapped}/{self.gate_count}"
        (cw_m, _), _ = cv2.getTextSize(cnt_lbl, font, 0.34 * scale, 1)
        cv2.putText(
            canvas,
            cnt_lbl,
            (x2 - cw_m - int(round(6 * scale)), y1 + int(round(13 * scale))),
            font,
            0.34 * scale,
            (255, 220, 70),
            1,
            cv2.LINE_AA,
        )

        if map_snap is None:
            _blend_rect(canvas, x1, vp_y1, x2, y2, (16, 20, 28), alpha=0.35)
            cv2.line(canvas, (x1, vp_y1), (x2, vp_y1), (225, 185, 35), 1)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (68, 86, 108), 1)
            return

        # Compute auto-fitted bounding box centered on discovered gates + car pose (min span 1.75 m)
        xs = [map_snap.car_x, 0.0] + [g.x_m for g in map_snap.gates.values()]
        ys = [map_snap.car_y, 0.0] + [g.y_m for g in map_snap.gates.values()]
        if map_snap.rival is not None and math.hypot(map_snap.rival.x_m - map_snap.car_x, map_snap.rival.y_m - map_snap.car_y) < 2.2:
            xs.append(map_snap.rival.x_m)
            ys.append(map_snap.rival.y_m)
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        cx_w = 0.5 * (min_x + max_x)
        cy_w = 0.5 * (min_y + max_y)
        span = max(1.75, (max_x - min_x) + 0.58, (max_y - min_y) + 0.58)

        vp_w = x2 - x1
        vp_h = y2 - vp_y1
        inner_pad = int(round(12 * scale))
        usable = max(24, min(vp_w, vp_h) - inner_pad)
        ppm = usable / span
        mid_u = x1 + vp_w * 0.5
        mid_v = vp_y1 + vp_h * 0.5
        clip_rect = (x1 + 1, vp_y1 + 1, x2 - 1, y2 - 1)

        def _w2m(wx: float, wy: float) -> tuple[int, int]:
            # World +X points UP (-v), world +Y points RIGHT (+u)
            u = int(round(mid_u + (wy - cy_w) * ppm))
            v = int(round(mid_v - (wx - cx_w) * ppm))
            return (max(x1 + 2, min(x2 - 2, u)), max(vp_y1 + 2, min(y2 - 2, v)))

        def _w2m_f(wx: float, wy: float) -> tuple[float, float]:
            return (mid_u + (wy - cy_w) * ppm, mid_v - (wx - cx_w) * ppm)

        # 1. Realistic world-anchored tiled arena floor texture
        self._draw_world_floor_tiles(
            canvas, x1 + 1, vp_y1 + 1, x2 - 1, y2 - 1, cx_w=cx_w, cy_w=cy_w, ppm=ppm, mid_u=mid_u, mid_v=mid_v
        )

        # 2. Realistic top-down starting grid launch pad at world origin (0, 0)
        ou, ov = _w2m_f(0.0, 0.0)
        start_sprite = _load_asset("start_pad")
        if start_sprite is not None:
            pad_w = max(14.0, min(28.0 * scale, 0.22 * ppm))
            pad_h = pad_w * (float(start_sprite.shape[0]) / max(1.0, float(start_sprite.shape[1])))
            _blit_rotated_bgra(
                canvas,
                start_sprite,
                "start_pad",
                ou,
                ov,
                0.0,
                pad_w,
                pad_h,
                shadow_alpha=0.0,
                opacity=0.82,
                clip_rect=clip_rect,
            )
        else:
            cv2.drawMarker(canvas, (int(round(ou)), int(round(ov))), (95, 115, 140), cv2.MARKER_CROSS, max(4, int(round(6 * scale))), 1)

        # 3. Sleek motorsport racing-line trajectory trail
        if len(map_snap.trail_xy) >= 2:
            pts = np.array([_w2m(px, py) for px, py in map_snap.trail_xy], dtype=np.int32)
            # Soft outer glow pass + crisp cyan inner line
            trail_layer = canvas[vp_y1 + 1 : y2 - 1, x1 + 1 : x2 - 1].copy()
            pts_local = pts - np.array([[x1 + 1, vp_y1 + 1]], dtype=np.int32)
            cv2.polylines(trail_layer, [pts_local], False, (205, 165, 35), max(2, int(round(3.0 * scale))), cv2.LINE_AA)
            cv2.addWeighted(
                trail_layer,
                0.42,
                canvas[vp_y1 + 1 : y2 - 1, x1 + 1 : x2 - 1],
                0.58,
                0.0,
                dst=canvas[vp_y1 + 1 : y2 - 1, x1 + 1 : x2 - 1],
            )
            cv2.polylines(canvas, [pts], False, (255, 225, 95), max(1, int(round(1.2 * scale))), cv2.LINE_AA)

        # 4. Realistic top-down gate arch sprites (with checkered finish gantry for final gate)
        finish_sprite = _load_asset("gate_finish")
        gate_w_px = max(23.0 * scale, min(38.0 * scale, 0.34 * ppm))

        for gid in sorted(map_snap.gates):
            g = map_snap.gates[gid]
            gu, gv = _w2m_f(g.x_m, g.y_m)
            fx, fy = math.cos(g.yaw_rad), math.sin(g.yaw_rad)
            is_passed = (g.passed_time is not None) or (gid <= gates_passed)
            is_target = (gid == target_gate)
            is_finish = (gid >= self.gate_count)

            # Subtle targeting highlight halo beneath active target gate
            if is_target:
                hl_r = max(10, int(round(gate_w_px * 0.48)))
                hx1, hy1 = max(clip_rect[0], int(round(gu)) - hl_r), max(clip_rect[1], int(round(gv)) - hl_r)
                hx2, hy2 = min(clip_rect[2], int(round(gu)) + hl_r), min(clip_rect[3], int(round(gv)) + hl_r)
                if hx2 > hx1 and hy2 > hy1:
                    h_roi = canvas[hy1:hy2, hx1:hx2]
                    h_ov = h_roi.copy()
                    cv2.circle(h_ov, (int(round(gu)) - hx1, int(round(gv)) - hy1), hl_r, (255, 215, 45), -1, cv2.LINE_AA)
                    cv2.addWeighted(h_ov, 0.20, h_roi, 0.80, 0.0, dst=h_roi)

            # Forward passage direction chevron arrow
            arrow_col = (95, 240, 125) if is_passed else (255, 225, 65) if is_target else (180, 200, 220)
            tip_px = _w2m(g.x_m + 0.14 * fx, g.y_m + 0.14 * fy)
            cv2.arrowedLine(
                canvas,
                (int(round(gu)), int(round(gv))),
                tip_px,
                arrow_col,
                max(1, int(round(1.2 * scale))),
                cv2.LINE_AA,
                tipLength=0.45,
            )

            # Blit realistic top-down gate arch sprite (rotated so bar spans perpendicular to gate forward)
            rot_deg_ccw = -math.degrees(g.yaw_rad)
            sprite: np.ndarray | None = None
            cid = ""
            if is_finish and finish_sprite is not None:
                sprite = finish_sprite
                cid = "gate_finish"
            else:
                st_key: GateSpriteStatus = "passed" if is_passed else ("target" if is_target else "upcoming")
                sprite = _get_tinted_gate_sprite(st_key)
                cid = f"gate_arch_{st_key}"

            if sprite is not None:
                aspect = float(sprite.shape[0]) / max(1.0, float(sprite.shape[1]))
                gate_h_px = max(5.5 * scale, gate_w_px * aspect * 1.30)
                _blit_rotated_bgra(
                    canvas,
                    sprite,
                    cid,
                    gu,
                    gv,
                    rot_deg_ccw,
                    gate_w_px,
                    gate_h_px,
                    shadow_alpha=0.52,
                    opacity=1.0,
                    clip_rect=clip_rect,
                )
            else:
                rx, ry = -math.sin(g.yaw_rad), math.cos(g.yaw_rad)
                p1 = _w2m(g.x_m - 0.13 * rx, g.y_m - 0.13 * ry)
                p2 = _w2m(g.x_m + 0.13 * rx, g.y_m + 0.13 * ry)
                cv2.line(canvas, p1, p2, arrow_col, max(2, int(round(2.5 * scale))), cv2.LINE_AA)

            # Compact dark-pill gate number badge cleanly offset behind the arch
            lbl = str(gid)
            f_num = 0.29 * scale
            (tw, th), _ = cv2.getTextSize(lbl, font, f_num, 1)
            bx_c = int(round(gu - math.sin(g.yaw_rad) * 10.0 * scale))
            by_c = int(round(gv + math.cos(g.yaw_rad) * 10.0 * scale))
            bx_c = max(clip_rect[0] + tw // 2 + 3, min(clip_rect[2] - tw // 2 - 3, bx_c))
            by_c = max(clip_rect[1] + th + 3, min(clip_rect[3] - 3, by_c))
            pill_border = (95, 240, 125) if is_passed else (255, 220, 45) if is_target else (95, 112, 134)
            _blend_rect(canvas, bx_c - tw // 2 - 2, by_c - th - 2, bx_c + tw // 2 + 2, by_c + 2, (12, 16, 22), alpha=0.84)
            cv2.rectangle(canvas, (bx_c - tw // 2 - 2, by_c - th - 2), (bx_c + tw // 2 + 2, by_c + 2), pill_border, 1)
            cv2.putText(canvas, lbl, (bx_c - tw // 2, by_c), font, f_num, (242, 248, 255), 1, cv2.LINE_AA)

        # 5. Soft translucent camera FOV beam cone + photographic top-down Ego RC Car sprite
        car_u, car_v = _w2m(map_snap.car_x, map_snap.car_y)
        ch = map_snap.car_heading
        fov_h = math.radians(44.0)
        cone_l = _w2m(map_snap.car_x + 0.48 * math.cos(ch - fov_h), map_snap.car_y + 0.48 * math.sin(ch - fov_h))
        cone_r = _w2m(map_snap.car_x + 0.48 * math.cos(ch + fov_h), map_snap.car_y + 0.48 * math.sin(ch + fov_h))
        vp_roi = canvas[vp_y1 + 1 : y2 - 1, x1 + 1 : x2 - 1]
        cone_ov = vp_roi.copy()
        cone_pts = np.array(
            [(car_u - (x1 + 1), car_v - (vp_y1 + 1)), (cone_l[0] - (x1 + 1), cone_l[1] - (vp_y1 + 1)), (cone_r[0] - (x1 + 1), cone_r[1] - (vp_y1 + 1))],
            dtype=np.int32,
        )
        cv2.fillConvexPoly(cone_ov, cone_pts, (255, 220, 95), cv2.LINE_AA)
        cv2.addWeighted(cone_ov, 0.16, vp_roi, 0.84, 0.0, dst=vp_roi)

        mini_car_len = max(18.0, min(28.0 * scale, 21.0 * scale))
        mini_car_wid = mini_car_len * (3.0 / 6.5)

        # 6. Photographic top-down Rival RC Car sprite (tinted crimson red!) when detected
        if map_snap.rival is not None:
            rv = map_snap.rival
            ru, rv_px = _w2m(rv.x_m, rv.y_m)
            # Estimate rival heading smoothly from motion vector (fallback: align with target gate or ego)
            if self._prev_rival_xy is not None:
                dx_r = rv.x_m - self._prev_rival_xy[0]
                dy_r = rv.y_m - self._prev_rival_xy[1]
                if math.hypot(dx_r, dy_r) > 0.015:
                    est_h = math.atan2(dy_r, dx_r)
                    if self._rival_heading_rad is None:
                        self._rival_heading_rad = est_h
                    else:
                        dh = (est_h - self._rival_heading_rad + math.pi) % (2.0 * math.pi) - math.pi
                        self._rival_heading_rad += 0.35 * dh
            self._prev_rival_xy = (rv.x_m, rv.y_m)
            r_heading = self._rival_heading_rad
            if r_heading is None:
                if target_gate is not None and target_gate in map_snap.gates:
                    tg = map_snap.gates[target_gate]
                    r_heading = math.atan2(tg.y_m - rv.y_m, tg.x_m - rv.x_m)
                else:
                    r_heading = ch

            fade = 1.0 if rv.live else max(0.35, 1.0 - (rv.age_s / 1.2))
            if rv.live:
                _draw_dashed_line(
                    canvas,
                    (car_u, car_v),
                    (ru, rv_px),
                    (75, 105, 225),
                    1,
                    dash_len=4.0 * scale,
                    gap_len=3.5 * scale,
                )

            ring_r = max(8, int(round(10.5 * scale)))
            ring_col = (int(round(65 * fade)), int(round(115 * fade)), int(round(255 * fade)))
            cv2.circle(canvas, (ru, rv_px), ring_r, ring_col, 1, cv2.LINE_AA)

            drew_rival = draw_car_top_sprite(
                canvas,
                float(ru),
                float(rv_px),
                r_heading - (math.pi * 0.5),
                mini_car_len,
                mini_car_wid,
                tint_bgr=(45, 72, 238),
                shadow_alpha=0.45 * fade,
            )
            if not drew_rival:
                cv2.circle(canvas, (ru, rv_px), max(3, int(round(3.5 * scale))), (45, 85, 255), -1, cv2.LINE_AA)
            r_tag = "R" if rv.live else "R?"
            cv2.putText(
                canvas,
                r_tag,
                (min(clip_rect[2] - 10, ru + ring_r), max(clip_rect[1] + 8, rv_px - 2)),
                font,
                0.29 * scale,
                (145, 185, 255),
                1,
                cv2.LINE_AA,
            )
        else:
            self._prev_rival_xy = None
            self._rival_heading_rad = None

        # Draw Ego Car on top of trail & cone
        drew_car = draw_car_top_sprite(
            canvas,
            float(car_u),
            float(car_v),
            ch - (math.pi * 0.5),
            mini_car_len,
            mini_car_wid,
            tint_bgr=None,
            shadow_alpha=0.48,
        )
        if not drew_car:
            nose = _w2m(map_snap.car_x + 0.11 * math.cos(ch), map_snap.car_y + 0.11 * math.sin(ch))
            cv2.circle(canvas, (car_u, car_v), max(3, int(round(3.5 * scale))), (45, 145, 255), -1, cv2.LINE_AA)
            cv2.line(canvas, (car_u, car_v), nose, (255, 255, 255), 1, cv2.LINE_AA)

        # 7. Crisp Stage 1 outer frame + cyan header accent hairline + corner ticks
        cv2.line(canvas, (x1, vp_y1), (x2, vp_y1), (225, 185, 35), max(1, int(round(1.4 * scale))))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (68, 86, 108), 1)
        ct = max(5, int(round(7 * scale)))
        accent_c = (255, 220, 60)
        cv2.line(canvas, (x1, y2), (x1 + ct, y2), accent_c, max(1, int(round(1.5 * scale))))
        cv2.line(canvas, (x1, y2), (x1, y2 - ct), accent_c, max(1, int(round(1.5 * scale))))
        cv2.line(canvas, (x2, y2), (x2 - ct, y2), accent_c, max(1, int(round(1.5 * scale))))
        cv2.line(canvas, (x2, y2), (x2, y2 - ct), accent_c, max(1, int(round(1.5 * scale))))

    def render(
        self,
        frame: Frame,
        perception: GatePerceptionState,
        command: ControlCommand,
        *,
        map_snapshot: MapSnapshot | None = None,
        decision: GateControlDecision | None = None,
        target_gate: int | None = None,
        gates_passed: int = 0,
        ctrl_mode: str = "MANUAL",
        traffic_light_color: str | None = None,
        measured_fps: float = 0.0,
        mode: str = "GATES",
        elapsed_time: float = 0.0,
        just_passed_gate: int | None = None,
        split_time_s: float | None = None,
        car_name: str | None = None,
        wifi_last4: str | None = None,
    ) -> np.ndarray:
        """Render complete Stage 1-styled modern PC racing overlay without mutating input frame."""
        canvas = frame.image.copy()
        h = canvas.shape[0]
        scale = max(0.75, h / 360.0)

        # Auto-reset gate pass deduplication if playback timestamp jumps backward (e.g. looped video)
        if self._last_render_ts >= 0.0 and frame.timestamp < self._last_render_ts - 0.5:
            self._announced_gates.clear()
        self._last_render_ts = float(frame.timestamp)

        if decision is not None:
            eff_passed = max(int(decision.gates_passed), int(gates_passed))
            if eff_passed >= self.gate_count:
                eff_target = None
            elif int(gates_passed) > int(decision.gates_passed) and target_gate is not None:
                eff_target = target_gate
            else:
                eff_target = decision.target_gate
            eff_ctrl_mode = decision.mode
        else:
            eff_target = target_gate
            eff_passed = int(gates_passed)
            eff_ctrl_mode = ctrl_mode

        eff_tl = traffic_light_color or perception.traffic_light.debounced_color

        # Deduplicated gate-pass trigger: accept first arrival (ground truth OR controller), never double-fire!
        if just_passed_gate is not None:
            self.trigger_pass_animation(just_passed_gate, frame.timestamp, split_time=split_time_s)
        if decision is not None and decision.just_passed_gate is not None:
            self.trigger_pass_animation(
                decision.just_passed_gate,
                frame.timestamp,
                split_time=decision.last_split_time_s,
            )
        if eff_passed >= self.gate_count and self._last_anim_gate != self.gate_count:
            fin_split = split_time_s if split_time_s is not None else (
                decision.last_split_time_s if decision is not None else None
            )
            self.trigger_pass_animation(self.gate_count, frame.timestamp, split_time=fin_split)

        hud_h = int(round(82 * scale))
        self._draw_ar_detections(canvas, perception, eff_target, scale, hud_h)
        hud_h = self._draw_top_hud(
            canvas,
            frame=frame,
            perception=perception,
            command=command,
            mode_text=mode,
            ctrl_mode=eff_ctrl_mode,
            target_gate=eff_target,
            gates_passed=eff_passed,
            elapsed_time=elapsed_time,
            fps=measured_fps,
            traffic_light_color=eff_tl,
            car_name=car_name,
            wifi_last4=wifi_last4,
            scale=scale,
        )
        self._draw_pass_animation(canvas, frame.timestamp, scale, hud_h)
        self._draw_bottom_right_live_map(
            canvas,
            map_snapshot,
            target_gate=eff_target,
            gates_passed=eff_passed,
            scale=scale,
        )
        return canvas
