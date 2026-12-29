"""Arcade racing HUD overlay + bottom-right live 2D discovered-gate minimap for Phase 2 (M9.5)."""

from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np

from src.autonomy.gate_controller import GateControlDecision
from src.autonomy.gate_mapper import MapSnapshot
from src.autonomy.gate_perception import GatePerceptionState
from src.core.models import WHEEL_CENTER, ControlCommand, Frame
from src.simulator.track import draw_car_top_sprite
from src.telemetry.overlay import _blend_rect


class GateOverlayRenderer:
    """Renders Phase 2 arcade gate-racing HUD, AR marker reticles, gate-pass burst, and bottom-right 2D map."""

    def __init__(
        self,
        *,
        gate_count: int = 10,
        pass_anim_duration_s: float = 0.80,
    ) -> None:
        self.gate_count = max(1, int(gate_count))
        self.pass_anim_duration_s = max(0.2, float(pass_anim_duration_s))
        self._last_anim_gate: int | None = None
        self._last_anim_split: float | None = None
        self._anim_start_t: float = -10.0

    def reset(self) -> None:
        self._last_anim_gate = None
        self._last_anim_split = None
        self._anim_start_t = -10.0

    def trigger_pass_animation(self, gate_number: int, timestamp: float, split_time: float | None = None) -> None:
        self._last_anim_gate = int(gate_number)
        self._last_anim_split = split_time
        self._anim_start_t = float(timestamp)

    def _draw_ar_detections(
        self,
        canvas: np.ndarray,
        perception: GatePerceptionState,
        target_gate: int | None,
        scale: float,
    ) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        thick = max(1, int(round(1.4 * scale)))

        # Draw subtle boxes on background mapped gates + bright glowing reticle on target gate
        for obs in perception.observations:
            is_target = (obs.gate_number == target_gate)
            x1, y1, x2, y2 = obs.bbox_px
            h, w = canvas.shape[:2]
            x1, y1 = max(0, x1 - 4), max(0, y1 - 4)
            x2, y2 = min(w - 1, x2 + 4), min(h - 1, y2 + 4)

            if is_target:
                col = (0, 245, 255) if obs.side == "front" else (55, 130, 255)
                # Corner-bracket reticle around target gate markers
                blen = max(8, int(round(14 * scale)))
                cv2.line(canvas, (x1, y1), (min(x2, x1 + blen), y1), col, thick + 1, cv2.LINE_AA)
                cv2.line(canvas, (x1, y1), (x1, min(y2, y1 + blen)), col, thick + 1, cv2.LINE_AA)
                cv2.line(canvas, (x2, y1), (max(x1, x2 - blen), y1), col, thick + 1, cv2.LINE_AA)
                cv2.line(canvas, (x2, y1), (x2, min(y2, y1 + blen)), col, thick + 1, cv2.LINE_AA)
                cv2.line(canvas, (x1, y2), (min(x2, x1 + blen), y2), col, thick + 1, cv2.LINE_AA)
                cv2.line(canvas, (x1, y2), (x1, max(y1, y2 - blen)), col, thick + 1, cv2.LINE_AA)
                cv2.line(canvas, (x2, y2), (max(x1, x2 - blen), y2), col, thick + 1, cv2.LINE_AA)
                cv2.line(canvas, (x2, y2), (x2, max(y1, y2 - blen)), col, thick + 1, cv2.LINE_AA)

                # Projected gate opening center crosshair
                cx, cy = int(round(obs.center_px[0])), int(round(obs.center_px[1]))
                if 0 <= cx < w and 0 <= cy < h:
                    r = max(5, int(round(8 * scale)))
                    cv2.circle(canvas, (cx, cy), r, col, thick, cv2.LINE_AA)
                    cv2.line(canvas, (cx - r - 3, cy), (cx + r + 3, cy), col, 1, cv2.LINE_AA)
                    cv2.line(canvas, (cx, cy - r - 3), (cx, cy + r + 3), col, 1, cv2.LINE_AA)

                tag = f"G{obs.gate_number} {obs.distance_m * 100:.0f}cm {math.degrees(obs.bearing_rad):+.0f}deg"
                if obs.side == "back":
                    tag += " [BACK]"
                ty = max(int(round(46 * scale)), y1 - 6)
                (tw, th), _ = cv2.getTextSize(tag, font, 0.44 * scale, thick)
                _blend_rect(canvas, x1, ty - th - 4, x1 + tw + 8, ty + 3, (12, 18, 26), alpha=0.75)
                cv2.putText(canvas, tag, (x1 + 4, ty), font, 0.44 * scale, col, thick, cv2.LINE_AA)
            else:
                # Subtle cyan/slate badge for background gates being mapped into SLAM
                bg_col = (180, 215, 130)
                cv2.rectangle(canvas, (x1, y1), (x2, y2), bg_col, 1, cv2.LINE_AA)
                lbl = f"G{obs.gate_number} {obs.distance_m * 100:.0f}cm"
                ty = max(int(round(44 * scale)), y1 - 4)
                cv2.putText(canvas, lbl, (x1, ty), font, 0.36 * scale, bg_col, 1, cv2.LINE_AA)

        # Highlight ArUco #60 traffic light anchor + detected lamp centers
        tl = perception.traffic_light
        if tl.anchor_detected and tl.anchor_corners_px is not None:
            pts = np.round(tl.anchor_corners_px).astype(np.int32)
            tl_col = (
                (55, 245, 75) if tl.debounced_color == "green"
                else (35, 220, 255) if tl.debounced_color == "yellow"
                else (50, 60, 255) if tl.debounced_color == "red"
                else (170, 180, 195)
            )
            cv2.polylines(canvas, [pts], True, tl_col, thick + 1, cv2.LINE_AA)
            for lname, (lx, ly) in tl.lamp_centers_px.items():
                if lname == tl.raw_color:
                    cv2.circle(canvas, (lx, ly), max(4, int(round(6 * scale))), tl_col, thick, cv2.LINE_AA)
            tx = int(np.min(pts[:, 0]))
            ty = max(int(round(44 * scale)), int(np.min(pts[:, 1])) - 5)
            cv2.putText(canvas, f"TL:{tl.debounced_color.upper()}", (tx, ty), font, 0.40 * scale, tl_col, thick, cv2.LINE_AA)

        # Highlight detected rival RC car (M11.1)
        rival = perception.rival
        if rival.detected and rival.bbox_px is not None:
            rx1, ry1, rx2, ry2 = rival.bbox_px
            r_col = (40, 95, 255)  # Bright racing orange-red warning box
            cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), r_col, thick + 1, cv2.LINE_AA)
            rlbl = f"RIVAL {rival.distance_m * 100:.0f}cm"
            if rival.source == "aruco" and rival.marker_id is not None:
                rlbl += f" #{rival.marker_id}"
            rty = max(int(round(44 * scale)), ry1 - 5)
            (rtw, rth), _ = cv2.getTextSize(rlbl, font, 0.38 * scale, thick)
            _blend_rect(canvas, rx1, rty - rth - 3, rx1 + rtw + 6, rty + 2, (20, 14, 42), alpha=0.78)
            cv2.putText(canvas, rlbl, (rx1 + 3, rty), font, 0.38 * scale, r_col, thick, cv2.LINE_AA)

    def _draw_top_bar(
        self,
        canvas: np.ndarray,
        *,
        mode_text: str,
        ctrl_mode: str,
        target_gate: int | None,
        gates_passed: int,
        elapsed_time: float,
        fps: float,
        traffic_light_color: str,
        scale: float,
    ) -> None:
        h, w = canvas.shape[:2]
        bar_h = int(round(34 * scale))
        _blend_rect(canvas, 0, 0, w, bar_h, (14, 18, 26), alpha=0.78)
        cv2.line(canvas, (0, bar_h), (w, bar_h), (52, 66, 86), 1)

        font = cv2.FONT_HERSHEY_SIMPLEX
        pad = int(round(8 * scale))
        ty = int(round(22 * scale))
        thick = max(1, int(round(1.2 * scale)))

        # Left: Mode + State chip
        state_col = (
            (55, 240, 95) if ctrl_mode == "FINISH"
            else (40, 95, 255) if ctrl_mode == "STUCK_RECOVERY"
            else (245, 130, 255) if ctrl_mode == "SEARCH_REVERSE"
            else (35, 220, 255) if ctrl_mode == "COMMIT_PASS"
            else (50, 75, 255) if ctrl_mode == "WAIT_GREEN"
            else (90, 235, 155)
        )
        left_txt = f"{mode_text} | {ctrl_mode}"
        cv2.putText(canvas, left_txt, (pad, ty), font, 0.43 * scale, state_col, thick, cv2.LINE_AA)

        # Center: 10-gate segmented progress strip
        seg_total_w = int(round(170 * scale))
        seg_x0 = (w - seg_total_w) // 2
        seg_y1 = int(round(7 * scale))
        seg_y2 = int(round(17 * scale))
        gap = max(2, int(round(2.5 * scale)))
        n = self.gate_count
        seg_w = max(4, (seg_total_w - gap * (n - 1)) // n)
        for i in range(n):
            g_num = i + 1
            sx1 = seg_x0 + i * (seg_w + gap)
            sx2 = sx1 + seg_w
            if g_num <= gates_passed:
                col = (60, 230, 95)
            elif g_num == target_gate:
                col = (25, 225, 255)
            else:
                col = (52, 60, 74)
            cv2.rectangle(canvas, (sx1, seg_y1), (sx2, seg_y2), col, -1)

        prog_lbl = f"GATES {gates_passed}/{n}" if target_gate is not None else f"FINISH {n}/{n}"
        (pw, _), _ = cv2.getTextSize(prog_lbl, font, 0.36 * scale, 1)
        cv2.putText(canvas, prog_lbl, ((w - pw) // 2, int(round(30 * scale))), font, 0.36 * scale, (225, 232, 242), 1, cv2.LINE_AA)

        # Right: Traffic light dot + Timer + FPS
        right_txt = f"{elapsed_time:5.1f}s | {fps:4.1f} FPS"
        (rw, _), _ = cv2.getTextSize(right_txt, font, 0.42 * scale, thick)
        rx = w - rw - pad
        cv2.putText(canvas, right_txt, (rx, ty), font, 0.42 * scale, (220, 228, 240), thick, cv2.LINE_AA)

        tl_col = (
            (55, 240, 80) if traffic_light_color == "green"
            else (30, 225, 255) if traffic_light_color == "yellow"
            else (50, 55, 255) if traffic_light_color == "red"
            else (110, 120, 136)
        )
        cv2.circle(canvas, (rx - int(round(14 * scale)), int(round(17 * scale))), max(4, int(round(5 * scale))), tl_col, -1, cv2.LINE_AA)

    def _draw_pass_animation(self, canvas: np.ndarray, timestamp: float, scale: float) -> None:
        """Render an arcade racing burst ('+GATE k/10 ✓' + split time) when passing under a gate."""
        if self._last_anim_gate is None:
            return
        age = timestamp - self._anim_start_t
        if age < 0.0 or age > self.pass_anim_duration_s:
            return

        h, w = canvas.shape[:2]
        t = age / self.pass_anim_duration_s  # 0.0 -> 1.0
        fade = max(0.0, min(1.0, (1.0 - t) * 1.45))

        # 1. Expanding neon cyan/green screen-edge flash pulse
        if t < 0.45:
            border_t = max(2, int(round((1.0 - t / 0.45) * 10 * scale)))
            flash_col = (60, 245, 130) if self._last_anim_gate < self.gate_count else (35, 225, 255)
            overlay = canvas.copy()
            cv2.rectangle(overlay, (border_t // 2, border_t // 2), (w - 1 - border_t // 2, h - 1 - border_t // 2), flash_col, border_t)
            cv2.addWeighted(overlay, 0.65 * fade, canvas, 1.0 - 0.65 * fade, 0.0, dst=canvas)

        # 2. Floating arcade banner rising gently near upper-center
        banner_y = int(round(h * (0.28 - 0.06 * t)))
        title = (
            f"FINISH! {self.gate_count}/{self.gate_count}"
            if self._last_anim_gate >= self.gate_count
            else f"+GATE {self._last_anim_gate}/{self.gate_count} PASSED!"
        )
        split_txt = f"SPLIT {self._last_anim_split:.2f}s" if self._last_anim_split is not None else ""

        font = cv2.FONT_HERSHEY_SIMPLEX
        f_title = (0.82 + 0.14 * (1.0 - min(1.0, t * 2.5))) * scale
        th_title = max(2, int(round(2.4 * scale)))
        (tw, th), _ = cv2.getTextSize(title, font, f_title, th_title)
        box_w = tw + int(round(36 * scale))
        box_h = th + (int(round(34 * scale)) if split_txt else int(round(20 * scale)))
        bx1 = max(8, (w - box_w) // 2)
        by1 = max(int(round(38 * scale)), banner_y - box_h // 2)
        bx2 = min(w - 8, bx1 + box_w)
        by2 = min(h - 8, by1 + box_h)

        _blend_rect(canvas, bx1, by1, bx2, by2, (16, 42, 30), alpha=0.78 * fade)
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (65, 250, 145), max(1, int(round(2 * scale))), cv2.LINE_AA)

        tx = (bx1 + bx2 - tw) // 2
        ty = by1 + th + int(round(10 * scale))
        cv2.putText(canvas, title, (tx, ty), font, f_title, (140, 255, 190), th_title, cv2.LINE_AA)

        if split_txt:
            (sw, _), _ = cv2.getTextSize(split_txt, font, 0.46 * scale, max(1, int(round(1.3 * scale))))
            cv2.putText(
                canvas,
                split_txt,
                ((bx1 + bx2 - sw) // 2, by2 - int(round(8 * scale))),
                font,
                0.46 * scale,
                (190, 245, 255),
                max(1, int(round(1.3 * scale))),
                cv2.LINE_AA,
            )

    def _draw_bottom_left_gauges(
        self,
        canvas: np.ndarray,
        cmd: ControlCommand,
        scale: float,
    ) -> None:
        h, w = canvas.shape[:2]
        pad = int(round(8 * scale))
        panel_w = int(round(176 * scale))
        panel_h = int(round(56 * scale))
        x1 = pad
        y1 = h - panel_h - pad
        x2 = x1 + panel_w
        y2 = y1 + panel_h

        _blend_rect(canvas, x1, y1, x2, y2, (14, 18, 26), alpha=0.76)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (55, 68, 88), 1)

        font = cv2.FONT_HERSHEY_SIMPLEX
        in_pad = int(round(8 * scale))

        # Steering bar
        st_lbl = f"STEER {cmd.wheel:4.0f}%"
        cv2.putText(canvas, st_lbl, (x1 + in_pad, y1 + int(round(14 * scale))), font, 0.36 * scale, (185, 200, 220), 1, cv2.LINE_AA)
        bar_x1 = x1 + in_pad
        bar_x2 = x2 - in_pad
        st_y = y1 + int(round(21 * scale))
        cv2.line(canvas, (bar_x1, st_y), (bar_x2, st_y), (55, 65, 82), max(3, int(round(4 * scale))))
        mid_x = (bar_x1 + bar_x2) // 2
        knob_x = int(round(bar_x1 + (cmd.wheel / 100.0) * (bar_x2 - bar_x1)))
        cv2.line(canvas, (mid_x, st_y), (knob_x, st_y), (0, 230, 255), max(3, int(round(4 * scale))))
        cv2.circle(canvas, (knob_x, st_y), max(3, int(round(4 * scale))), (240, 248, 255), -1, cv2.LINE_AA)

        # Throttle / Reverse bar
        is_rev = cmd.speed < -0.5
        sp_col = (245, 130, 255) if is_rev else (85, 235, 120) if cmd.speed > 0.5 else (150, 160, 175)
        sp_lbl = f"REV {cmd.speed:+5.0f}%" if is_rev else f"GAS {cmd.speed:4.0f}%"
        cv2.putText(canvas, sp_lbl, (x1 + in_pad, y1 + int(round(39 * scale))), font, 0.36 * scale, sp_col, 1, cv2.LINE_AA)
        sp_y = y1 + int(round(46 * scale))
        cv2.line(canvas, (bar_x1, sp_y), (bar_x2, sp_y), (55, 65, 82), max(3, int(round(4 * scale))))
        fill_x = int(round(bar_x1 + (min(100.0, abs(cmd.speed)) / 100.0) * (bar_x2 - bar_x1)))
        if fill_x > bar_x1:
            cv2.line(canvas, (bar_x1, sp_y), (fill_x, sp_y), sp_col, max(3, int(round(4 * scale))))

    def _draw_bottom_right_live_map(
        self,
        canvas: np.ndarray,
        map_snap: MapSnapshot | None,
        *,
        target_gate: int | None,
        gates_passed: int,
        scale: float,
    ) -> None:
        """Render the live 2D discovered-gate SLAM minimap in the bottom-right corner of the overlay."""
        h, w = canvas.shape[:2]
        pad = int(round(8 * scale))
        map_sz = max(92, int(round(min(h * 0.36, 132 * scale))))
        x2 = w - pad
        y2 = h - pad
        x1 = x2 - map_sz
        y1 = y2 - map_sz

        _blend_rect(canvas, x1, y1, x2, y2, (12, 16, 24), alpha=0.74)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (72, 92, 118), 1)

        font = cv2.FONT_HERSHEY_SIMPLEX
        n_mapped = len(map_snap.gates) if map_snap is not None else 0
        cv2.putText(
            canvas,
            f"MAP {n_mapped}/{self.gate_count}",
            (x1 + int(round(5 * scale)), y1 + int(round(12 * scale))),
            font,
            0.34 * scale,
            (175, 205, 235),
            1,
            cv2.LINE_AA,
        )

        if map_snap is None:
            return

        # Compute auto-fitted bounding box centered on discovered gates + car pose (min span 1.8 m)
        xs = [map_snap.car_x, 0.0] + [g.x_m for g in map_snap.gates.values()]
        ys = [map_snap.car_y, 0.0] + [g.y_m for g in map_snap.gates.values()]
        if map_snap.rival is not None and math.hypot(map_snap.rival.x_m - map_snap.car_x, map_snap.rival.y_m - map_snap.car_y) < 2.2:
            xs.append(map_snap.rival.x_m)
            ys.append(map_snap.rival.y_m)
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        cx_w = 0.5 * (min_x + max_x)
        cy_w = 0.5 * (min_y + max_y)
        span = max(1.8, (max_x - min_x) + 0.55, (max_y - min_y) + 0.55)

        inner_pad = int(round(14 * scale))
        usable = max(20, map_sz - inner_pad - int(round(8 * scale)))
        ppm = usable / span
        mid_u = x1 + map_sz * 0.5
        mid_v = y1 + int(round(12 * scale)) + usable * 0.5

        def _w2m(wx: float, wy: float) -> tuple[int, int]:
            # Map ego-start +X upward or right: put +X UP so map aligns naturally with forward driving!
            # When heading=0 (+X), car points UP (-v), +Y (right) points RIGHT (+u)!
            u = int(round(mid_u + (wy - cy_w) * ppm))
            v = int(round(mid_v - (wx - cx_w) * ppm))
            return (max(x1 + 3, min(x2 - 3, u)), max(y1 + int(round(14 * scale)), min(y2 - 3, v)))

        # Subtle origin crosshair
        ox, oy = _w2m(0.0, 0.0)
        cv2.drawMarker(canvas, (ox, oy), (65, 78, 96), cv2.MARKER_CROSS, max(4, int(round(6 * scale))), 1)

        # Car trajectory trail
        if len(map_snap.trail_xy) >= 2:
            pts = np.array([_w2m(px, py) for px, py in map_snap.trail_xy], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, (95, 130, 175), 1, cv2.LINE_AA)

        # Draw each discovered gate as an oriented bar + forward arrow + number
        half_w_m = 0.13
        for gid in sorted(map_snap.gates):
            g = map_snap.gates[gid]
            rx, ry = -math.sin(g.yaw_rad), math.cos(g.yaw_rad)
            fx, fy = math.cos(g.yaw_rad), math.sin(g.yaw_rad)
            p1 = _w2m(g.x_m - half_w_m * rx, g.y_m - half_w_m * ry)
            p2 = _w2m(g.x_m + half_w_m * rx, g.y_m + half_w_m * ry)
            gc = _w2m(g.x_m, g.y_m)
            gtip = _w2m(g.x_m + 0.12 * fx, g.y_m + 0.12 * fy)

            if g.passed_time is not None or gid <= gates_passed:
                g_col = (65, 225, 100)    # Passed = green
            elif gid == target_gate:
                g_col = (25, 225, 255)    # Current target = bright yellow-cyan
            else:
                g_col = (205, 180, 110)   # Discovered ahead in background = warm gold

            cv2.line(canvas, p1, p2, g_col, max(2, int(round(2.5 * scale))), cv2.LINE_AA)
            cv2.line(canvas, gc, gtip, g_col, 1, cv2.LINE_AA)
            cv2.putText(canvas, str(gid), (gc[0] + 3, gc[1] - 2), font, 0.30 * scale, (240, 245, 252), 1, cv2.LINE_AA)

        # Photographic RC car sprite + FOV wedge (map +X points UP -> screen angle = ch - pi/2)
        car_u, car_v = _w2m(map_snap.car_x, map_snap.car_y)
        ch = map_snap.car_heading
        fov_h = math.radians(44.0)
        cone_l = _w2m(map_snap.car_x + 0.42 * math.cos(ch - fov_h), map_snap.car_y + 0.42 * math.sin(ch - fov_h))
        cone_r = _w2m(map_snap.car_x + 0.42 * math.cos(ch + fov_h), map_snap.car_y + 0.42 * math.sin(ch + fov_h))
        cv2.line(canvas, (car_u, car_v), cone_l, (105, 155, 210), 1, cv2.LINE_AA)
        cv2.line(canvas, (car_u, car_v), cone_r, (105, 155, 210), 1, cv2.LINE_AA)

        mini_car_len = max(14.0, min(22.0, 16.0 * scale))
        mini_car_wid = mini_car_len * (3.0 / 6.5)
        drew_car = draw_car_top_sprite(
            canvas,
            float(car_u),
            float(car_v),
            ch - (math.pi * 0.5),
            mini_car_len,
            mini_car_wid,
            tint_bgr=None,
            shadow_alpha=0.40,
        )
        if not drew_car:
            nose = _w2m(map_snap.car_x + 0.11 * math.cos(ch), map_snap.car_y + 0.11 * math.sin(ch))
            cv2.circle(canvas, (car_u, car_v), max(3, int(round(3.5 * scale))), (45, 145, 255), -1, cv2.LINE_AA)
            cv2.line(canvas, (car_u, car_v), nose, (255, 255, 255), 1, cv2.LINE_AA)

        # Estimated rival car marker on the 2D minimap when seen (with brief fade-out memory)
        if map_snap.rival is not None:
            rv = map_snap.rival
            ru, rv_px = _w2m(rv.x_m, rv.y_m)
            fade = 1.0 if rv.live else max(0.30, 1.0 - (rv.age_s / 1.2))
            ring_r = max(5, int(round((6.5 if rv.live else 8.0) * scale)))
            dot_r = max(3, int(round(3.5 * scale)))
            rival_col = (
                int(round(45 * fade)),
                int(round(90 * fade)),
                int(round(255 * fade)),
            )
            ring_col = (
                int(round(65 * fade)),
                int(round(145 * fade)),
                int(round(255 * fade)),
            )
            if rv.live:
                # Subtle line-of-sight ray from our car to the spotted rival
                cv2.line(canvas, (car_u, car_v), (ru, rv_px), (65, 95, 175), 1, cv2.LINE_AA)
            cv2.circle(canvas, (ru, rv_px), ring_r, ring_col, 1, cv2.LINE_AA)
            cv2.circle(canvas, (ru, rv_px), dot_r, rival_col, -1, cv2.LINE_AA)
            cv2.circle(canvas, (ru, rv_px), dot_r, (240, 245, 255), 1, cv2.LINE_AA)
            r_tag = "R" if rv.live else "R?"
            cv2.putText(canvas, r_tag, (ru + dot_r + 2, rv_px + 3), font, 0.30 * scale, (140, 190, 255), 1, cv2.LINE_AA)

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
    ) -> np.ndarray:
        """Render complete Phase 2 arcade overlay without mutating input frame."""
        canvas = frame.image.copy()
        h = canvas.shape[0]
        scale = max(0.75, min(2.4, h / 360.0))

        eff_target = decision.target_gate if decision is not None else target_gate
        eff_passed = decision.gates_passed if decision is not None else gates_passed
        eff_ctrl_mode = decision.mode if decision is not None else ctrl_mode
        eff_just_passed = decision.just_passed_gate if (decision is not None and decision.just_passed_gate is not None) else just_passed_gate
        eff_split = decision.last_split_time_s if (decision is not None and decision.just_passed_gate is not None) else split_time_s
        eff_tl = traffic_light_color or perception.traffic_light.debounced_color

        if eff_just_passed is not None:
            self.trigger_pass_animation(eff_just_passed, frame.timestamp, split_time=eff_split)

        self._draw_ar_detections(canvas, perception, eff_target, scale)
        self._draw_top_bar(
            canvas,
            mode_text=mode,
            ctrl_mode=eff_ctrl_mode,
            target_gate=eff_target,
            gates_passed=eff_passed,
            elapsed_time=elapsed_time,
            fps=measured_fps,
            traffic_light_color=eff_tl,
            scale=scale,
        )
        self._draw_pass_animation(canvas, frame.timestamp, scale)
        self._draw_bottom_left_gauges(canvas, command, scale)
        self._draw_bottom_right_live_map(
            canvas,
            map_snapshot,
            target_gate=eff_target,
            gates_passed=eff_passed,
            scale=scale,
        )
        return canvas
