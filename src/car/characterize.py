"""Automated physical RC car characterization & steering-sweep tool (System Identification).

Measures per-car physical behavior in ~20 seconds using the car's live RTSP + UDP links
and (optionally) an overhead USB webcam:
  1. End-to-End motor/video loop delay (ms) via startup pulses.
  2. Alternating Left/Right Steering Sweep at constant raw throttle (weak_in_turns disabled)
     to measure:
       - Ground speed vs steering byte (detects scrub/stall-current "knee").
       - Turning radius (cm) and effective steering angle (deg) vs steering byte
         (detects mechanical hard stop and Left/Right asymmetry).
       - RTSP jitter & frozen/duplicate frame rate per steering load (detects WiFi brownout).
  3. Automatic Sweet-Spot & YAML config recommendation (steering.min/max, max_steer_deg,
     delay_s, estimated top speed) + annotated overhead video & PNG summary chart.

Safety:
  - Always sends neutral stop bursts in try/finally on exit or Ctrl+C.
  - Enforces a live overhead geofence (stops any pulse immediately if the car enters
    the outer border margin of the overhead camera frame).

Usage:
    py -m src.car.characterize --config configs/cars/אביה_ישן.yaml --webcam 0
    py -m src.car.characterize --config configs/cars/בניה.yaml --webcam 0 --speed 40
    py -m src.car.characterize --config configs/cars/אביה_ישן.yaml --no-webcam
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from src.car.actuator import WifiCarActuator
from src.car.calibration import CarCalibration, load_car_calibration
from src.car.measure_delay import compute_frame_diff, measure_startup_delay_s
from src.car.protocol import CarProtocolConfig, command_to_bytes
from src.car.video_source import RtspVideoSource
from src.core.models import WHEEL_CENTER, ControlCommand
from src.telemetry.webcam_source import WebcamVideoSource

DEFAULT_LEVELS = (0, 40, 60, 75, 85, 100)


@dataclass
class PulseMetrics:
    """Measured kinematic, steering, and RTSP telemetry for one sweep pulse."""

    label: str
    direction: str  # "straight" | "left" | "right"
    effort_pct: int  # 0..100
    wheel_cmd: float  # 0..100
    speed_cmd: float  # 0..100 (raw, unboosted)
    steer_byte: int
    throttle_byte: int
    duration_s: float
    hit_geofence: bool
    # Overhead kinematic measurements
    oh_points: int
    arc_px: float
    speed_px_s: float
    speed_cm_s: float
    radius_px: float | None
    radius_cm: float | None
    yaw_deg: float
    yaw_rate_deg_s: float
    steer_deg: float | None
    # FPV optical flow & stream health
    fpv_frames: int
    fpv_dup_pct: float
    fpv_dt_p95_ms: float
    fpv_fwd_flow: float
    fpv_yaw_flow: float


def fit_circle_kasa(points: np.ndarray) -> tuple[float, float, float, float] | None:
    """Fit a circle (cx, cy, radius, rms_residual) to Nx2 points via centered least squares.

    Returns None when points are nearly collinear or too few (< 5).
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 5 or pts.shape[1] != 2:
        return None

    mean = pts.mean(axis=0)
    u = pts[:, 0] - mean[0]
    v = pts[:, 1] - mean[1]

    # Solve [2*u, 2*v, 1] @ [a, b, c]^T = u^2 + v^2
    A = np.column_stack([2.0 * u, 2.0 * v, np.ones_like(u)])
    rhs = u * u + v * v

    # Check conditioning to avoid exploding radii on straight lines
    cond = np.linalg.cond(A)
    if not np.isfinite(cond) or cond > 1e7:
        return None

    sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    a, b, c = float(sol[0]), float(sol[1]), float(sol[2])
    r_sq = c + a * a + b * b
    if r_sq <= 1e-6:
        return None
    radius = math.sqrt(r_sq)
    if not np.isfinite(radius) or radius > 5000.0:
        return None

    cx = mean[0] + a
    cy = mean[1] + b
    dists = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    rms = float(np.sqrt(np.mean((dists - radius) ** 2)))
    return cx, cy, radius, rms


def analyze_overhead_trajectory(
    samples: list[tuple[float, float, float]],
    *,
    px_per_cm: float,
    wheelbase_cm: float = 4.0,
    trim_start_s: float = 0.18,
    min_turn_deg: float = 10.0,
) -> dict[str, Any]:
    """Extract steady-state ground speed, turning radius, yaw rate, and effective steering angle."""
    if len(samples) < 3:
        return {
            "oh_points": len(samples),
            "arc_px": 0.0,
            "speed_px_s": 0.0,
            "speed_cm_s": 0.0,
            "radius_px": None,
            "radius_cm": None,
            "yaw_deg": 0.0,
            "yaw_rate_deg_s": 0.0,
            "steer_deg": None,
        }

    t0 = samples[0][0]
    steady = [s for s in samples if (s[0] - t0) >= trim_start_s]
    if len(steady) < 4:
        steady = samples

    arr = np.asarray(steady, dtype=np.float64)
    ts = arr[:, 0]
    pts = arr[:, 1:3]

    # Light temporal smoothing (3-point moving average) to suppress 1-2px blob jitter
    if len(pts) >= 5:
        sm = pts.copy()
        sm[1:-1] = 0.25 * pts[:-2] + 0.50 * pts[1:-1] + 0.25 * pts[2:]
        pts = sm

    diffs = np.diff(pts, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    arc_px = float(np.sum(seg_lens))
    dt_total = max(float(ts[-1] - ts[0]), 1e-3)
    speed_px_s = arc_px / dt_total
    safe_ppc = max(float(px_per_cm), 0.1)
    speed_cm_s = speed_px_s / safe_ppc

    # Estimate swept heading angle from start-segment vs end-segment tangents
    yaw_deg = 0.0
    yaw_rate_deg_s = 0.0
    if len(pts) >= 4 and arc_px >= 12.0:
        # Cumulative unwrapped tangent angles over meaningful displacement steps
        step_angles: list[float] = []
        anchor = pts[0]
        for p in pts[1:]:
            dx, dy = float(p[0] - anchor[0]), float(p[1] - anchor[1])
            if math.hypot(dx, dy) >= 5.0:
                step_angles.append(math.atan2(dy, dx))
                anchor = p
        if len(step_angles) >= 2:
            unwrapped = np.unwrap(np.asarray(step_angles, dtype=np.float64))
            yaw_rad = float(unwrapped[-1] - unwrapped[0])
            yaw_deg = math.degrees(yaw_rad)
            yaw_rate_deg_s = yaw_deg / dt_total

    radius_px: float | None = None
    radius_cm: float | None = None
    steer_deg: float | None = None

    if arc_px >= 18.0 and abs(yaw_deg) >= min_turn_deg:
        # Primary estimate: kinematic R = arc_length / |delta_theta|
        yaw_rad_abs = math.radians(abs(yaw_deg))
        r_kin_px = arc_px / max(yaw_rad_abs, 1e-4)

        # Secondary check: geometric circle fit
        fit = fit_circle_kasa(pts)
        if fit is not None:
            _, _, r_fit_px, rms = fit
            # Prefer circle fit when residual is tight (< 12% of radius) and reasonable
            if rms < max(3.5, 0.12 * r_fit_px) and 0.4 * r_kin_px <= r_fit_px <= 2.2 * r_kin_px:
                radius_px = r_fit_px
            else:
                radius_px = r_kin_px
        else:
            radius_px = r_kin_px

        radius_cm = radius_px / safe_ppc
        if radius_cm > 0.5:
            steer_deg = math.degrees(math.atan(float(wheelbase_cm) / radius_cm))

    return {
        "oh_points": len(steady),
        "arc_px": round(arc_px, 1),
        "speed_px_s": round(speed_px_s, 1),
        "speed_cm_s": round(speed_cm_s, 2),
        "radius_px": round(radius_px, 1) if radius_px is not None else None,
        "radius_cm": round(radius_cm, 2) if radius_cm is not None else None,
        "yaw_deg": round(yaw_deg, 1),
        "yaw_rate_deg_s": round(yaw_rate_deg_s, 1),
        "steer_deg": round(steer_deg, 1) if steer_deg is not None else None,
    }


class OverheadCarTracker:
    """Lightweight motion-gated overhead blob tracker for the physical RC car.

    Avoids the static "start ghost" problem by combining frame-to-frame motion with
    a proximity-gated search window around the last known car position.
    """

    def __init__(
        self,
        frame_shape: tuple[int, int],
        *,
        geofence_margin: float = 0.11,
        max_jump_px: float = 85.0,
    ) -> None:
        self.height, self.width = int(frame_shape[0]), int(frame_shape[1])
        self.geofence_margin = float(geofence_margin)
        self.max_jump_px = float(max_jump_px)

        self.pos: tuple[float, float] | None = None
        self.car_major_px: float | None = None
        self.car_minor_px: float | None = None
        self._prev_gray: np.ndarray | None = None
        self._pulse_bg_gray: np.ndarray | None = None
        self._pulse_start_pos: tuple[float, float] | None = None
        self._size_samples: list[tuple[float, float]] = []

    def begin_pulse(self, frame_bgr: np.ndarray) -> None:
        """Snapshot the pre-pulse background so moving pixels stand out cleanly."""
        gray = cv2.GaussianBlur(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        self._pulse_bg_gray = gray
        self._prev_gray = gray
        self._pulse_start_pos = self.pos

    def is_inside_geofence(self, pos: tuple[float, float] | None = None) -> bool:
        """Return True if pos is safely inside the inner overhead frame box."""
        p = pos or self.pos
        if p is None:
            return True
        x, y = p
        mx = self.width * self.geofence_margin
        my = self.height * self.geofence_margin
        return (mx <= x <= (self.width - mx)) and (my <= y <= (self.height - my))

    def is_near_center(self, margin: float = 0.18) -> bool:
        """Return True when the car has enough room to safely start the next pulse."""
        if self.pos is None:
            return True
        x, y = self.pos
        mx = self.width * margin
        my = self.height * margin
        return (mx <= x <= (self.width - mx)) and (my <= y <= (self.height - my))

    def update(self, frame_bgr: np.ndarray) -> tuple[float, float] | None:
        """Track the moving car in frame_bgr and return its updated (x, y) center."""
        gray = cv2.GaussianBlur(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if self._prev_gray is None:
            self._prev_gray = gray
            return self.pos

        # Frame-to-frame motion highlights ONLY the actively moving car (never static ghost)
        motion = cv2.absdiff(gray, self._prev_gray)
        _, mot_mask = cv2.threshold(motion, 16, 255, cv2.THRESH_BINARY)

        # Combine with pulse-background diff when car has moved away from pulse start
        bg_mask: np.ndarray | None = None
        if self._pulse_bg_gray is not None:
            bg_diff = cv2.absdiff(gray, self._pulse_bg_gray)
            _, bg_mask = cv2.threshold(bg_diff, 22, 255, cv2.THRESH_BINARY)
            if self._pulse_start_pos is not None:
                sx, sy = int(round(self._pulse_start_pos[0])), int(round(self._pulse_start_pos[1]))
                excl_r = int(round((self.car_major_px or 40.0) * 0.9))
                cv2.circle(bg_mask, (sx, sy), excl_r, 0, -1)
            # Prefer clean single-frame bg_mask blob seeded by motion (avoids 2-frame motion smear)
            seeded_bg = cv2.bitwise_and(bg_mask, cv2.dilate(mot_mask, np.ones((15, 15), np.uint8)))
            combined = seeded_bg if int(cv2.countNonZero(seeded_bg)) >= 60 else mot_mask
        else:
            combined = mot_mask

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        self._prev_gray = gray

        # Filter plausible RC car blob areas (approx 150..20,000 px^2 at 640x480)
        scale_area = (self.width * self.height) / (640.0 * 480.0)
        min_area = 90.0 * scale_area
        max_area = 18000.0 * scale_area

        best_cand: tuple[float, float, float, float, float] | None = None  # score, cx, cy, major, minor
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area or area > max_area:
                continue
            m = cv2.moments(cnt)
            if m["m00"] <= 1e-6:
                continue
            cx = m["m10"] / m["m00"]
            cy = m["m01"] / m["m00"]

            if self.pos is not None:
                dist = math.hypot(cx - self.pos[0], cy - self.pos[1])
                if dist > self.max_jump_px:
                    continue
                # Prefer blobs close to last position with strong motion area
                score = area / (1.0 + 0.06 * dist)
            else:
                score = area

            (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
            major = max(rw, rh)
            minor = min(rw, rh)
            if best_cand is None or score > best_cand[0]:
                best_cand = (score, cx, cy, major, minor)

        if best_cand is not None:
            _, cx, cy, major, minor = best_cand
            self.pos = (float(cx), float(cy))
            if 15.0 <= major <= 150.0 and 8.0 <= minor <= 90.0:
                self._size_samples.append((major, minor))
                if len(self._size_samples) >= 3:
                    majors = sorted(s[0] for s in self._size_samples)
                    minors = sorted(s[1] for s in self._size_samples)
                    self.car_major_px = majors[len(majors) // 2]
                    self.car_minor_px = minors[len(minors) // 2]
            return self.pos

        return None


def compute_recommendations(
    results: list[PulseMetrics],
    cal: CarCalibration,
    *,
    delay_s: float | None,
    target_min_radius_cm: float = 12.5,
) -> dict[str, Any]:
    """Identify over-lock/scrub knee and recommend per-car steering limits & physical parameters."""
    straight = next((r for r in results if r.direction == "straight"), None)
    v0 = straight.speed_cm_s if (straight is not None and straight.speed_cm_s > 1.0) else 0.0

    def _pick_side(direction: str) -> dict[str, Any]:
        side = sorted([r for r in results if r.direction == direction], key=lambda x: x.effort_pct)
        if not side:
            return {"recommended_effort": 100, "recommended_byte": None, "max_steer_deg": None, "min_radius_cm": None, "over_lock_detected": False}

        # Score each level: want strong turning (small radius / high steer_deg) without speed collapse
        best = side[-1]
        over_lock = False
        for i, cur in enumerate(side):
            ret = (cur.speed_cm_s / v0) if v0 > 0 else 1.0
            # Check if moving to this higher effort collapsed speed (< 55% of straight) or stalled (< 4 cm/s)
            if i > 0:
                prev = side[i - 1]
                prev_ret = (prev.speed_cm_s / v0) if v0 > 0 else 1.0
                prev_deg = prev.steer_deg or 0.0
                cur_deg = cur.steer_deg or 0.0
                speed_collapsed = (ret < 0.55 and prev_ret >= 0.60) or (cur.speed_cm_s < 4.0 and prev.speed_cm_s >= 6.0)
                curvature_plateau = (prev_deg >= 15.0) and (cur_deg <= prev_deg * 1.06) and (ret < prev_ret * 0.85)
                if speed_collapsed or curvature_plateau:
                    best = prev
                    over_lock = True
                    break
            best = cur

        return {
            "recommended_effort": best.effort_pct,
            "recommended_byte": best.steer_byte,
            "max_steer_deg": best.steer_deg,
            "min_radius_cm": best.radius_cm,
            "speed_retention_pct": round((best.speed_cm_s / v0) * 100.0, 1) if v0 > 0 else None,
            "over_lock_detected": over_lock,
            "fits_pink_board": (best.radius_cm is not None and best.radius_cm <= target_min_radius_cm),
        }

    left_rec = _pick_side("left")
    right_rec = _pick_side("right")

    degs = [d for d in (left_rec["max_steer_deg"], right_rec["max_steer_deg"]) if d is not None]
    avg_steer_deg = round(sum(degs) / len(degs), 1) if degs else None

    est_top_speed_mps: float | None = None
    if straight is not None and straight.speed_cm_s > 1.0 and straight.speed_cmd > 5.0:
        # Rough linear extrapolation from sweep speed_cmd to 100% throttle
        est_top_speed_mps = round((straight.speed_cm_s / 100.0) / (straight.speed_cmd / 100.0), 2)

    return {
        "straight_speed_cm_s": round(v0, 2),
        "estimated_max_speed_mps": est_top_speed_mps,
        "measured_delay_s": round(delay_s, 3) if delay_s is not None else None,
        "current_steering_min": cal.protocol.steering_min,
        "current_steering_center": cal.protocol.steering_center,
        "current_steering_max": cal.protocol.steering_max,
        "left": left_rec,
        "right": right_rec,
        "recommended_max_steer_deg": avg_steer_deg,
        "asymmetry_deg": (
            round(abs((left_rec["max_steer_deg"] or 0.0) - (right_rec["max_steer_deg"] or 0.0)), 1)
            if left_rec["max_steer_deg"] is not None and right_rec["max_steer_deg"] is not None
            else None
        ),
    }


def render_sweep_report(
    results: list[PulseMetrics],
    rec: dict[str, Any],
    trajectories: dict[str, list[tuple[float, float, float]]],
    bg_frame: np.ndarray | None,
    out_path: Path,
    car_name: str,
) -> None:
    """Render a clean 3-panel OpenCV PNG diagnostic chart (zero matplotlib dependency)."""
    W, H = 1380, 520
    canvas = np.full((H, W, 3), (22, 24, 30), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Title bar
    cv2.rectangle(canvas, (0, 0), (W, 44), (32, 36, 46), -1)
    title = f"Car Characterization: {car_name}  |  Delay: {rec.get('measured_delay_s') or 'N/A'}s  |  Rec max_steer_deg: {rec.get('recommended_max_steer_deg') or 'N/A'} deg"
    cv2.putText(canvas, title, (16, 29), font, 0.65, (240, 244, 250), 2, cv2.LINE_AA)

    def _draw_axes(x0: int, y0: int, pw: int, ph: int, heading: str, xlabel: str, ylabel: str) -> None:
        cv2.rectangle(canvas, (x0, y0), (x0 + pw, y0 + ph), (30, 34, 42), -1)
        cv2.rectangle(canvas, (x0, y0), (x0 + pw, y0 + ph), (80, 88, 105), 1)
        cv2.putText(canvas, heading, (x0 + 8, y0 - 10), font, 0.55, (235, 240, 248), 1, cv2.LINE_AA)
        cv2.putText(canvas, xlabel, (x0 + pw // 2 - 60, y0 + ph + 28), font, 0.45, (180, 188, 200), 1, cv2.LINE_AA)
        cv2.putText(canvas, ylabel, (x0 - 4, y0 + ph + 44), font, 0.42, (160, 170, 185), 1, cv2.LINE_AA)

    # Panel 1: Ground Speed (cm/s) vs Steering Effort (%)
    p1x, p1y, pw, ph = 55, 82, 390, 365
    _draw_axes(p1x, p1y, pw, ph, "1. Speed vs Steering Effort (Over-Lock Check)", "Effort % (0=straight, 100=full lock)", "Y: Speed (cm/s) | Cyan=Left, Orange=Right")

    max_spd = max([r.speed_cm_s for r in results] + [10.0]) * 1.15
    for g in range(5):
        gy = p1y + ph - int((g / 4.0) * ph)
        cv2.line(canvas, (p1x, gy), (p1x + pw, gy), (48, 52, 64), 1)
        cv2.putText(canvas, f"{max_spd * g / 4.0:4.1f}", (8, gy + 4), font, 0.40, (165, 175, 190), 1)

    straight = next((r for r in results if r.direction == "straight"), None)
    for direction, color in [("left", (255, 210, 80)), ("right", (80, 165, 255))]:
        pts_d = ([straight] if straight else []) + sorted([r for r in results if r.direction == direction], key=lambda r: r.effort_pct)
        coords = []
        for r in pts_d:
            px = p1x + int((r.effort_pct / 105.0) * (pw - 20)) + 10
            py = p1y + ph - int((r.speed_cm_s / max_spd) * (ph - 16)) - 4
            coords.append((px, py))
            cv2.circle(canvas, (px, py), 5, color, -1)
            cv2.putText(canvas, f"{r.steer_byte}", (px - 10, py - 8), font, 0.36, color, 1)
        for a, b in zip(coords, coords[1:]):
            cv2.line(canvas, a, b, color, 2, cv2.LINE_AA)

    # Panel 2: Effective Steering Angle (deg) vs Steering Effort (%)
    p2x, p2y = 505, 82
    _draw_axes(p2x, p2y, pw, ph, "2. Effective Turn Angle vs Effort (Hard-Stop Check)", "Effort % (numbers = UDP steer byte)", "Y: Steer Angle (deg) | Cyan=Left, Orange=Right")

    max_deg = max([r.steer_deg or 0.0 for r in results] + [28.0]) * 1.15
    for g in range(5):
        gy = p2y + ph - int((g / 4.0) * ph)
        cv2.line(canvas, (p2x, gy), (p2x + pw, gy), (48, 52, 64), 1)
        cv2.putText(canvas, f"{max_deg * g / 4.0:4.0f}d", (p2x - 42, gy + 4), font, 0.40, (165, 175, 190), 1)

    for direction, color in [("left", (255, 210, 80)), ("right", (80, 165, 255))]:
        pts_d = sorted([r for r in results if r.direction == direction and r.steer_deg is not None], key=lambda r: r.effort_pct)
        coords = []
        for r in pts_d:
            px = p2x + int((r.effort_pct / 105.0) * (pw - 20)) + 10
            py = p2y + ph - int(((r.steer_deg or 0.0) / max_deg) * (ph - 16)) - 4
            coords.append((px, py))
            cv2.circle(canvas, (px, py), 5, color, -1)
            cv2.putText(canvas, f"{r.steer_deg:.0f}d", (px - 12, py - 8), font, 0.38, color, 1)
        for a, b in zip(coords, coords[1:]):
            cv2.line(canvas, a, b, color, 2, cv2.LINE_AA)

    # Panel 3: Overhead Trajectory Map
    p3x, p3y, p3w, p3h = 935, 82, 420, 365
    cv2.putText(canvas, "3. Overhead Tracked Trajectories", (p3x + 8, p3y - 10), font, 0.55, (235, 240, 248), 1, cv2.LINE_AA)
    if bg_frame is not None:
        oh_vis = cv2.resize(bg_frame, (p3w, p3h))
        sx = p3w / bg_frame.shape[1]
        sy = p3h / bg_frame.shape[0]
        palette = [(120, 255, 120), (255, 210, 80), (80, 165, 255), (255, 120, 220), (120, 245, 245)]
        for i, (lbl, pts) in enumerate(trajectories.items()):
            col = palette[i % len(palette)]
            for a, b in zip(pts, pts[1:]):
                pa = (int(a[1] * sx), int(a[2] * sy))
                pb = (int(b[1] * sx), int(b[2] * sy))
                cv2.line(oh_vis, pa, pb, col, 2, cv2.LINE_AA)
            if pts:
                cv2.putText(oh_vis, lbl, (int(pts[-1][1] * sx), int(pts[-1][2] * sy)), font, 0.36, col, 1)
        canvas[p3y : p3y + p3h, p3x : p3x + p3w] = oh_vis
    else:
        cv2.rectangle(canvas, (p3x, p3y), (p3x + p3w, p3y + p3h), (30, 34, 42), -1)
        cv2.putText(canvas, "No overhead webcam (--no-webcam)", (p3x + 65, p3y + p3h // 2), font, 0.52, (160, 170, 185), 1)
    cv2.rectangle(canvas, (p3x, p3y), (p3x + p3w, p3y + p3h), (80, 88, 105), 1)

    cv2.imwrite(str(out_path), canvas)


def _build_sweep_plan(levels: list[int]) -> list[tuple[str, str, int, float]]:
    """Build an alternating Left/Right sweep schedule: [(label, direction, effort_pct, wheel_cmd), ...]."""
    plan: list[tuple[str, str, int, float]] = []
    cleaned = sorted(set(max(0, min(100, int(lv))) for lv in levels))
    if 0 in cleaned:
        plan.append(("STR_0", "straight", 0, WHEEL_CENTER))
    for lv in cleaned:
        if lv == 0:
            continue
        plan.append((f"L_{lv}", "left", lv, max(0.0, WHEEL_CENTER - 0.5 * lv)))
        plan.append((f"R_{lv}", "right", lv, min(100.0, WHEEL_CENTER + 0.5 * lv)))
    return plan


def _measure_fpv_pulse_stats(fpv_frames: list[tuple[float, np.ndarray]]) -> tuple[float, float, float, float]:
    """Compute (dup_pct, dt_p95_ms, fwd_flow, yaw_flow) from FPV frames collected during a pulse."""
    if len(fpv_frames) < 3:
        return 0.0, 0.0, 0.0, 0.0

    dts = np.diff([t for t, _ in fpv_frames]) * 1000.0
    dt_p95 = float(np.percentile(dts, 95)) if len(dts) > 0 else 0.0

    dups = 0
    fwd_flows: list[float] = []
    yaw_flows: list[float] = []
    prev_small: np.ndarray | None = None
    for _, img in fpv_frames:
        h = img.shape[0]
        road = img[int(h * 0.55) :, :]
        small = cv2.resize(cv2.cvtColor(road, cv2.COLOR_BGR2GRAY), (128, 36), interpolation=cv2.INTER_AREA)
        if prev_small is not None:
            diff = float(np.mean(np.abs(small.astype(np.float32) - prev_small.astype(np.float32))))
            if diff < 0.8:
                dups += 1
            else:
                flow = cv2.calcOpticalFlowFarneback(prev_small, small, None, 0.5, 2, 11, 2, 5, 1.1, 0)
                yaw_flows.append(float(np.median(flow[:, :, 0])))
                fwd_flows.append(float(np.median(flow[:, :, 1])))
        prev_small = small

    dup_pct = (dups / max(1, len(fpv_frames) - 1)) * 100.0
    fwd = float(np.median(fwd_flows)) if fwd_flows else 0.0
    yaw = float(np.median(yaw_flows)) if yaw_flows else 0.0
    return round(dup_pct, 1), round(dt_p95, 1), round(fwd, 3), round(yaw, 3)


def run_characterization(
    *,
    config_path: str | Path,
    webcam_index: int | None = 0,
    speed_pct: float = 40.0,
    pulse_s: float = 0.90,
    pause_s: float = 0.45,
    levels: list[int] | None = None,
    px_per_cm: float | None = None,
    car_length_cm: float = 6.5,
    wheelbase_cm: float = 4.0,
    skip_delay: bool = False,
    interactive_recenter: bool = True,
    dry_run: bool = False,
    out_root: str | Path = "recordings",
) -> Path:
    """Execute full automated delay + steering sweep characterization and save report artifacts."""
    cfg_path = Path(config_path)
    cal = load_car_calibration(cfg_path)
    car_name = cfg_path.stem
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(out_root) / f"characterize_{car_name}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    sweep_plan = _build_sweep_plan(levels or list(DEFAULT_LEVELS))
    print(f"\n=== Car Characterization: {car_name} ===")
    print(f"Config: {cfg_path} | steer=[{cal.protocol.steering_min}, {cal.protocol.steering_center}, {cal.protocol.steering_max}] | throttle=[{cal.protocol.throttle_min_forward}..{cal.protocol.throttle_max_forward}]")
    print(f"Sweep speed={speed_pct:.0f}% (raw, weak_in_turns OFF) | pulse={pulse_s:.2f}s | {len(sweep_plan)} steps | webcam={webcam_index}")

    results: list[PulseMetrics] = []
    trajectories: dict[str, list[tuple[float, float, float]]] = {}
    delay_samples: list[float] = []
    bg_frame: np.ndarray | None = None
    oh_writer: cv2.VideoWriter | None = None
    tracker: OverheadCarTracker | None = None

    actuator = WifiCarActuator(config=cal.protocol, dry_run=dry_run)
    fpv_src = None if dry_run else RtspVideoSource(cal.protocol.rtsp_url)
    oh_src = WebcamVideoSource(device_index=webcam_index) if (webcam_index is not None and not dry_run) else None

    try:
        actuator.connect()
        actuator.stop()
        if fpv_src is not None:
            fpv_src.open()
        if oh_src is not None:
            oh_src.open()

        # Warm up streams for 0.6s
        t_warm = time.perf_counter()
        while (time.perf_counter() - t_warm) < 0.6:
            if fpv_src is not None:
                fpv_src.read()
            if oh_src is not None:
                f = oh_src.read()
                if f is not None and f.image is not None:
                    bg_frame = f.image.copy()
            time.sleep(0.02)

        if bg_frame is not None:
            tracker = OverheadCarTracker(bg_frame.shape[:2])
            oh_writer = cv2.VideoWriter(
                str(out_dir / "overhead_sweep.mp4"),
                cv2.VideoWriter_fourcc(*"mp4v"),
                25.0,
                (bg_frame.shape[1], bg_frame.shape[0]),
            )
            print(f"Overhead webcam READY: {bg_frame.shape[1]}x{bg_frame.shape[0]}")

        # Step 1: End-to-End Delay measurement (2 brief pulses)
        if not skip_delay and fpv_src is not None and not dry_run:
            print("\n[1/2] Measuring End-to-End motor/RTSP delay (2 brief pulses)...")
            for trial in range(2):
                d_s = measure_startup_delay_s(fpv_src, actuator, pulse_speed=max(55.0, speed_pct + 20.0))
                if d_s is not None:
                    delay_samples.append(d_s)
                    print(f"  Trial {trial + 1}: {d_s * 1000.0:.0f} ms")
                else:
                    print(f"  Trial {trial + 1}: no motion detected")
                time.sleep(0.45)

        # Step 2: Automated Steering Sweep
        print(f"\n[2/2] Running {len(sweep_plan)}-step Steering Sweep...")
        est_px_per_cm = px_per_cm

        for step_idx, (label, direction, effort_pct, wheel_cmd) in enumerate(sweep_plan, start=1):
            # Check geofence before starting next pulse
            if tracker is not None and not tracker.is_near_center(margin=0.15):
                actuator.stop()
                if interactive_recenter:
                    ans = input(f"  [!] Car near overhead edge before {label}. Move car to center and press Enter (or 'q' to finish): ").strip().lower()
                    if ans == "q":
                        break
                    # Reset tracker position after human moved car
                    tracker.pos = None
                    time.sleep(0.35)
                else:
                    print(f"  [!] Car near overhead edge before {label} (--no-prompt); continuing cautiously.")

            # Snapshot pre-pulse overhead background
            if oh_src is not None and tracker is not None:
                f_pre = oh_src.read()
                if f_pre is not None and f_pre.image is not None:
                    tracker.begin_pulse(f_pre.image)

            # Raw unboosted command (ignore weak_in_turns so we see true hardware physics!)
            raw_cmd = ControlCommand(wheel=wheel_cmd, speed=speed_pct)
            steer_b, throttle_b = command_to_bytes(raw_cmd, cal.protocol)
            print(f"  [{step_idx:2d}/{len(sweep_plan)}] {label:<6} | wheel={wheel_cmd:5.1f}% (byte={steer_b:3d}) | speed={speed_pct:4.0f}% (byte={throttle_b:3d}) ...", end="", flush=True)

            oh_pts: list[tuple[float, float, float]] = []
            fpv_buf: list[tuple[float, np.ndarray]] = []
            hit_geofence = False
            t_start = time.perf_counter()

            try:
                actuator.send(raw_cmd)
                while (time.perf_counter() - t_start) < pulse_s:
                    now = time.perf_counter()
                    if fpv_src is not None:
                        ff = fpv_src.read()
                        if ff is not None and ff.image is not None:
                            fpv_buf.append((now, ff.image))

                    if oh_src is not None and tracker is not None:
                        of = oh_src.read()
                        if of is not None and of.image is not None:
                            pos = tracker.update(of.image)
                            if pos is not None:
                                oh_pts.append((now, pos[0], pos[1]))
                                if not tracker.is_inside_geofence(pos):
                                    hit_geofence = True
                                    actuator.stop()
                                    break
                            if oh_writer is not None:
                                vis = of.image.copy()
                                # Draw geofence box & tracked car position
                                mx = int(vis.shape[1] * tracker.geofence_margin)
                                my = int(vis.shape[0] * tracker.geofence_margin)
                                cv2.rectangle(vis, (mx, my), (vis.shape[1] - mx, vis.shape[0] - my), (80, 180, 80), 1)
                                if pos is not None:
                                    cv2.circle(vis, (int(pos[0]), int(pos[1])), 8, (0, 255, 255), 2)
                                cv2.putText(vis, f"{label} steer={steer_b} thr={throttle_b}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                                oh_writer.write(vis)
                    time.sleep(0.015)
            finally:
                actuator.stop()

            actual_dur = time.perf_counter() - t_start

            # Auto-calibrate px_per_cm from observed car body length if not manually supplied
            if est_px_per_cm is None and tracker is not None and tracker.car_major_px is not None:
                est_px_per_cm = tracker.car_major_px / max(car_length_cm, 1.0)
            active_ppc = est_px_per_cm if est_px_per_cm is not None else 5.0

            oh_stats = analyze_overhead_trajectory(oh_pts, px_per_cm=active_ppc, wheelbase_cm=wheelbase_cm)
            dup_pct, dt_p95, fwd_flow, yaw_flow = _measure_fpv_pulse_stats(fpv_buf)

            pm = PulseMetrics(
                label=label,
                direction=direction,
                effort_pct=effort_pct,
                wheel_cmd=wheel_cmd,
                speed_cmd=speed_pct,
                steer_byte=steer_b,
                throttle_byte=throttle_b,
                duration_s=round(actual_dur, 2),
                hit_geofence=hit_geofence,
                oh_points=oh_stats["oh_points"],
                arc_px=oh_stats["arc_px"],
                speed_px_s=oh_stats["speed_px_s"],
                speed_cm_s=oh_stats["speed_cm_s"],
                radius_px=oh_stats["radius_px"],
                radius_cm=oh_stats["radius_cm"],
                yaw_deg=oh_stats["yaw_deg"],
                yaw_rate_deg_s=oh_stats["yaw_rate_deg_s"],
                steer_deg=oh_stats["steer_deg"],
                fpv_frames=len(fpv_buf),
                fpv_dup_pct=dup_pct,
                fpv_dt_p95_ms=dt_p95,
                fpv_fwd_flow=fwd_flow,
                fpv_yaw_flow=yaw_flow,
            )
            results.append(pm)
            trajectories[label] = oh_pts

            geo_tag = " [GEOFENCE STOP]" if hit_geofence else ""
            r_str = f"{pm.radius_cm:.1f}cm" if pm.radius_cm is not None else "  --- "
            d_str = f"{pm.steer_deg:.1f}deg" if pm.steer_deg is not None else "  ---  "
            print(f" v={pm.speed_cm_s:5.1f}cm/s | R={r_str} | steer={d_str} | yaw={pm.yaw_deg:+5.1f}d | dup={pm.fpv_dup_pct:4.1f}%{geo_tag}")

            time.sleep(pause_s)
    finally:
        actuator.close()
        if fpv_src is not None:
            fpv_src.close()
        if oh_src is not None:
            oh_src.close()
        if oh_writer is not None:
            oh_writer.release()

    # Re-analyze trajectories with final refined px_per_cm if it improved during the sweep
    final_ppc = px_per_cm
    if final_ppc is None and tracker is not None and tracker.car_major_px is not None:
        final_ppc = tracker.car_major_px / max(car_length_cm, 1.0)
        for pm in results:
            pts = trajectories.get(pm.label, [])
            st = analyze_overhead_trajectory(pts, px_per_cm=final_ppc, wheelbase_cm=wheelbase_cm)
            pm.arc_px = st["arc_px"]
            pm.speed_px_s = st["speed_px_s"]
            pm.speed_cm_s = st["speed_cm_s"]
            pm.radius_px = st["radius_px"]
            pm.radius_cm = st["radius_cm"]
            pm.yaw_deg = st["yaw_deg"]
            pm.yaw_rate_deg_s = st["yaw_rate_deg_s"]
            pm.steer_deg = st["steer_deg"]

    med_delay = float(np.median(delay_samples)) if delay_samples else None
    rec = compute_recommendations(results, cal, delay_s=med_delay)
    rec["px_per_cm"] = round(final_ppc, 2) if final_ppc is not None else None
    rec["car_name"] = car_name

    # Save CSV, JSON, and visual PNG report
    csv_path = out_dir / "results.csv"
    if results:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(asdict(results[0]).keys()))
            writer.writeheader()
            for pm in results:
                writer.writerow(asdict(pm))

    summary_path = out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump({"recommendation": rec, "pulses": [asdict(r) for r in results]}, fh, indent=2, ensure_ascii=False)

    render_sweep_report(results, rec, trajectories, bg_frame, out_dir / "sweep_report.png", car_name)

    # Print concise summary
    print("\n================ CHARACTERIZATION SUMMARY ================")
    print(f"Car: {car_name}  |  Scale: {rec['px_per_cm'] or 'N/A'} px/cm  |  Delay: {f'{med_delay*1000:.0f} ms' if med_delay else 'N/A'}")
    print(f"Straight speed @ {speed_pct:.0f}%: {rec['straight_speed_cm_s']:.1f} cm/s  (est top speed: {rec['estimated_max_speed_mps'] or 'N/A'} m/s)")
    print(f"LEFT  rec: effort={rec['left']['recommended_effort']}% (byte={rec['left']['recommended_byte']}) | steer={rec['left']['max_steer_deg']} deg | R={rec['left']['min_radius_cm']} cm | over_lock={rec['left']['over_lock_detected']}")
    print(f"RIGHT rec: effort={rec['right']['recommended_effort']}% (byte={rec['right']['recommended_byte']}) | steer={rec['right']['max_steer_deg']} deg | R={rec['right']['min_radius_cm']} cm | over_lock={rec['right']['over_lock_detected']}")
    print(f"Recommended max_steer_deg: {rec['recommended_max_steer_deg']} deg  (L/R asymmetry: {rec['asymmetry_deg']} deg)")
    print(f"Artifacts saved to: {out_dir}")
    print("==========================================================\n")
    return out_dir


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Automated physical RC car Steering Sweep, Speed & Delay Characterization")
    p.add_argument("--config", type=str, default="configs/car_calibration.yaml", help="Path to car calibration YAML")
    p.add_argument("--webcam", type=int, default=0, help="Overhead USB webcam index (default: 0)")
    p.add_argument("--no-webcam", action="store_true", help="Run FPV-only without overhead webcam")
    p.add_argument("--speed", type=float, default=40.0, help="Constant raw sweep throttle %% (default: 40)")
    p.add_argument("--pulse-s", type=float, default=0.90, help="Duration of each sweep pulse in seconds (default: 0.90)")
    p.add_argument("--pause-s", type=float, default=0.45, help="Pause between pulses in seconds (default: 0.45)")
    p.add_argument("--levels", type=str, default="0,40,60,75,85,100", help="Comma-separated steering effort %% levels")
    p.add_argument("--px-per-cm", type=float, default=None, help="Optional manual overhead scale (px/cm); auto-estimated from car length if omitted")
    p.add_argument("--car-length-cm", type=float, default=6.5, help="Physical car length in cm (default: 6.5)")
    p.add_argument("--wheelbase-cm", type=float, default=4.0, help="Physical car wheelbase in cm (default: 4.0)")
    p.add_argument("--skip-delay", action="store_true", help="Skip startup delay pulses")
    p.add_argument("--no-prompt", action="store_true", help="Never pause for manual recentering if near geofence edge")
    p.add_argument("--dry-run", action="store_true", help="Dry run without UDP/RTSP/webcam hardware")
    return p


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    levels = [int(x.strip()) for x in args.levels.split(",") if x.strip()]
    run_characterization(
        config_path=args.config,
        webcam_index=None if args.no_webcam else args.webcam,
        speed_pct=args.speed,
        pulse_s=args.pulse_s,
        pause_s=args.pause_s,
        levels=levels,
        px_per_cm=args.px_per_cm,
        car_length_cm=args.car_length_cm,
        wheelbase_cm=args.wheelbase_cm,
        skip_delay=args.skip_delay,
        interactive_recenter=not args.no_prompt,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
