"""Unit tests for automated physical RC car characterization (src/car/characterize.py)."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.car.calibration import CarCalibration
from src.car.characterize import (
    OverheadCarTracker,
    PulseMetrics,
    _build_sweep_plan,
    analyze_overhead_trajectory,
    compute_recommendations,
    fit_circle_kasa,
    run_characterization,
)
from src.car.protocol import CarProtocolConfig


def test_fit_circle_kasa_recovers_exact_radius() -> None:
    angles = np.linspace(0.0, 1.3, 25)
    r_true = 65.0
    cx_true, cy_true = 300.0, 220.0
    pts = np.column_stack([cx_true + r_true * np.cos(angles), cy_true + r_true * np.sin(angles)])
    res = fit_circle_kasa(pts)
    assert res is not None
    cx, cy, radius, rms = res
    assert abs(cx - cx_true) < 0.2
    assert abs(cy - cy_true) < 0.2
    assert abs(radius - r_true) < 0.2
    assert rms < 0.1


def test_analyze_overhead_trajectory_turn_angle_and_speed() -> None:
    # Car drives at 30 cm/s along a circle of R = 10 cm (px_per_cm = 5.0 -> R = 50 px, v = 150 px/s)
    px_per_cm = 5.0
    r_px = 50.0
    omega = 150.0 / r_px  # 3.0 rad/s
    samples = []
    for i in range(30):
        t = i * 0.04
        theta = omega * t
        x = 320.0 + r_px * math.cos(theta)
        y = 240.0 + r_px * math.sin(theta)
        samples.append((t, x, y))

    st = analyze_overhead_trajectory(samples, px_per_cm=px_per_cm, wheelbase_cm=4.0, trim_start_s=0.16)
    assert abs(st["speed_cm_s"] - 30.0) < 2.0
    assert st["radius_cm"] is not None
    assert abs(st["radius_cm"] - 10.0) < 0.8
    expected_deg = math.degrees(math.atan(4.0 / 10.0))  # ~21.8 deg
    assert st["steer_deg"] is not None
    assert abs(st["steer_deg"] - expected_deg) < 1.5


def test_compute_recommendations_detects_over_lock() -> None:
    cal = CarCalibration(
        protocol=CarProtocolConfig(steering_center=128, steering_min=58, steering_max=202),
        speed_scale=1.0,
        weak_in_turns=True,
    )

    def _pm(label: str, direction: str, effort: int, byte: int, spd: float, r_cm: float | None, deg: float | None) -> PulseMetrics:
        return PulseMetrics(
            label=label, direction=direction, effort_pct=effort, wheel_cmd=50.0, speed_cmd=40.0,
            steer_byte=byte, throttle_byte=146, duration_s=0.9, hit_geofence=False,
            oh_points=20, arc_px=120.0, speed_px_s=spd * 5.0, speed_cm_s=spd,
            radius_px=(r_cm * 5.0) if r_cm else None, radius_cm=r_cm,
            yaw_deg=60.0 if direction != "straight" else 0.0, yaw_rate_deg_s=70.0, steer_deg=deg,
            fpv_frames=20, fpv_dup_pct=0.0, fpv_dt_p95_ms=42.0, fpv_fwd_flow=1.0, fpv_yaw_flow=2.0,
        )

    results = [
        _pm("STR_0", "straight", 0, 128, 30.0, None, None),
        # Left side: smooth up to 75%, then speed collapses at 100% (over-lock!)
        _pm("L_60", "left", 60, 86, 26.0, 14.0, 15.9),
        _pm("L_75", "left", 75, 76, 23.0, 10.5, 20.9),
        _pm("L_100", "left", 100, 58, 9.0, 10.2, 21.4),
        # Right side: healthy all the way to 100%
        _pm("R_60", "right", 60, 172, 27.0, 14.5, 15.4),
        _pm("R_75", "right", 75, 184, 24.5, 11.5, 19.2),
        _pm("R_100", "right", 100, 202, 22.0, 9.8, 22.2),
    ]

    rec = compute_recommendations(results, cal, delay_s=0.23)
    assert rec["left"]["over_lock_detected"] is True
    assert rec["left"]["recommended_effort"] == 75
    assert rec["left"]["recommended_byte"] == 76
    assert rec["right"]["over_lock_detected"] is False
    assert rec["right"]["recommended_effort"] == 100
    assert rec["recommended_max_steer_deg"] == pytest.approx((20.9 + 22.2) / 2.0, abs=0.2)


def test_overhead_tracker_follows_synthetic_moving_car_and_geofence() -> None:
    tracker = OverheadCarTracker((360, 480), geofence_margin=0.12)
    bg = np.full((360, 480, 3), 180, dtype=np.uint8)
    f0 = bg.copy()
    cv2.rectangle(f0, (200, 170), (235, 190), (30, 30, 30), -1)
    tracker.begin_pulse(f0)

    # Move synthetic car right toward geofence edge
    last_pos = None
    for step in range(1, 16):
        fr = bg.copy()
        x = 200 + step * 16
        cv2.rectangle(fr, (x, 170), (x + 35, 190), (30, 30, 30), -1)
        pos = tracker.update(fr)
        if pos is not None:
            last_pos = pos

    assert last_pos is not None
    assert last_pos[0] > 420.0
    assert tracker.is_inside_geofence(last_pos) is False


def test_sweep_plan_and_dry_run(tmp_path: Path) -> None:
    plan = _build_sweep_plan([0, 60, 100])
    assert [p[0] for p in plan] == ["STR_0", "L_60", "R_60", "L_100", "R_100"]

    out_dir = run_characterization(
        config_path="configs/car_calibration.yaml",
        webcam_index=None,
        pulse_s=0.05,
        pause_s=0.01,
        levels=[0, 60],
        skip_delay=True,
        interactive_recenter=False,
        dry_run=True,
        out_root=tmp_path,
    )
    assert (out_dir / "results.csv").exists()
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "sweep_report.png").exists()
