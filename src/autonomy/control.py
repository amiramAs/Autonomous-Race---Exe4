"""Delay-compensated Pure Pursuit (Smith Predictor) + dynamic curvature-adaptive speed controller."""

from __future__ import annotations

from collections import deque
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import yaml

from src.core.interfaces import Controller
from src.core.models import WHEEL_CENTER, ControlCommand, LaneState

DEFAULT_CONTROLLER_CONFIG_PATH = Path("configs/controller.yaml")


@dataclass(frozen=True)
class PurePursuitConfig:
    """Delay-compensated Pure Pursuit parameters tuned for real tabletop RC cars on 13 cm tracks (0.50 m/s, 21.5 deg, 240 ms)."""

    wheelbase_m: float = 0.04
    max_steer_deg: float = 21.5
    lookahead_min_m: float = 0.148       # True camera ground-plane Z at lookahead_row_ratio=0.34 (for Smith transform)
    lookahead_max_m: float = 0.308       # Speed-adaptive PP straight-line lookahead ceiling (damps high-speed zigzag)
    lookahead_lateral_scale_m: float = 0.142
    lateral_centering_gain: float = 0.052
    heading_gain: float = 0.018
    border_guard_start: float = 0.38     # |lateral_offset| where inward border repulsion starts
    border_guard_max_m: float = 0.026    # Max inward border push (2.6 cm, scaled to 6.5 cm half-road to avoid bounce)
    error_kd: float = 0.0
    steering_gain: float = 1.16
    steer_expo: float = 0.44
    steer_ema_alpha: float = 0.45
    steer_rate_limit: float = 340.0
    min_speed_pct: float = 28.0
    max_speed_pct: float = 65.0
    speed_curvature_gain: float = 4.8
    speed_steer_gain: float = 2.3
    speed_heading_gain: float = 2.9
    speed_lookahead_gain: float = 3.8
    speed_ema_alpha: float = 0.30
    brake_ema_alpha: float = 0.92
    corner_turnin_gain: float = 0.76
    max_invalid_coast_frames: int = 5
    hairpin_coast_frames: int = 12
    invalid_speed_decay: float = 0.80
    # Forward pose prediction (Smith Predictor) over measured WiFi/RTSP loop delay
    delay_compensation_s: float = 0.24
    delay_comp_gain: float = 0.70
    predicted_max_speed_mps: float = 0.50


def load_controller_config(path: str | Path = DEFAULT_CONTROLLER_CONFIG_PATH) -> PurePursuitConfig:
    """Load PurePursuitConfig from YAML, falling back to dataclass defaults for omitted fields."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        return PurePursuitConfig()
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    defaults = asdict(PurePursuitConfig())
    merged = {k: type(v)(data[k]) if k in data else v for k, v in defaults.items()}
    return PurePursuitConfig(**merged)


def save_controller_config(path: str | Path, config: PurePursuitConfig) -> None:
    """Persist PurePursuitConfig cleanly to YAML."""
    cfg_path = Path(path)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in asdict(config).items()}
    with cfg_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(payload, fh, sort_keys=False)


class PurePursuitController(Controller):
    """Computes smooth, delay-compensated wheel and dynamic speed commands via Pure Pursuit."""

    def __init__(self, config: PurePursuitConfig | None = None) -> None:
        self.config = config if config is not None else load_controller_config()
        self._last_wheel: float = WHEEL_CENTER
        self._last_speed: float = 0.0
        self._last_x_target: float | None = None
        self._consecutive_invalid: int = 0
        self._cmd_history: deque[tuple[float, ControlCommand]] = deque()

    def reset(self) -> None:
        """Reset smoothing filters, command history, derivative history, and invalid-frame counter."""
        self._last_wheel = WHEEL_CENTER
        self._last_speed = 0.0
        self._last_x_target = None
        self._consecutive_invalid = 0
        self._cmd_history.clear()

    def _record_command(self, cmd: ControlCommand, dt: float) -> None:
        """Append sent command to the rolling delay buffer, pruning entries older than the delay window."""
        self._cmd_history.append((dt, cmd))
        max_window = max(0.0, self.config.delay_compensation_s) + 0.08
        total_t = sum(entry_dt for entry_dt, _ in self._cmd_history)
        while len(self._cmd_history) > 1 and total_t - self._cmd_history[0][0] > max_window:
            old_dt, _ = self._cmd_history.popleft()
            total_t -= old_dt

    def notify_executed_command(self, cmd: ControlCommand) -> None:
        """Update the most recent delay-buffer entry with the actual post-scaling command sent to the car.

        Ensures the Smith Predictor uses the true scaled speed (e.g. after Web UI auto_speed_pct
        and car_calibration.yaml speed_scale) instead of over-predicting yaw on slower runs.
        """
        if self._cmd_history:
            last_dt, _ = self._cmd_history[-1]
            self._cmd_history[-1] = (last_dt, cmd)

    def set_delay_compensation(self, delay_s: float) -> None:
        """Update delay_compensation_s live (e.g. after startup pulse measurement) and clear history."""
        clamped = max(0.0, min(1.0, float(delay_s)))
        self.config = replace(self.config, delay_compensation_s=clamped)
        self._cmd_history.clear()

    def set_predicted_max_speed(self, max_speed_mps: float) -> None:
        """Adjust Smith Predictor assumed physical top speed to match the active car preset."""
        clamped = max(0.15, min(1.5, float(max_speed_mps)))
        if abs(self.config.predicted_max_speed_mps - clamped) > 1e-4:
            self.config = replace(self.config, predicted_max_speed_mps=clamped)

    def _predict_pose_over_delay(self) -> tuple[float, float, float]:
        """Roll forward kinematic bicycle pose (ds_forward, dl_right, dyaw_cw) over in-flight commands.

        Starting from (0, 0, 0) at camera capture time (t - delay), integrates the commands
        already transmitted during the last `delay_compensation_s` seconds to estimate where
        the car is right now (t).
        """
        cfg = self.config
        delay_s = max(0.0, cfg.delay_compensation_s)
        gain = max(0.0, min(1.0, cfg.delay_comp_gain))
        if delay_s <= 1e-4 or gain <= 1e-4 or not self._cmd_history:
            return 0.0, 0.0, 0.0

        # Collect the most recent slice totaling up to `delay_s` seconds, in chronological order
        window: list[tuple[float, ControlCommand]] = []
        remaining = delay_s
        for entry_dt, cmd in reversed(self._cmd_history):
            if remaining <= 1e-6:
                break
            use_dt = min(entry_dt, remaining)
            window.append((use_dt, cmd))
            remaining -= use_dt
        window.reverse()

        max_steer_rad = math.radians(cfg.max_steer_deg)
        wheelbase = max(cfg.wheelbase_m, 1e-3)
        max_v = max(0.05, cfg.predicted_max_speed_mps)

        s = 0.0
        lat = 0.0
        yaw = 0.0
        for step_dt, cmd in window:
            v = (cmd.speed / 100.0) * max_v
            steer_rad = ((cmd.wheel - WHEEL_CENTER) / 50.0) * max_steer_rad
            yaw_rate = (v / wheelbase) * math.tan(steer_rad)
            mid_yaw = yaw + 0.5 * yaw_rate * step_dt
            s += v * math.cos(mid_yaw) * step_dt
            lat += v * math.sin(mid_yaw) * step_dt
            yaw += yaw_rate * step_dt

        return s * gain, lat * gain, yaw * gain

    def compute(self, state: LaneState, dt: float) -> ControlCommand:
        """Compute next ControlCommand from LaneState using delay-compensated Pure Pursuit."""
        cfg = self.config
        dt_safe = max(1e-3, float(dt))

        # Safe fallback policy on rejected / invalid frames (FR-CTL-02).
        # On a tight 180-deg hairpin blind apex (full-lock steering + lane_lost), hold the turn briefly
        # longer so the car's nose swings back onto the lane instead of stopping dead on the apex.
        if not state.is_valid:
            self._consecutive_invalid += 1
            self._last_x_target = None
            is_blind_apex = (
                state.rejection_reason == "lane_lost"
                and abs(self._last_wheel - WHEEL_CENTER) >= 30.0
            )
            limit = cfg.hairpin_coast_frames if is_blind_apex else cfg.max_invalid_coast_frames
            if self._consecutive_invalid > limit:
                self._last_wheel = WHEEL_CENTER
                self._last_speed = 0.0
                stop_cmd = ControlCommand.stop()
                self._record_command(stop_cmd, dt_safe)
                return stop_cmd
            if is_blind_apex:
                # Hold gentle crawling speed and committed turn lock through the blind hairpin apex
                self._last_speed = max(cfg.min_speed_pct * 0.75, self._last_speed * 0.94)
            else:
                self._last_speed *= cfg.invalid_speed_decay
            coast_cmd = ControlCommand(wheel=self._last_wheel, speed=self._last_speed)
            self._record_command(coast_cmd, dt_safe)
            return coast_cmd

        self._consecutive_invalid = 0

        # Detect true upcoming corner intensity in [0, 1] (stays 0.0 on straights/small corrections!)
        look_abs = abs(state.lookahead_offset) if state.lookahead_offset is not None else 0.0
        corner_signal = max(max(0.0, state.curvature), abs(state.heading_error) * 0.85, look_abs)
        corner_intensity = max(0.0, min(1.0, (corner_signal - 0.50) / 0.45))

        # True ground-plane lookahead distance (meters) matching perception.lookahead_row_ratio
        # (for 3cm camera height, 88-deg HFOV, -0.8-deg pitch, row_ratio=0.34 -> Z ~ 0.148m, X_half ~ 0.142m).
        # Keeping (z_cam, x_target) in true physical meters ensures the Smith Predictor cancels 1:1 delay.
        z_cam = cfg.lookahead_min_m

        # Compute target lateral position x_target (meters, +right / -left of car nose at t - delay).
        # On real corners, add early heading-based turn-in without sensitizing straight-line corrections.
        # Border-awareness conflict guard: if the car is already near a border and angled back INWARD
        # (lateral_offset and heading_error have opposite signs), damp the heading term so it never
        # steers the car BACK across the border it is trying to escape.
        lat_abs = abs(state.lateral_offset)
        eff_heading_gain = cfg.heading_gain + 0.072 * corner_intensity * cfg.corner_turnin_gain
        heading_pushes_into_border = (
            (state.lateral_offset * state.heading_error) < 0.0
            and lat_abs > cfg.border_guard_start
        )
        if heading_pushes_into_border:
            escape_span = max(0.20, 0.90 - cfg.border_guard_start)
            escape_frac = min(1.0, (lat_abs - cfg.border_guard_start) / escape_span)
            eff_heading_gain *= max(0.15, 1.0 - 0.85 * escape_frac)

        if state.lookahead_offset is not None:
            x_target = (
                state.lookahead_offset * cfg.lookahead_lateral_scale_m
                - state.lateral_offset * cfg.lateral_centering_gain
                - eff_heading_gain * math.sin(state.heading_error)
            )
        else:
            x_target = -state.lateral_offset * 0.07 - z_cam * math.sin(state.heading_error)

        # Physics-scaled border awareness guardrail: once a wheel approaches either solid border
        # (|lateral_offset| > border_guard_start), add a smooth inward push toward the dashed centerline
        # so two wheels never cross outside the 12 cm borders.
        if cfg.border_guard_max_m > 0.0 and lat_abs > cfg.border_guard_start:
            guard_span = max(0.22, 1.05 - cfg.border_guard_start)
            excess = min(1.0, (lat_abs - cfg.border_guard_start) / guard_span)
            guard_push = cfg.border_guard_max_m * (0.35 * excess + 0.65 * (excess * excess))
            x_target -= math.copysign(guard_push, state.lateral_offset)

        # Optional derivative damping term
        if self._last_x_target is not None and cfg.error_kd > 0.0:
            dx_dt = max(-4.0, min(4.0, (x_target - self._last_x_target) / dt_safe))
            x_obs = x_target + cfg.error_kd * dx_dt
        else:
            x_obs = x_target
        self._last_x_target = x_target

        # Smith Predictor: transform delayed lookahead target (z_cam, x_obs) into predicted current car frame.
        # Taper slightly only at extreme full-lock hairpins so prediction never caps a 90/180-deg turn below 100%.
        pred_s, pred_l, pred_yaw = self._predict_pose_over_delay()
        if abs(pred_s) > 1e-6 or abs(pred_l) > 1e-6 or abs(pred_yaw) > 1e-6:
            lock_taper = 1.0 - 0.25 * max(0.0, min(1.0, (look_abs - 0.70) / 0.30))
            pred_s *= lock_taper
            pred_l *= lock_taper
            pred_yaw *= lock_taper
            ds = z_cam - pred_s
            dl = x_obs - pred_l
            cos_y = math.cos(pred_yaw)
            sin_y = math.sin(pred_yaw)
            s_eff = max(0.06, ds * cos_y + dl * sin_y)
            x_eff = -ds * sin_y + dl * cos_y
            # Sign-lock guard: ONLY on extreme hairpins (|look| > 0.80) prevent inverting steering into the
            # opposite ditch. On straights and normal corners (|look| <= 0.80), allow early counter-steering
            # across zero so the Smith Predictor damps overshoot instead of oscillating!
            if look_abs > 0.80 and (x_obs * x_eff < 0.0):
                x_eff = 0.0
            ld_eff = math.hypot(s_eff, x_eff)
        else:
            s_eff = z_cam
            x_eff = x_obs
            ld_eff = z_cam

        # Speed-adaptive Pure Pursuit denominator: grows with actual executed speed on straights to damp
        # high-speed zigzag, and shrinks back down inside corners for full-lock hairpin authority.
        exec_spd = self._cmd_history[-1][1].speed if self._cmd_history else self._last_speed
        speed_frac = max(0.0, min(1.0, exec_spd / 100.0))
        ld_speed_span = max(0.0, cfg.lookahead_max_m - cfg.lookahead_min_m)
        ld_pp = max(ld_eff, 0.11) + ld_speed_span * speed_frac * (1.0 - 0.85 * corner_intensity)

        # Pure Pursuit steering law on the current-frame target (s_eff, x_eff)
        alpha = math.atan2(x_eff, s_eff)
        delta_rad = math.atan((2.0 * cfg.wheelbase_m * math.sin(alpha)) / max(ld_pp, 0.11))

        max_steer_rad = math.radians(cfg.max_steer_deg)
        corner_boost = 1.0 + cfg.corner_turnin_gain * corner_intensity
        steer_linear = (delta_rad / max(max_steer_rad, 1e-4)) * cfg.steering_gain * corner_boost
        # RC Expo shaping: calm around center on straights, less expo during committed corners
        expo = max(0.0, min(0.90, cfg.steer_expo * (1.0 - 0.55 * corner_intensity)))
        mag = abs(steer_linear)
        shaped_mag = (1.0 - expo) * mag + expo * (mag * mag)
        steer_norm = math.copysign(shaped_mag, steer_linear)
        raw_wheel = max(0.0, min(100.0, WHEEL_CENTER + steer_norm * 50.0))

        # EMA smoothing + hard rate limit: smooth on straights, snappy commit on real corners
        eff_ema = cfg.steer_ema_alpha + (0.65 - cfg.steer_ema_alpha) * corner_intensity
        ema_wheel = eff_ema * raw_wheel + (1.0 - eff_ema) * self._last_wheel
        max_step = cfg.steer_rate_limit * dt_safe
        wheel = max(self._last_wheel - max_step, min(self._last_wheel + max_step, ema_wheel))

        # Dynamic speed control: fast on straights, INSTANT pre-corner & border-proximity braking
        steer_effort = abs(wheel - WHEEL_CENTER) / 50.0
        curve_penalty = math.exp(-cfg.speed_curvature_gain * (max(0.0, state.curvature) ** 1.25))
        steer_penalty = math.exp(-cfg.speed_steer_gain * (steer_effort ** 1.35))
        hdg_excess = max(0.0, abs(state.heading_error) - 0.22)
        heading_penalty = math.exp(-cfg.speed_heading_gain * hdg_excess)
        look_penalty = math.exp(-cfg.speed_lookahead_gain * max(0.0, look_abs - 0.16))
        lat_penalty = (
            1.0 if lat_abs < 0.35 else max(0.40, 1.0 - 0.85 * (lat_abs - 0.35))
        )

        speed_factor = min(curve_penalty, steer_penalty, heading_penalty, look_penalty) * lat_penalty
        target_speed = cfg.min_speed_pct + (cfg.max_speed_pct - cfg.min_speed_pct) * speed_factor
        # Asymmetric speed filter: brake immediately when approaching a corner, accelerate smoothly out
        spd_alpha = cfg.brake_ema_alpha if target_speed < self._last_speed else cfg.speed_ema_alpha
        speed = spd_alpha * target_speed + (1.0 - spd_alpha) * self._last_speed

        self._last_wheel = wheel
        self._last_speed = speed
        cmd = ControlCommand(wheel=wheel, speed=speed)
        self._record_command(cmd, dt_safe)
        return cmd
