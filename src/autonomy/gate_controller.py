"""Forward-biased sequential 10-gate navigation controller with map-assisted active reverse search (M9.4).

Driving philosophy:
  - Strongly biased to drive smoothly FORWARD using live camera ArUco detections.
  - Uses delay-compensated alignment (Smith Predictor) toward a pre-gate standoff point
    so the car enters straight through each 17 cm opening without clipping pillars.
  - Reverse (`SEARCH_REVERSE`) is strictly reserved for exceptional cases: lost line-of-sight
    for >0.40s, approaching a gate from behind (`side == 'back'`), or an unmakeable close offset.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass
from typing import Literal

from src.autonomy.gate_mapper import GateArenaMapper, MapSnapshot, MappedGate
from src.autonomy.gate_perception import GateObservation, GatePerceptionState, RivalObservation
from src.core.models import WHEEL_CENTER, ControlCommand
from src.simulator.physics import CarPhysicsConfig
from src.simulator.track import wrap_angle

GateControllerMode = Literal[
    "WAIT_GREEN",
    "APPROACH_GATE",
    "COMMIT_PASS",
    "SEARCH_REVERSE",
    "STUCK_RECOVERY",
    "FINISH",
]


@dataclass(frozen=True)
class GateControllerConfig:
    """Tunable parameters for Phase 2 sequential gate racing (calibrated to 2x2 m arena & 240 ms delay)."""

    gate_count: int = 10
    wait_for_traffic_light: bool = True
    no_anchor_release_s: float | None = 2.0  # If set (>0) and no #60 ever seen, release after N s; None = strict wait

    # Forward approach & steering (scaled for realistic 0.50 m/s forward / 0.38 m/s reverse car physics)
    cruise_speed_pct: float = 75.0          # Smooth controlled speed in 2x2 m (~0.38 m/s)
    align_speed_pct: float = 54.0           # Gentler speed on tight turns / final gate entry (~0.27 m/s)
    commit_speed_pct: float = 65.0          # Straight pass-through speed under arch (~0.32 m/s)
    reverse_speed_pct: float = 60.0         # Controlled reverse arc speed during SEARCH_REVERSE (~0.23 m/s)
    min_reverse_turn_speed_pct: float = 45.0  # Floor for full-lock physical reverse so wheel scrub never stalls
    steer_gain: float = 1.55                # Balanced pure-pursuit gain (crisp without rotational blur)
    steer_expo: float = 0.88                # Mild expo curve keeps gentle angles smooth & sharp angles strong
    steer_deadband_comp: float = 0.05       # Light servo deadband compensation near wheel=50%
    steer_smooth_alpha: float = 0.55        # Smooth command filtering to avoid jerky rotational motion blur
    delay_compensation_s: float = 0.24      # Matches ~240 ms physical/simulated loop latency

    # Pass confirmation & reverse fallback thresholds
    pass_trigger_fwd_m: float = 0.21        # Front distance where arch entry triggers COMMIT_PASS
    pass_trigger_lat_m: float = 0.058       # Tight lateral margin inside 17 cm opening (8.5cm half - car half-width)
    pass_trigger_max_bearing_deg: float = 16.0  # Require straight-ish entry angle before COMMIT_PASS
    close_exit_dist_m: float = 0.30         # If closer than this and gate exits FOV -> COMMIT_PASS
    commit_duration_s: float = 0.44         # Reference pass-through duration (used for safety timeout scaling)
    commit_clear_duration_s: float = 0.35   # Required continuous clear-of-FOV follow-through after gate disappears
    finish_commit_duration_s: float = 0.85  # Extra follow-through on Gate 10 so car crosses finish plane before braking
    lost_grace_s: float = 0.55              # Keep driving forward smoothly on momentary ArUco drops

    # Pre-gate standoff alignment & forward-arc geometric feasibility
    pre_gate_standoff_m: float = 0.26       # Early alignment point ahead of gate center (active from 60-80cm out)
    min_turn_radius_m: float = 0.22         # Effective minimum turning radius R_min for forward feasibility check
    safe_gate_half_lat_m: float = 0.055     # Safe lateral half-corridor inside gate opening
    unmakeable_close_m: float = 0.14        # Strictly too close + far off-center to fit -> reverse & re-align
    unmakeable_lat_m: float = 0.125

    # Phase 2B competitive 2-car race & stuck-recovery parameters (M11.1)
    race_mode: bool = False                 # Enables competitive speed, lateral overtaking & rival-aware recovery
    car_id: int = 1                         # Used to seed asymmetric random backoff & launch lane uniquely per car
    race_cruise_speed_pct: float = 52.0     # Higher competitive speed when race_mode=True
    overtake_lateral_offset_m: float = 0.052  # Safe side-by-side lane inside 17-21 cm gate opening
    overtake_open_offset_m: float = 0.132   # Decisive passing swing in open arena space before gate entry
    overtake_hold_s: float = 0.45           # Persist chosen passing lane while pulling alongside/past rival
    overtake_speed_boost: float = 1.16      # Throttle surge in open arena while actively overtaking
    race_launch_lane_offset_m: float = 0.018  # Gentle Gate 1 lane split only when centered far from gate
    stuck_detect_s: float = 0.72            # True physical stall duration under throttle before STUCK_RECOVERY
    stuck_motion_thresh: float = 1.35       # Low frame-motion threshold indicating physical stall


@dataclass(frozen=True)
class GateControlDecision:
    """Controller output + rich state metadata for HUD overlay and telemetry logging."""

    command: ControlCommand
    mode: GateControllerMode
    target_gate: int | None
    gates_passed: int
    just_passed_gate: int | None
    last_split_time_s: float | None
    split_times: tuple[float, ...]
    aim_point_world: tuple[float, float] | None = None
    using_map_guidance: bool = False
    rival_alert: bool = False


class GateNavigationController:
    """State-machine controller combining visual gate servoing, Smith delay prediction, and 2D SLAM."""

    def __init__(
        self,
        config: GateControllerConfig | None = None,
        *,
        physics_config: CarPhysicsConfig | None = None,
    ) -> None:
        self.config = config or GateControllerConfig()
        self.physics_config = physics_config or CarPhysicsConfig()

        self._mode: GateControllerMode = "WAIT_GREEN" if self.config.wait_for_traffic_light else "APPROACH_GATE"
        self._target_gate: int | None = 1
        self._gates_passed: int = 0
        self._split_times: list[float] = []
        self._race_start_t: float | None = None
        self._wait_elapsed_s: float = 0.0
        self._ever_saw_traffic_light: bool = False

        # Approach & pass tracking
        self._lost_timer_s: float = 0.0
        self._commit_timer_s: float = 0.0
        self._commit_clear_timer_s: float = 0.0
        self._commit_wheel: float = WHEEL_CENTER
        self._min_seen_dist_m: float = 99.0
        self._last_front_bearing_rad: float = 0.0
        self._last_front_fwd_m: float = 99.0
        self._last_front_right_m: float = 0.0
        self._back_obs_streak: int = 0

        # Active reverse-search state & anti-vertigo blind-map guard
        self._search_phase_timer_s: float = 0.0
        self._search_dir: int = 1            # +1 = swing nose right (wheel=0 in rev), -1 = swing nose left
        self._search_subphase: Literal["reverse", "forward_reposition"] = "reverse"
        self._search_cycle_count: int = 0
        self._blind_map_attempts: int = 0
        self._blind_map_elapsed_s: float = 0.0

        # Delay-compensation queue, effective speed scale & output smoothing
        self._cmd_history: deque[tuple[float, ControlCommand]] = deque(maxlen=32)
        self._last_wheel: float = WHEEL_CENTER
        self._last_speed: float = 0.0
        self._last_executed_speed: float = 0.0
        self._effective_speed_scale: float = 1.0

        # M11.1 Stuck detection & asymmetric randomized recovery
        self._recovery_rng = random.Random(10007 * int(self.config.car_id) + 53)
        self._stuck_timer_s: float = 0.0
        self._stuck_ref_dist_m: float | None = None
        self._recovery_timer_s: float = 0.0
        self._recovery_duration_s: float = 0.55
        self._recovery_dir: int = 1 if (self.config.car_id % 2 == 1) else -1
        self._recovery_cooldown_s: float = 0.0
        self._recovery_bias_timer_s: float = 0.0
        self._overtake_timer_s: float = 0.0
        self._overtake_side: float = 1.0 if (self.config.car_id % 2 == 1) else -1.0

    def reset(self) -> None:
        self._mode = "WAIT_GREEN" if self.config.wait_for_traffic_light else "APPROACH_GATE"
        self._target_gate = 1
        self._gates_passed = 0
        self._split_times.clear()
        self._race_start_t = None
        self._wait_elapsed_s = 0.0
        self._ever_saw_traffic_light = False
        self._reset_gate_trackers()
        self._cmd_history.clear()
        self._last_wheel = WHEEL_CENTER
        self._last_speed = 0.0
        self._last_executed_speed = 0.0
        self._recovery_rng = random.Random(10007 * int(self.config.car_id) + 53)
        self._stuck_timer_s = 0.0
        self._stuck_ref_dist_m = None
        self._recovery_timer_s = 0.0
        self._recovery_cooldown_s = 0.0
        self._recovery_bias_timer_s = 0.0
        self._overtake_timer_s = 0.0
        self._overtake_side = 1.0 if (self.config.car_id % 2 == 1) else -1.0

    def _reset_gate_trackers(self) -> None:
        self._lost_timer_s = 0.0
        self._commit_timer_s = 0.0
        self._commit_clear_timer_s = 0.0
        self._commit_wheel = WHEEL_CENTER
        self._min_seen_dist_m = 99.0
        self._last_front_bearing_rad = 0.0
        self._last_front_fwd_m = 99.0
        self._last_front_right_m = 0.0
        self._back_obs_streak = 0
        self._search_phase_timer_s = 0.0
        self._search_subphase = "reverse"
        self._search_cycle_count = 0
        self._blind_map_attempts = 0
        self._blind_map_elapsed_s = 0.0
        self._stuck_timer_s = 0.0
        self._stuck_ref_dist_m = None
        self._overtake_timer_s = 0.0

    def set_delay_compensation_s(self, delay_s: float) -> None:
        self.config = GateControllerConfig(
            **{**self.config.__dict__, "delay_compensation_s": max(0.0, min(1.0, float(delay_s)))}
        )

    def set_effective_speed_scale(self, scale: float) -> None:
        """Inform controller of effective speed multiplier (e.g. (auto_speed_pct/100) * cal.speed_scale)."""
        self._effective_speed_scale = max(0.10, min(1.50, float(scale)))

    def notify_executed_command(self, cmd: ControlCommand, dt: float) -> None:
        """Record actual executed command (after speed scaling) for Smith Predictor and speed-aware guards."""
        self._cmd_history.append((max(0.005, float(dt)), cmd))
        self._last_executed_speed = float(cmd.speed)

    def _effective_forward_speed_pct(self) -> float:
        """Estimate actual executed forward speed % (after auto_speed_pct and car speed_scale)."""
        if self._cmd_history:
            return float(self._last_executed_speed)
        return float(self._last_speed) * self._effective_speed_scale

    def _predict_pending_yaw_and_dist(self) -> tuple[float, float]:
        """Integrate queued commands over delay_compensation_s to estimate in-flight yaw & forward motion."""
        delay_rem = self.config.delay_compensation_s
        if delay_rem <= 1e-3 or not self._cmd_history:
            return 0.0, 0.0

        cfg = self.physics_config
        pred_yaw = 0.0
        pred_dist = 0.0
        # Walk newest-to-oldest up to delay_compensation_s
        for dt, cmd in reversed(self._cmd_history):
            step_dt = min(dt, delay_rem)
            v = (cmd.speed / 100.0) * (cfg.max_speed_mps if cmd.speed >= 0.0 else cfg.max_reverse_speed_mps)
            steer_rad = ((cmd.wheel - WHEEL_CENTER) / 50.0) * math.radians(cfg.max_steer_deg)
            yaw_rate = (v / cfg.wheelbase_m) * math.tan(steer_rad)
            pred_yaw += yaw_rate * step_dt
            pred_dist += v * step_dt
            delay_rem -= step_dt
            if delay_rem <= 1e-4:
                break
        return pred_yaw, pred_dist

    def _compute_forward_steering(
        self,
        fwd_m: float,
        right_m: float,
        *,
        smooth: bool = True,
        slow_sharp: bool = False,
        overtaking: bool = False,
    ) -> tuple[float, float]:
        """Compute delay-compensated Pure Pursuit wheel % (with deadband/expo shaping) and target forward speed %."""
        pred_yaw, pred_dist = self._predict_pending_yaw_and_dist()

        # Transform target into predicted future car pose after command latency
        adj_fwd = max(0.08, fwd_m - pred_dist * 0.65)
        c_y, s_y = math.cos(-pred_yaw), math.sin(-pred_yaw)
        fut_fwd = adj_fwd * c_y - right_m * s_y
        fut_right = adj_fwd * s_y + right_m * c_y

        lookahead = max(0.18, math.hypot(fut_fwd, fut_right))
        alpha = math.atan2(fut_right, max(0.05, fut_fwd))

        # Pure pursuit curvature kappa = 2*sin(alpha)/L
        kappa = (2.0 * math.sin(alpha)) / lookahead
        gain = self.config.steer_gain * (1.20 if slow_sharp else 1.0)
        steer_rad = math.atan(self.physics_config.wheelbase_m * kappa * gain)
        max_steer = math.radians(self.physics_config.max_steer_deg)
        steer_norm = max(-1.0, min(1.0, steer_rad / max(1e-4, max_steer)))

        # Nonlinear expo + smooth deadband compensation near wheel=50% so 15-25 deg errors produce ~75-90% wheel
        abs_sn = abs(steer_norm)
        if abs_sn > 1e-4:
            db = self.config.steer_deadband_comp * min(1.0, abs_sn / 0.04)
            shaped = math.copysign(db + (1.0 - db) * (abs_sn ** self.config.steer_expo), steer_norm)
        else:
            shaped = 0.0
        raw_wheel = WHEEL_CENTER + max(-1.0, min(1.0, shaped)) * 50.0

        if smooth and not slow_sharp:
            a = self.config.steer_smooth_alpha
            wheel = a * raw_wheel + (1.0 - a) * self._last_wheel
        else:
            wheel = raw_wheel
        wheel = max(0.0, min(100.0, wheel))

        # Slow smoothly for sharp turns or close gate entry — EXCEPT during active open-arena overtaking
        # (lookahead > 0.34 m), where we apply a decisive passing boost instead of braking back behind the rival!
        base_cruise = self.config.race_cruise_speed_pct if self.config.race_mode else self.config.cruise_speed_pct
        steer_effort = abs(wheel - WHEEL_CENTER) / 50.0
        if overtaking and (not slow_sharp) and lookahead > 0.34 and steer_effort < 0.70:
            boosted_cruise = min(92.0, base_cruise * self.config.overtake_speed_boost)
            speed = boosted_cruise * (1.0 - 0.18 * steer_effort)
            speed = max(base_cruise * 0.96, min(92.0, speed))
        else:
            dist_slow = 1.0 if lookahead > 0.38 else max(0.68, lookahead / 0.38)
            speed = base_cruise * (1.0 - 0.36 * steer_effort) * dist_slow
            if slow_sharp:
                speed = min(speed, self.config.align_speed_pct * 0.78)
                speed = max(self.config.align_speed_pct * 0.65, speed)
            else:
                speed = max(self.config.align_speed_pct * 0.80, min(base_cruise, speed))
        return wheel, speed

    def _assess_forward_arc_feasibility(self, obs: GateObservation) -> Literal["ok", "slow_sharp", "unmakeable"]:
        """Check geometrically via R_min whether a forward arc can safely enter the gate without clipping pillars."""
        fwd = obs.forward_m
        lat = abs(obs.right_m)
        bearing_deg = abs(math.degrees(obs.bearing_rad))
        r_min = max(0.10, float(self.config.min_turn_radius_m))
        safe_lat = float(self.config.safe_gate_half_lat_m)

        # Stage B — Extreme geometric impossibility: turning circle R_min cannot reach |lat| <= safe_lat before gate!
        req_lat_shift = max(0.0, lat - safe_lat)
        outside_turn_circle = (
            fwd < 0.28
            and obs.distance_m < 0.34
            and req_lat_shift > 0.0
            and (fwd * fwd + lat * lat) < (2.0 * r_min * req_lat_shift)
        )
        if (
            outside_turn_circle
            or (fwd < 0.22 and lat > 0.075)
            or (fwd < 0.26 and obs.distance_m < 0.30 and bearing_deg > 32.0)
            or (fwd < self.config.unmakeable_close_m and lat > self.config.unmakeable_lat_m)
        ):
            return "unmakeable"

        # Stage A — Borderline close line: proactively slow down and turn hard BEFORE reverse is ever needed!
        if fwd < 0.45 and (bearing_deg > 15.0 or lat > 0.05):
            return "slow_sharp"
        return "ok"

    def _enter_stuck_recovery(self, rival: RivalObservation) -> None:
        """Enter short asymmetric STUCK_RECOVERY only when physically pinned/blocked."""
        self._mode = "STUCK_RECOVERY"
        self._stuck_timer_s = 0.0
        self._stuck_ref_dist_m = None
        self._overtake_timer_s = 0.0
        self._recovery_timer_s = 0.0
        # Short randomized backoff (0.32..0.58 s) breaks symmetry fast and resumes forward racing!
        self._recovery_duration_s = self._recovery_rng.uniform(0.32, 0.58)
        if self.config.race_mode and rival.detected:
            # Steer away from rival's side when reversing so next forward push overtakes cleanly
            self._recovery_dir = -1 if rival.right_m >= 0.0 else 1
        else:
            # Alternate side with slight random flip
            self._recovery_dir = -self._recovery_dir if self._recovery_rng.random() < 0.75 else self._recovery_dir

    def _update_stuck_detector(
        self,
        perception: GatePerceptionState,
        front_obs: GateObservation | None,
        dt: float,
    ) -> bool:
        """Return True ONLY when car is genuinely physically stalled/blocked despite forward throttle."""
        if self._recovery_cooldown_s > 0.0:
            self._recovery_cooldown_s = max(0.0, self._recovery_cooldown_s - dt)
            self._stuck_timer_s = 0.0
            self._stuck_ref_dist_m = None
            return False

        eff_speed = self._effective_forward_speed_pct()
        # Never count as stuck if not commanding forward throttle OR effective speed is crawling very slowly
        if self._last_speed <= 18.0 or eff_speed < 12.0:
            self._stuck_timer_s = max(0.0, self._stuck_timer_s - dt * 1.5)
            self._stuck_ref_dist_m = None
            return False

        speed_ratio = max(0.25, min(1.0, eff_speed / 45.0))
        close_rival = (
            self.config.race_mode
            and perception.rival.detected
            and perception.rival.distance_m < 0.22
            and abs(perception.rival.right_m) < 0.11
        )
        progress_thresh_m = max(0.015, 0.03 * speed_ratio)
        marker_stalled = False
        if front_obs is not None:
            if self._stuck_ref_dist_m is None:
                self._stuck_ref_dist_m = front_obs.distance_m
            elif (self._stuck_ref_dist_m - front_obs.distance_m) >= progress_thresh_m:
                # Making forward progress toward target gate (even slowly at 25% speed) -> reset stuck timer!
                self._stuck_ref_dist_m = front_obs.distance_m
                self._stuck_timer_s = 0.0
                return False
            else:
                marker_stalled = True

        # Golden rule: if the camera clearly sees scene motion consistent with current speed, the car is NOT stuck.
        # Exception: when pinned nose-to-nose against a close blocking rival and steering hard, bumper wiggle can
        # produce high pixel motion (10..22) even while gate distance is completely stalled (marker_stalled=True).
        motion_cancel_thresh = 24.0 if (close_rival and marker_stalled) else max(0.85, 2.2 * speed_ratio)
        if perception.motion_score >= motion_cancel_thresh:
            self._stuck_timer_s = max(0.0, self._stuck_timer_s - dt * 2.0)
            if front_obs is not None:
                self._stuck_ref_dist_m = (
                    min(self._stuck_ref_dist_m, front_obs.distance_m)
                    if self._stuck_ref_dist_m is not None
                    else front_obs.distance_m
                )
            return False

        eff_motion_thresh = self.config.stuck_motion_thresh * max(0.35, speed_ratio)
        low_motion = perception.motion_score < eff_motion_thresh

        if low_motion or marker_stalled:
            self._stuck_timer_s += dt
        else:
            self._stuck_timer_s = max(0.0, self._stuck_timer_s - dt * 1.5)

        eff_detect_s = self.config.stuck_detect_s / max(0.35, speed_ratio)
        req_s = eff_detect_s * (0.72 if close_rival else 1.0)
        return self._stuck_timer_s >= req_s

    def _apply_rival_overtake_offset(
        self,
        aim_fwd: float,
        aim_right: float,
        rival: RivalObservation,
        front_obs: GateObservation | None,
    ) -> tuple[float, bool]:
        """Aggressive, persistent lateral overtaking with hysteresis so cars pull alongside & pass instead of convoying."""
        if not self.config.race_mode:
            return aim_right, False

        overtaking = False
        default_side = 1.0 if (self.config.car_id % 2 == 1) else -1.0

        if rival.detected and rival.distance_m < 0.72:
            if front_obs is not None and rival.distance_m <= (front_obs.distance_m + 0.15):
                rival_rel_gate = rival.right_m - front_obs.right_m
                if abs(rival.right_m) < 0.125 or abs(rival_rel_gate) < 0.088:
                    overtaking = True
                    # Hold previously committed passing side unless the rival actively moved into that lane!
                    if self._overtake_timer_s > 0.0 and (rival_rel_gate * self._overtake_side) < 0.02:
                        pass_sign = self._overtake_side
                    elif abs(rival_rel_gate) < 0.02:
                        pass_sign = default_side
                    else:
                        pass_sign = -1.0 if rival_rel_gate >= 0.0 else 1.0
                    self._overtake_side = pass_sign
                    self._overtake_timer_s = self.config.overtake_hold_s

                    if front_obs.distance_m <= 0.34:
                        # Inside/near gate arch: thread side-by-side cleanly without clipping pillars
                        target_right = front_obs.right_m + pass_sign * self.config.overtake_lateral_offset_m
                        aim_right = max(front_obs.right_m - 0.068, min(front_obs.right_m + 0.068, target_right))
                    else:
                        # Smoothly taper wide open-arena passing swing into the gate slot from 52 cm -> 34 cm
                        open_t = min(1.0, (front_obs.distance_m - 0.34) / 0.18)
                        eff_off = self.config.overtake_lateral_offset_m + open_t * (
                            self.config.overtake_open_offset_m - self.config.overtake_lateral_offset_m
                        )
                        aim_right += pass_sign * eff_off
            elif front_obs is None and rival.distance_m < 0.58 and abs(rival.right_m) < 0.13:
                overtaking = True
                if self._overtake_timer_s > 0.0 and (rival.right_m * self._overtake_side) < 0.02:
                    pass_sign = self._overtake_side
                elif abs(rival.right_m) < 0.02:
                    pass_sign = default_side
                else:
                    pass_sign = -1.0 if rival.right_m >= 0.0 else 1.0
                self._overtake_side = pass_sign
                self._overtake_timer_s = self.config.overtake_hold_s
                aim_right += pass_sign * self.config.overtake_open_offset_m

        # Overtake commit hold: keep our passing lane while pulling alongside (only on straightish gate approaches)
        if (not overtaking) and self._overtake_timer_s > 0.0 and front_obs is not None:
            if abs(math.degrees(front_obs.bearing_rad)) <= 22.0:
                overtaking = self._overtake_timer_s >= (self.config.overtake_hold_s * 0.45)
                hold_frac = min(1.0, self._overtake_timer_s / max(0.20, self.config.overtake_hold_s * 0.55))
                if front_obs.distance_m <= 0.38:
                    target_right = front_obs.right_m + self._overtake_side * (
                        self.config.overtake_lateral_offset_m * 0.72 * hold_frac
                    )
                    aim_right = max(front_obs.right_m - 0.060, min(front_obs.right_m + 0.060, target_right))
                else:
                    open_t = min(1.0, (front_obs.distance_m - 0.34) / 0.18)
                    eff_off = self.config.overtake_lateral_offset_m + open_t * (
                        self.config.overtake_open_offset_m - self.config.overtake_lateral_offset_m
                    )
                    aim_right += self._overtake_side * (eff_off * 0.65 * hold_frac)

        if (not overtaking) and self._recovery_bias_timer_s > 0.0:
            bias = (1.0 if self._recovery_dir >= 0 else -1.0) * self.config.overtake_lateral_offset_m
            if front_obs is not None and front_obs.distance_m <= 0.34:
                aim_right = max(front_obs.right_m - 0.068, min(front_obs.right_m + 0.068, aim_right + bias))
            else:
                aim_right += bias * 1.4

        return aim_right, overtaking

    def _compute_aim_in_car_frame(
        self,
        obs: GateObservation,
        *,
        next_gate_right_rel_m: float | None = None,
    ) -> tuple[float, float]:
        """Blend smoothly from early pre-gate centerline standoff (active from 60-80cm) into gate center.

        Single-marker observations have unreliable planar yaw (can flip +/-60 deg), so they always
        aim directly at the gate center with zero standoff offset.
        When Gate k+1's direction is known, gently bias (+/-2.5 cm) entry angle so the car exits Gate k
        already pointing toward Gate k+1.
        """
        if len(obs.marker_ids) < 2 or obs.distance_m <= 0.24:
            return obs.forward_m, obs.right_m

        # Blend standoff smoothly from 0 at 0.24 m to full pre_gate_standoff_m by 0.65 m (early centerline alignment!)
        blend = min(1.0, (obs.distance_m - 0.24) / 0.41)
        standoff = self.config.pre_gate_standoff_m * blend

        # Clamp rel_gate_yaw so noisy oblique estimates cannot swing wildly sideways
        clamped_yaw = max(-math.radians(40.0), min(math.radians(40.0), obs.rel_gate_yaw_rad))

        # Gate forward (+gy) in car frame is (cos(rel_yaw), sin(rel_yaw))
        pre_fwd = obs.forward_m - standoff * math.cos(clamped_yaw)
        pre_right = obs.right_m - standoff * math.sin(clamped_yaw)

        # Gentle Gate k -> Gate k+1 exit-angle shaping (+/-2.5 cm inside safe gate corridor)
        if next_gate_right_rel_m is not None and abs(next_gate_right_rel_m) > 0.12 and abs(obs.right_m) < 0.08:
            # Shift pre-gate standoff slightly opposite to k+1 so the entry arc naturally points toward k+1 on exit!
            bias = -math.copysign(min(0.025, 0.025 * blend), next_gate_right_rel_m)
            pre_right += bias

        # If pre-gate point ends up behind us, aim straight for the gate center!
        if pre_fwd < 0.08:
            return obs.forward_m, obs.right_m

        # Guard: standoff offset must NEVER flip steering sign away from a clearly off-center gate
        if abs(obs.right_m) > 0.06 and (obs.right_m * pre_right) < 0.0:
            pre_right = 0.25 * obs.right_m

        # Guard: never turn more than 32 deg away from the actual gate bearing (keeps gate inside camera FOV)
        aim_bearing = math.atan2(pre_right, pre_fwd)
        if abs(aim_bearing - obs.bearing_rad) > math.radians(32.0):
            return obs.forward_m, obs.right_m

        return pre_fwd, pre_right

    def _next_gate_lateral_hint(
        self,
        front_obs: GateObservation,
        perception: GatePerceptionState,
        snap: MapSnapshot,
    ) -> float | None:
        """Return Gate k+1's lateral offset relative to Gate k (in car frame) if visible or trusted-mapped."""
        if self._target_gate is None or self._target_gate >= self.config.gate_count:
            return None
        next_id = self._target_gate + 1
        next_obs = perception.observation_for(next_id)
        if next_obs is not None and next_obs.side == "front":
            return next_obs.right_m - front_obs.right_m
        mapped_next = snap.gates.get(next_id)
        if mapped_next is not None and mapped_next.trusted_anchor_obs > 0:
            _nf, nr = self._world_to_car_frame(mapped_next.x_m, mapped_next.y_m, snap)
            return nr - front_obs.right_m
        return None

    @staticmethod
    def _mapped_gate_aim_world(mapped: MappedGate, standoff_m: float) -> tuple[float, float]:
        """Use front_approach_point ONLY when the mapped gate has trusted multi-marker yaw observations."""
        if mapped.trusted_anchor_obs > 0:
            return mapped.front_approach_point(standoff_m)
        return mapped.x_m, mapped.y_m

    @staticmethod
    def _world_to_car_frame(
        wx: float,
        wy: float,
        snap: MapSnapshot,
    ) -> tuple[float, float]:
        dx = wx - snap.car_x
        dy = wy - snap.car_y
        c, s = math.cos(snap.car_heading), math.sin(snap.car_heading)
        fwd = dx * c + dy * s
        right = -dx * s + dy * c
        return fwd, right

    def _advance_passed_gate(
        self,
        mapper: GateArenaMapper,
        timestamp: float,
    ) -> int:
        assert self._target_gate is not None
        passed = self._target_gate
        if self._race_start_t is None:
            self._race_start_t = timestamp
        split = round(max(0.0, timestamp - self._race_start_t), 3)
        self._split_times.append(split)
        mapper.mark_gate_passed(passed, timestamp)
        self._gates_passed += 1
        self._reset_gate_trackers()

        if self._gates_passed >= self.config.gate_count:
            self._target_gate = None
            self._mode = "FINISH"
        else:
            self._target_gate = passed + 1
            self._mode = "APPROACH_GATE"
        return passed

    def _enter_search_reverse(self, snap: MapSnapshot, back_obs: GateObservation | None = None) -> None:
        self._mode = "SEARCH_REVERSE"
        self._search_phase_timer_s = 0.0
        self._search_subphase = "reverse"
        self._search_cycle_count = 0

        # Choose initial nose-swing direction intelligently from map or last seen side
        desired_bearing = self._last_front_bearing_rad
        if back_obs is not None:
            # Swing toward the side that brings us around to the front face
            desired_bearing = back_obs.bearing_rad + (math.pi * 0.5 if back_obs.right_m >= 0.0 else -math.pi * 0.5)
        elif self._target_gate is not None:
            mapped = snap.gates.get(self._target_gate)
            if mapped is not None:
                if mapped.trusted_anchor_obs > 0:
                    px, py = mapped.front_approach_point(self.config.pre_gate_standoff_m)
                    fwd_m, right_m = self._world_to_car_frame(px, py, snap)
                    desired_bearing = math.atan2(right_m, fwd_m)
                elif self._last_front_fwd_m < 3.0 and abs(self._last_front_bearing_rad) > math.radians(5.0):
                    # Untrusted single-marker map gate: trust our last direct camera bearing instead
                    desired_bearing = self._last_front_bearing_rad
                else:
                    fwd_m, right_m = self._world_to_car_frame(mapped.x_m, mapped.y_m, snap)
                    desired_bearing = math.atan2(right_m, fwd_m)
        self._search_dir = 1 if desired_bearing >= 0.0 else -1

    def compute(
        self,
        perception: GatePerceptionState,
        mapper: GateArenaMapper,
        dt: float,
    ) -> GateControlDecision:
        """Compute next ControlCommand and update navigation state machine."""
        dt = max(0.005, min(0.25, float(dt)))
        snap = mapper.snapshot()
        just_passed: int | None = None
        aim_world: tuple[float, float] | None = None
        using_map = False

        if self._race_start_t is None:
            self._race_start_t = perception.timestamp

        # 1. FINISH state
        if self._mode == "FINISH" or self._target_gate is None:
            self._last_wheel = WHEEL_CENTER
            return GateControlDecision(
                command=ControlCommand.stop(),
                mode="FINISH",
                target_gate=None,
                gates_passed=self._gates_passed,
                just_passed_gate=None,
                last_split_time_s=self._split_times[-1] if self._split_times else None,
                split_times=tuple(self._split_times),
            )

        # 2. WAIT_GREEN state (Gate 1 start traffic light)
        if self._mode == "WAIT_GREEN":
            self._wait_elapsed_s += dt
            tl = perception.traffic_light
            if tl.anchor_detected:
                self._ever_saw_traffic_light = True
            release_s = self.config.no_anchor_release_s
            if tl.green_confirmed:
                self._mode = "APPROACH_GATE"
                self._race_start_t = perception.timestamp
            elif (
                (not self._ever_saw_traffic_light)
                and release_s is not None
                and release_s > 0.0
                and self._wait_elapsed_s >= release_s
            ):
                # No traffic light present on track -> auto-release cleanly
                self._mode = "APPROACH_GATE"
                self._race_start_t = perception.timestamp
            else:
                self._last_wheel = WHEEL_CENTER
                return GateControlDecision(
                    command=ControlCommand.stop(),
                    mode="WAIT_GREEN",
                    target_gate=self._target_gate,
                    gates_passed=self._gates_passed,
                    just_passed_gate=None,
                    last_split_time_s=None,
                    split_times=tuple(self._split_times),
                )

        # Handle bad/corrupted frame gracefully without triggering sudden reverse
        if not perception.is_valid:
            cmd = ControlCommand(wheel=self._last_wheel, speed=0.0)
            return GateControlDecision(
                command=cmd,
                mode=self._mode,
                target_gate=self._target_gate,
                gates_passed=self._gates_passed,
                just_passed_gate=None,
                last_split_time_s=self._split_times[-1] if self._split_times else None,
                split_times=tuple(self._split_times),
            )

        target_obs = perception.target_observation
        front_obs = target_obs if (target_obs is not None and target_obs.side == "front") else None
        back_obs = target_obs if (target_obs is not None and target_obs.side == "back") else None
        mapped_target: MappedGate | None = snap.gates.get(self._target_gate)
        rival = perception.rival
        rival_ahead = (
            self.config.race_mode
            and rival.detected
            and rival.distance_m < 0.52
            and abs(rival.right_m) < 0.11
        )
        if self._recovery_bias_timer_s > 0.0:
            self._recovery_bias_timer_s = max(0.0, self._recovery_bias_timer_s - dt)
        if self._overtake_timer_s > 0.0:
            self._overtake_timer_s = max(0.0, self._overtake_timer_s - dt)

        # 2b. STUCK_RECOVERY state (asymmetric reverse + lateral offset with randomized backoff)
        if self._mode == "STUCK_RECOVERY":
            self._recovery_timer_s += dt
            if self._recovery_timer_s >= self._recovery_duration_s:
                self._mode = "APPROACH_GATE"
                self._recovery_cooldown_s = 1.35
                self._recovery_bias_timer_s = 1.35
                self._lost_timer_s = 0.0
            else:
                # Reverse while swinging nose away from obstacle/rival
                rev_wheel = 10.0 if self._recovery_dir >= 0 else 90.0
                cmd = ControlCommand(wheel=rev_wheel, speed=-max(38.0, self.config.reverse_speed_pct))
                self._last_wheel = cmd.wheel
                self._last_speed = cmd.speed
                return GateControlDecision(
                    command=cmd,
                    mode="STUCK_RECOVERY",
                    target_gate=self._target_gate,
                    gates_passed=self._gates_passed,
                    just_passed_gate=None,
                    last_split_time_s=self._split_times[-1] if self._split_times else None,
                    split_times=tuple(self._split_times),
                    rival_alert=True,
                )

        # Check for physical stall / gate-blockage collision during forward modes
        if self._mode in ("APPROACH_GATE", "COMMIT_PASS") and self._update_stuck_detector(perception, front_obs, dt):
            self._enter_stuck_recovery(rival)
            rev_wheel = 10.0 if self._recovery_dir >= 0 else 90.0
            cmd = ControlCommand(wheel=rev_wheel, speed=-max(38.0, self.config.reverse_speed_pct))
            self._last_wheel = cmd.wheel
            self._last_speed = cmd.speed
            return GateControlDecision(
                command=cmd,
                mode="STUCK_RECOVERY",
                target_gate=self._target_gate,
                gates_passed=self._gates_passed,
                just_passed_gate=None,
                last_split_time_s=self._split_times[-1] if self._split_times else None,
                split_times=tuple(self._split_times),
                rival_alert=True,
            )

        # 3. COMMIT_PASS state (straight push through gate opening; only confirm pass AFTER front exits FOV!)
        if self._mode == "COMMIT_PASS":
            self._commit_timer_s += dt
            is_finish_gate = self._target_gate >= self.config.gate_count

            # Scale clear follow-through duration inversely with effective speed so low-speed runs clear the gate fully
            speed_factor = max(0.20, min(1.0, self._effective_speed_scale))
            if self._cmd_history and self._last_executed_speed > 1.0 and self.config.commit_speed_pct > 1.0:
                exec_ratio = self._last_executed_speed / self.config.commit_speed_pct
                speed_factor = max(0.20, min(1.0, min(speed_factor, exec_ratio)))

            base_clear_s = self.config.finish_commit_duration_s if is_finish_gate else self.config.commit_clear_duration_s
            clear_dur_s = min(base_clear_s * 4.5, base_clear_s / speed_factor)
            safety_timeout_s = min(6.0, max(2.2, (self.config.commit_duration_s * 4.5) / speed_factor))

            # Golden rule: while front_obs is visible at ANY distance, the car is physically BEFORE the gate!
            if front_obs is not None:
                self._commit_clear_timer_s = 0.0
                feas = self._assess_forward_arc_feasibility(front_obs)
                # If drifted outside safe corridor (>6.5cm) and already unmakeable -> short targeted reverse before collision!
                if abs(front_obs.right_m) > 0.065 and feas == "unmakeable":
                    self._enter_search_reverse(snap)
                    self._commit_timer_s = 0.0
                    rev_wheel = 4.0 if front_obs.right_m >= 0.0 else 96.0
                    self._last_wheel = rev_wheel
                    self._last_speed = -self.config.reverse_speed_pct
                    return GateControlDecision(
                        command=ControlCommand(wheel=rev_wheel, speed=self._last_speed),
                        mode="SEARCH_REVERSE",
                        target_gate=self._target_gate,
                        gates_passed=self._gates_passed,
                        just_passed_gate=None,
                        last_split_time_s=self._split_times[-1] if self._split_times else None,
                        split_times=tuple(self._split_times),
                    )
                # Abort back to APPROACH_GATE if too far, drifted >6.5cm off-center, or safety timeout elapsed (never fake pass!)
                if (
                    front_obs.forward_m > (self.config.pass_trigger_fwd_m + 0.07)
                    or abs(front_obs.right_m) > 0.065
                    or self._commit_timer_s >= safety_timeout_s
                ):
                    self._mode = "APPROACH_GATE"
                    self._commit_timer_s = 0.0
                    next_hint = self._next_gate_lateral_hint(front_obs, perception, snap)
                    aim_fwd, aim_right = self._compute_aim_in_car_frame(front_obs, next_gate_right_rel_m=next_hint)
                    aim_right, overtaking = self._apply_rival_overtake_offset(aim_fwd, aim_right, rival, front_obs)
                    wheel, speed = self._compute_forward_steering(
                        aim_fwd, aim_right, slow_sharp=(feas == "slow_sharp"), overtaking=overtaking
                    )
                    self._last_wheel = wheel
                    self._last_speed = speed
                    return GateControlDecision(
                        command=ControlCommand(wheel=wheel, speed=speed),
                        mode="APPROACH_GATE",
                        target_gate=self._target_gate,
                        gates_passed=self._gates_passed,
                        just_passed_gate=None,
                        last_split_time_s=self._split_times[-1] if self._split_times else None,
                        split_times=tuple(self._split_times),
                        rival_alert=overtaking or rival_ahead,
                    )

                # Still approaching straight into the opening: keep crisp centering authority (up to +/-28%)
                trim = max(-28.0, min(28.0, front_obs.right_m * 320.0))
                self._commit_wheel = 0.55 * self._commit_wheel + 0.45 * (WHEEL_CENTER + trim)
                cmd = ControlCommand(wheel=self._commit_wheel, speed=self.config.commit_speed_pct)
                self._last_wheel = cmd.wheel
                self._last_speed = cmd.speed
                return GateControlDecision(
                    command=cmd,
                    mode=self._mode,
                    target_gate=self._target_gate,
                    gates_passed=self._gates_passed,
                    just_passed_gate=None,
                    last_split_time_s=self._split_times[-1] if self._split_times else None,
                    split_times=tuple(self._split_times),
                )

            # Target gate front has exited FOV -> accumulate continuous disappearance + follow-through timer!
            self._commit_clear_timer_s += dt
            next_obs = perception.observation_for(self._target_gate + 1) if not is_finish_gate else None
            early_clear_min_s = min(1.0, 0.25 / max(0.25, speed_factor))
            early_confirm = (
                (not is_finish_gate)
                and self._commit_clear_timer_s >= early_clear_min_s
                and next_obs is not None
                and next_obs.side == "front"
                and next_obs.distance_m < 1.15
            )
            if self._commit_clear_timer_s >= clear_dur_s or early_confirm:
                just_passed = self._advance_passed_gate(mapper, perception.timestamp)
                # Fall through cleanly to next gate on the following frame (or stop if FINISH)
                if self._mode == "FINISH":
                    return GateControlDecision(
                        command=ControlCommand.stop(),
                        mode="FINISH",
                        target_gate=None,
                        gates_passed=self._gates_passed,
                        just_passed_gate=just_passed,
                        last_split_time_s=self._split_times[-1] if self._split_times else None,
                        split_times=tuple(self._split_times),
                    )
                cmd = ControlCommand(wheel=WHEEL_CENTER, speed=self.config.align_speed_pct)
            else:
                cmd = ControlCommand(wheel=self._commit_wheel, speed=self.config.commit_speed_pct)

            self._last_wheel = cmd.wheel
            self._last_speed = cmd.speed
            return GateControlDecision(
                command=cmd,
                mode=self._mode,
                target_gate=self._target_gate,
                gates_passed=self._gates_passed,
                just_passed_gate=just_passed,
                last_split_time_s=self._split_times[-1] if self._split_times else None,
                split_times=tuple(self._split_times),
            )

        # 4. SEARCH_REVERSE state (exceptional fallback ONLY when no line-of-sight, rear sighting, or unmakeable arc!)
        if self._mode == "SEARCH_REVERSE":
            # Resume forward APPROACH_GATE once front of target gate is genuinely drivable (with hysteresis to avoid chatter)
            if front_obs is not None:
                feas_sr = self._assess_forward_arc_feasibility(front_obs)
                drivable_angle = abs(math.degrees(front_obs.bearing_rad)) < 36.0
                cleared_margin = (front_obs.forward_m >= 0.27) or (
                    abs(front_obs.right_m) <= self.config.safe_gate_half_lat_m
                    and abs(math.degrees(front_obs.bearing_rad)) <= 22.0
                )
                if feas_sr != "unmakeable" and drivable_angle and (self._search_phase_timer_s >= 0.20 or cleared_margin):
                    self._mode = "APPROACH_GATE"
                    self._lost_timer_s = 0.0
                    # Fall through directly into APPROACH_GATE below!

            if self._mode == "SEARCH_REVERSE":
                self._search_phase_timer_s += dt
                # If the target gate front IS visible on camera (just at a steep angle), ALWAYS swing nose toward it!
                if front_obs is not None:
                    self._search_dir = 1 if front_obs.bearing_rad >= 0.0 else -1
                # Map-guided direction update ONLY if target gate is firmly anchored & we haven't already failed a blind map run
                elif mapped_target is not None:
                    using_map = True
                    px, py = self._mapped_gate_aim_world(mapped_target, self.config.pre_gate_standoff_m + 0.06)
                    aim_world = (px, py)
                    fwd_p, right_p = self._world_to_car_frame(px, py, snap)
                    bearing_p = math.atan2(right_p, fwd_p)
                    # Anti-vertigo guard: NEVER bounce endlessly from SEARCH_REVERSE into blind forward driving
                    # toward a stale/untrusted map point (causes 30s ping-pong driving out of the arena!).
                    can_try_blind_map = (
                        mapped_target.trusted_anchor_obs >= 3
                        and self._blind_map_attempts < 1
                        and self._search_cycle_count <= 2
                    )
                    if (
                        can_try_blind_map
                        and self._search_phase_timer_s >= 0.24
                        and fwd_p > 0.14
                        and abs(math.degrees(bearing_p)) < 50.0
                        and back_obs is None
                    ):
                        self._mode = "APPROACH_GATE"
                        self._lost_timer_s = 0.0
                        self._blind_map_elapsed_s = 0.0
                        adj_right, ovt = self._apply_rival_overtake_offset(fwd_p, right_p, rival, None)
                        wheel, speed = self._compute_forward_steering(fwd_p, adj_right)
                        self._last_wheel = wheel
                        self._last_speed = min(speed, self.config.align_speed_pct)
                        return GateControlDecision(
                            command=ControlCommand(wheel=wheel, speed=self._last_speed),
                            mode="APPROACH_GATE",
                            target_gate=self._target_gate,
                            gates_passed=self._gates_passed,
                            just_passed_gate=None,
                            last_split_time_s=self._split_times[-1] if self._split_times else None,
                            split_times=tuple(self._split_times),
                            aim_point_world=aim_world,
                            using_map_guidance=True,
                            rival_alert=ovt,
                        )
                    # Set initial sweep direction toward trusted mapped gate only on cycle 0 start
                    if self._search_cycle_count == 0 and self._search_phase_timer_s < 0.08 and mapped_target.trusted_anchor_obs >= 2:
                        self._search_dir = 1 if bearing_p >= 0.0 else -1

                # Execute balanced IN-PLACE 3-point pivot scan (~0 cm net drift, ~50 deg rotation per cycle)
                # Sweeps continuously for a full 360 deg (6 cycles) instead of rocking back-and-forth over 60 deg!
                if self._search_subphase == "reverse":
                    # In reverse, wheel=4 swings nose RIGHT (+1); wheel=96 swings nose LEFT (-1)
                    rev_wheel = 4.0 if self._search_dir >= 0 else 96.0
                    rev_dur = 0.56 if self._search_cycle_count == 0 else 0.54
                    if self._search_phase_timer_s >= rev_dur:
                        self._search_subphase = "forward_reposition"
                        self._search_phase_timer_s = 0.0
                    cmd = ControlCommand(wheel=rev_wheel, speed=-self.config.reverse_speed_pct)
                else:
                    # Balanced forward counter-turn completes the in-place pivot and keeps the car inside the arena!
                    fwd_wheel = 96.0 if self._search_dir >= 0 else 4.0
                    # Arena safety fence: if lost >= 4 cycles and drifted > 1.05 m from mapped-gates centroid,
                    # steer forward subphase back toward the arena center so we never exit the play area!
                    if self._search_cycle_count >= 4 and len(snap.gates) >= 2:
                        cx_arena = sum(g.x_m for g in snap.gates.values()) / float(len(snap.gates))
                        cy_arena = sum(g.y_m for g in snap.gates.values()) / float(len(snap.gates))
                        if math.hypot(snap.car_x - cx_arena, snap.car_y - cy_arena) > 1.05:
                            fwd_c, right_c = self._world_to_car_frame(cx_arena, cy_arena, snap)
                            if fwd_c > 0.10:
                                fwd_wheel = 96.0 if right_c >= 0.0 else 4.0
                    if self._search_phase_timer_s >= 0.48:
                        self._search_subphase = "reverse"
                        self._search_phase_timer_s = 0.0
                        self._search_cycle_count += 1
                        # Only flip rotation direction AFTER completing a full ~360 deg sweep (6 cycles)
                        if self._search_cycle_count % 6 == 0:
                            self._search_dir *= -1
                    cmd = ControlCommand(wheel=fwd_wheel, speed=self.config.align_speed_pct * 0.88)

                self._last_wheel = cmd.wheel
                self._last_speed = cmd.speed
                return GateControlDecision(
                    command=cmd,
                    mode="SEARCH_REVERSE",
                    target_gate=self._target_gate,
                    gates_passed=self._gates_passed,
                    just_passed_gate=None,
                    last_split_time_s=self._split_times[-1] if self._split_times else None,
                    split_times=tuple(self._split_times),
                    aim_point_world=aim_world,
                    using_map_guidance=using_map,
                )

        # 5. APPROACH_GATE state (Default Forward-Biased Continuous Visual Navigation)
        if front_obs is not None:
            self._lost_timer_s = 0.0
            self._blind_map_attempts = 0
            self._blind_map_elapsed_s = 0.0
            self._back_obs_streak = 0
            self._min_seen_dist_m = min(self._min_seen_dist_m, front_obs.distance_m)
            self._last_front_bearing_rad = front_obs.bearing_rad
            self._last_front_fwd_m = front_obs.forward_m
            self._last_front_right_m = front_obs.right_m

            # Forward Arc Feasibility check (Stage B: extreme geometric impossibility -> reverse BEFORE hitting pillar!)
            feas = self._assess_forward_arc_feasibility(front_obs)
            if feas == "unmakeable":
                self._enter_search_reverse(snap)
                rev_wheel = 4.0 if front_obs.right_m >= 0.0 else 96.0
                self._last_wheel = rev_wheel
                self._last_speed = -self.config.reverse_speed_pct
                return GateControlDecision(
                    command=ControlCommand(wheel=rev_wheel, speed=self._last_speed),
                    mode="SEARCH_REVERSE",
                    target_gate=self._target_gate,
                    gates_passed=self._gates_passed,
                    just_passed_gate=None,
                    last_split_time_s=self._split_times[-1] if self._split_times else None,
                    split_times=tuple(self._split_times),
                )

            # Close centered & straight entry into gate arch -> COMMIT_PASS (strict lat<=5.8cm & |bearing|<=16 deg!)
            if (
                front_obs.forward_m <= self.config.pass_trigger_fwd_m
                and abs(front_obs.right_m) <= self.config.pass_trigger_lat_m
                and abs(math.degrees(front_obs.bearing_rad)) <= self.config.pass_trigger_max_bearing_deg
            ):
                self._mode = "COMMIT_PASS"
                self._commit_timer_s = 0.0
                self._commit_clear_timer_s = 0.0
                commit_right = front_obs.right_m
                if self.config.race_mode and rival.detected and rival.distance_m < 0.34:
                    rival_rel_gate = rival.right_m - front_obs.right_m
                    if abs(rival_rel_gate) < 0.088:
                        pass_sign = -1.0 if rival_rel_gate >= 0.0 else 1.0
                        self._overtake_side = pass_sign
                        self._overtake_timer_s = max(self._overtake_timer_s, 0.45)
                        commit_right = max(
                            front_obs.right_m - 0.065,
                            min(front_obs.right_m + 0.065, front_obs.right_m + pass_sign * self.config.overtake_lateral_offset_m),
                        )
                trim = max(-24.0, min(24.0, commit_right * 260.0))
                self._commit_wheel = WHEEL_CENTER + trim
                cmd = ControlCommand(wheel=self._commit_wheel, speed=self.config.commit_speed_pct)
                self._last_wheel = cmd.wheel
                self._last_speed = cmd.speed
                return GateControlDecision(
                    command=cmd,
                    mode="COMMIT_PASS",
                    target_gate=self._target_gate,
                    gates_passed=self._gates_passed,
                    just_passed_gate=None,
                    last_split_time_s=self._split_times[-1] if self._split_times else None,
                    split_times=tuple(self._split_times),
                    rival_alert=rival_ahead,
                )

            # Normal continuous forward approach (with Stage A proactive slowdown + Gate k->k+1 exit shaping)
            next_hint = self._next_gate_lateral_hint(front_obs, perception, snap)
            aim_fwd, aim_right = self._compute_aim_in_car_frame(front_obs, next_gate_right_rel_m=next_hint)
            aim_right, overtaking = self._apply_rival_overtake_offset(aim_fwd, aim_right, rival, front_obs)

            wheel, speed = self._compute_forward_steering(
                aim_fwd,
                aim_right,
                slow_sharp=(feas == "slow_sharp"),
                overtaking=overtaking,
            )
            self._last_wheel = wheel
            self._last_speed = speed
            return GateControlDecision(
                command=ControlCommand(wheel=wheel, speed=speed),
                mode="APPROACH_GATE",
                target_gate=self._target_gate,
                gates_passed=self._gates_passed,
                just_passed_gate=None,
                last_split_time_s=self._split_times[-1] if self._split_times else None,
                split_times=tuple(self._split_times),
                rival_alert=overtaking or rival_ahead,
            )

        # Target gate front NOT visible in this frame!
        # Check (A): Did we just enter close to the gate and its pillars expanded out of FOV? -> COMMIT_PASS!
        if (
            self._min_seen_dist_m <= self.config.close_exit_dist_m
            and abs(self._last_front_right_m) <= self.config.pass_trigger_lat_m
            and back_obs is None
        ):
            self._mode = "COMMIT_PASS"
            self._commit_timer_s = 0.0
            self._commit_clear_timer_s = 0.0
            self._commit_wheel = WHEEL_CENTER + max(-8.0, min(8.0, self._last_front_right_m * 60.0))
            cmd = ControlCommand(wheel=self._commit_wheel, speed=self.config.commit_speed_pct)
            self._last_wheel = cmd.wheel
            self._last_speed = cmd.speed
            return GateControlDecision(
                command=cmd,
                mode="COMMIT_PASS",
                target_gate=self._target_gate,
                gates_passed=self._gates_passed,
                just_passed_gate=None,
                last_split_time_s=self._split_times[-1] if self._split_times else None,
                split_times=tuple(self._split_times),
            )

        # Check (B): Only back of target gate is visible for >=2 consecutive frames -> reverse/reposition!
        if back_obs is not None:
            self._back_obs_streak += 1
            if self._back_obs_streak >= 2:
                self._enter_search_reverse(snap, back_obs=back_obs)
                rev_wheel = 4.0 if self._search_dir >= 0 else 96.0
                self._last_wheel = rev_wheel
                self._last_speed = -self.config.reverse_speed_pct
                return GateControlDecision(
                    command=ControlCommand(wheel=rev_wheel, speed=self._last_speed),
                    mode="SEARCH_REVERSE",
                    target_gate=self._target_gate,
                    gates_passed=self._gates_passed,
                    just_passed_gate=None,
                    last_split_time_s=self._split_times[-1] if self._split_times else None,
                    split_times=tuple(self._split_times),
                    using_map_guidance=(mapped_target is not None),
                )
        else:
            self._back_obs_streak = 0

        # Check (C-pre): Brief live-bearing grace period BEFORE falling back to drifted SLAM map!
        # When we JUST saw the target gate directly on camera (< lost_grace_s ago, e.g. 1-frame motion-blur drop),
        # keep steering smoothly along the fresh live visual bearing instead of letting a drifted map hijack steering.
        if self._last_front_fwd_m < 3.0 and (self._lost_timer_s + dt) < self.config.lost_grace_s:
            self._lost_timer_s += dt
            est_fwd = max(0.25, self._last_front_fwd_m)
            est_right = est_fwd * math.tan(max(-0.55, min(0.55, self._last_front_bearing_rad)))
            wheel, speed = self._compute_forward_steering(est_fwd, est_right)
            self._last_wheel = wheel
            self._last_speed = min(speed, self.config.align_speed_pct)
            return GateControlDecision(
                command=ControlCommand(wheel=wheel, speed=self._last_speed),
                mode="APPROACH_GATE",
                target_gate=self._target_gate,
                gates_passed=self._gates_passed,
                just_passed_gate=None,
                last_split_time_s=self._split_times[-1] if self._split_times else None,
                split_times=tuple(self._split_times),
            )

        # Check (C): Target gate IS already in our 2D map! Keep driving continuously forward in a smooth arc,
        # bounded to at most 1 blind map-guided attempt (<= 1.8s) on well-observed gates so stale maps never cause vertigo!
        if mapped_target is not None and self._blind_map_attempts < 1 and (
            mapped_target.trusted_anchor_obs >= 2 or mapped_target.observations >= 6
        ):
            px, py = self._mapped_gate_aim_world(mapped_target, self.config.pre_gate_standoff_m)
            fwd_p, right_p = self._world_to_car_frame(px, py, snap)
            # If the mapped gate has ONLY untrusted single-marker observations and contradicts our recent
            # direct camera bearing, do not trust the map point — fall through to Check (D) bearing guidance!
            untrusted_contradiction = (
                mapped_target.trusted_anchor_obs == 0
                and self._last_front_fwd_m < 3.0
                and abs(self._last_front_bearing_rad) > math.radians(5.0)
                and (right_p * self._last_front_bearing_rad) < 0.0
            )
            dist_p = math.hypot(fwd_p, right_p)
            bearing_p = math.atan2(right_p, fwd_p)
            bearing_deg = abs(math.degrees(bearing_p))
            # If mapped gate is anywhere ahead or to the side (<=105 deg), curve forward toward it continuously!
            if (not untrusted_contradiction) and (fwd_p > 0.08 or (dist_p > 0.18 and bearing_deg <= 105.0)):
                self._lost_timer_s += dt
                self._blind_map_elapsed_s += dt
                if self._blind_map_elapsed_s < 1.8:
                    adj_right, ovt = self._apply_rival_overtake_offset(max(0.10, fwd_p), right_p, rival, None)
                    if bearing_deg > 52.0:
                        # Smooth tight forward arc to swing the mapped gate into camera FOV without reversing
                        wheel = 98.0 if adj_right >= 0.0 else 2.0
                        speed = self.config.align_speed_pct * 0.92
                    else:
                        wheel, speed = self._compute_forward_steering(max(0.12, fwd_p), adj_right)
                        speed = min(speed, self.config.align_speed_pct * 1.05)
                    self._last_wheel = wheel
                    self._last_speed = speed
                    return GateControlDecision(
                        command=ControlCommand(wheel=wheel, speed=speed),
                        mode="APPROACH_GATE",
                        target_gate=self._target_gate,
                        gates_passed=self._gates_passed,
                        just_passed_gate=None,
                        last_split_time_s=self._split_times[-1] if self._split_times else None,
                        split_times=tuple(self._split_times),
                        aim_point_world=(px, py),
                        using_map_guidance=True,
                        rival_alert=ovt,
                    )
                # Exhausted blind map attempt without seeing target visually -> mark attempt spent and pivot-scan!
                self._blind_map_attempts += 1

        # Check (D): Brief grace period driving forward before resorting to reverse search (unmapped gate)
        self._lost_timer_s += dt
        if self._lost_timer_s < self.config.lost_grace_s:
            est_fwd = max(0.25, self._last_front_fwd_m if self._last_front_fwd_m < 5.0 else 0.45)
            est_right = est_fwd * math.tan(max(-0.55, min(0.55, self._last_front_bearing_rad)))
            wheel, speed = self._compute_forward_steering(est_fwd, est_right)
            self._last_wheel = wheel
            self._last_speed = min(speed, self.config.align_speed_pct)
            return GateControlDecision(
                command=ControlCommand(wheel=wheel, speed=self._last_speed),
                mode="APPROACH_GATE",
                target_gate=self._target_gate,
                gates_passed=self._gates_passed,
                just_passed_gate=None,
                last_split_time_s=self._split_times[-1] if self._split_times else None,
                split_times=tuple(self._split_times),
            )

        # Exceptional case: genuinely no line-of-sight -> enter SEARCH_REVERSE!
        self._enter_search_reverse(snap)
        rev_wheel = 4.0 if self._search_dir >= 0 else 96.0
        self._last_wheel = rev_wheel
        self._last_speed = -self.config.reverse_speed_pct
        return GateControlDecision(
            command=ControlCommand(wheel=rev_wheel, speed=self._last_speed),
            mode="SEARCH_REVERSE",
            target_gate=self._target_gate,
            gates_passed=self._gates_passed,
            just_passed_gate=None,
            last_split_time_s=self._split_times[-1] if self._split_times else None,
            split_times=tuple(self._split_times),
            using_map_guidance=(mapped_target is not None),
        )
