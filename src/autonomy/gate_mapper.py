"""Live 2D ArUco Landmark SLAM & discovered-gate map builder + CSV exporter (M9.2).

Coordinate convention:
    - Ego-start world frame: car starts at (x=0.0, y=0.0, heading=0.0 rad) facing +X.
    - Right-hand turn increases heading (matching CarPhysics & GateArenaSimulator).
    - Every detected gate (target OR distant background gate, front OR back face) is mapped
      into this 2D frame with its discovery timestamp (`first_seen_time`), refined over multiple
      observations via confidence-weighted fusion, and used to gently correct odometry drift
      when revisiting already-anchored gates.
"""

from __future__ import annotations

import csv
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from src.autonomy.gate_perception import GateObservation, GatePerceptionState
from src.core.models import WHEEL_CENTER, ControlCommand
from src.simulator.physics import CarPhysicsConfig
from src.simulator.track import wrap_angle

GATES_MAP_CSV_HEADER = (
    "gate_id",
    "first_seen_time",
    "last_updated_time",
    "x_m",
    "y_m",
    "yaw_deg",
    "observations",
    "passed_time",
)


@dataclass
class MappedGate:
    """Live 2D pose estimate and discovery metadata of a mapped racing gate."""

    gate_id: int
    first_seen_time: float
    last_updated_time: float
    x_m: float
    y_m: float
    yaw_rad: float
    observations: int = 1
    weight_sum: float = 1.0
    passed_time: float | None = None
    trusted_anchor_obs: int = 0
    min_obs_dist_m: float = 99.0

    @property
    def yaw_deg(self) -> float:
        return math.degrees(wrap_angle(self.yaw_rad))

    def front_approach_point(self, standoff_m: float = 0.22) -> tuple[float, float]:
        """Return a 2D alignment point `standoff_m` meters in front (-gy) of this gate's opening."""
        return (
            self.x_m - standoff_m * math.cos(self.yaw_rad),
            self.y_m - standoff_m * math.sin(self.yaw_rad),
        )


@dataclass
class _PendingGateCandidate:
    """Unconfirmed single-marker gate buffer requiring consistent multi-frame sightings before mapping."""

    gate_id: int
    first_seen_time: float
    last_seen_time: float
    x_sum: float
    y_sum: float
    sin_yaw_sum: float
    cos_yaw_sum: float
    w_sum: float
    min_dist_m: float
    timestamps: list[float]


@dataclass(frozen=True)
class MappedRival:
    """Estimated 2D position of a detected rival car in the ego-start map frame."""

    x_m: float
    y_m: float
    last_seen_time: float
    age_s: float
    live: bool
    source: str = "visual"
    marker_id: int | None = None
    confidence: float = 0.0


@dataclass(frozen=True)
class MapSnapshot:
    """Immutable snapshot of current car localization, trajectory, discovered gates, and rival estimate."""

    car_x: float
    car_y: float
    car_heading: float
    gates: dict[int, MappedGate]
    trail_xy: tuple[tuple[float, float], ...]
    rival: MappedRival | None = None


class GateArenaMapper:
    """Lightweight ArUco Landmark SLAM fusing kinematic odometry with multi-marker solvePnP updates."""

    def __init__(
        self,
        *,
        physics_config: CarPhysicsConfig | None = None,
        delay_steps: int = 6,
        max_trail_points: int = 300,
        single_marker_confirm_obs: int = 4,
        single_marker_confirm_window_s: float = 1.5,
        odom_steer_deadband: float = 0.0,
        odom_steer_expo: float = 1.0,
        odom_yaw_scale: float = 1.0,
    ) -> None:
        self.physics_config = physics_config or CarPhysicsConfig()
        self.delay_steps = max(0, int(delay_steps))
        self.max_trail_points = max(20, int(max_trail_points))
        self.single_marker_confirm_obs = max(1, int(single_marker_confirm_obs))
        self.single_marker_confirm_window_s = max(0.2, float(single_marker_confirm_window_s))
        self.odom_steer_deadband = max(0.0, min(0.35, float(odom_steer_deadband)))
        self.odom_steer_expo = max(0.5, min(3.0, float(odom_steer_expo)))
        self.odom_yaw_scale = max(0.1, min(2.0, float(odom_yaw_scale)))

        self.car_x: float = 0.0
        self.car_y: float = 0.0
        self.car_heading: float = 0.0
        self._speed_mps: float = 0.0
        self._steer_rad: float = 0.0
        self._odom_motion_scale: float = 1.0
        self._last_target_gate_id: int | None = None
        self._last_target_dist_m: float | None = None
        self._pnp_stall_frames: int = 0
        self._cmd_queue: deque[ControlCommand] = deque()
        self._gates: dict[int, MappedGate] = {}
        self._pending_gates: dict[int, _PendingGateCandidate] = {}
        self._trail: deque[tuple[float, float]] = deque(maxlen=self.max_trail_points)
        self._start_timestamp: float | None = None
        self._last_rel_time: float = 0.0
        self._rival_x: float | None = None
        self._rival_y: float | None = None
        self._rival_last_seen_t: float | None = None
        self._rival_live: bool = False
        self._rival_source: str = "none"
        self._rival_marker_id: int | None = None
        self._rival_conf: float = 0.0
        self.reset()

    def reset(self) -> None:
        self.car_x = 0.0
        self.car_y = 0.0
        self.car_heading = 0.0
        self._speed_mps = 0.0
        self._steer_rad = 0.0
        self._odom_motion_scale = 1.0
        self._last_target_gate_id = None
        self._last_target_dist_m = None
        self._pnp_stall_frames = 0
        self._cmd_queue.clear()
        for _ in range(self.delay_steps):
            self._cmd_queue.append(ControlCommand.stop())
        self._gates.clear()
        self._pending_gates.clear()
        self._trail.clear()
        self._trail.append((0.0, 0.0))
        self._start_timestamp = None
        self._last_rel_time = 0.0
        self._rival_x = None
        self._rival_y = None
        self._rival_last_seen_t = None
        self._rival_live = False
        self._rival_source = "none"
        self._rival_marker_id = None
        self._rival_conf = 0.0

    def set_delay_steps(self, steps: int) -> None:
        target = max(0, int(steps))
        self.delay_steps = target
        while len(self._cmd_queue) > target:
            self._cmd_queue.popleft()
        pad = self._cmd_queue[0] if self._cmd_queue else ControlCommand.stop()
        while len(self._cmd_queue) < target:
            self._cmd_queue.appendleft(pad)

    def predict_odometry(self, executed_cmd: ControlCommand, dt: float) -> None:
        """Advance car dead-reckoning pose using delay-aware, deadband-calibrated, stall-guarded bicycle odometry."""
        if dt <= 0.0:
            return
        self._cmd_queue.append(executed_cmd)
        delayed = self._cmd_queue.popleft() if self.delay_steps > 0 else executed_cmd

        cfg = self.physics_config
        if delayed.speed >= 0.0:
            target_v = (delayed.speed / 100.0) * cfg.max_speed_mps
        else:
            target_v = (delayed.speed / 100.0) * cfg.max_reverse_speed_mps

        raw_sn = (delayed.wheel - WHEEL_CENTER) / 50.0
        abs_sn = abs(raw_sn)
        if abs_sn <= self.odom_steer_deadband:
            eff_sn = 0.0
        else:
            norm_after_db = (abs_sn - self.odom_steer_deadband) / max(1e-4, 1.0 - self.odom_steer_deadband)
            eff_sn = math.copysign(norm_after_db ** self.odom_steer_expo, raw_sn)
        target_steer = eff_sn * math.radians(cfg.max_steer_deg)

        alpha_v = 1.0 - math.exp(-dt / max(cfg.throttle_tau_s, 1e-4))
        alpha_s = 1.0 - math.exp(-dt / max(cfg.steer_tau_s, 1e-4))
        self._speed_mps += alpha_v * (target_v - self._speed_mps)
        self._steer_rad += alpha_s * (target_steer - self._steer_rad)

        # Pause/attenuate integration when camera detects a physical stall (e.g. scraping against a cup)
        v_eff = self._speed_mps * self._odom_motion_scale
        yaw_rate = (v_eff / cfg.wheelbase_m) * math.tan(self._steer_rad) * self.odom_yaw_scale
        mid_h = self.car_heading + 0.5 * yaw_rate * dt
        self.car_x += v_eff * math.cos(mid_h) * dt
        self.car_y += v_eff * math.sin(mid_h) * dt
        self.car_heading = wrap_angle(self.car_heading + yaw_rate * dt)

        if not self._trail or math.hypot(self.car_x - self._trail[-1][0], self.car_y - self._trail[-1][1]) >= 0.025:
            self._trail.append((self.car_x, self.car_y))

    @staticmethod
    def _obs_to_world_from_pose(
        obs: GateObservation,
        car_x: float,
        car_y: float,
        car_heading: float,
    ) -> tuple[float, float, float]:
        c, s = math.cos(car_heading), math.sin(car_heading)
        gx = car_x + obs.forward_m * c - obs.right_m * s
        gy = car_y + obs.forward_m * s + obs.right_m * c
        gyaw = wrap_angle(car_heading + obs.rel_gate_yaw_rad)
        return gx, gy, gyaw

    def _obs_to_world_gate_pose(self, obs: GateObservation) -> tuple[float, float, float]:
        return self._obs_to_world_from_pose(obs, self.car_x, self.car_y, self.car_heading)

    @staticmethod
    def _obs_quality_weight(obs: GateObservation) -> float:
        """Strongly favor close (0.22-0.55m), centered, straight-on multi-marker views over far or oblique glimpses."""
        n_m = len(obs.marker_ids)
        base = 4.0 if n_m >= 3 else 2.2 if n_m == 2 else 0.45
        d = max(0.22, obs.distance_m)
        inv_dist3 = 1.0 / (d * d * d)
        far_penalty = 0.25 if obs.distance_m > 0.60 else 1.0
        cos_view = max(0.15, math.cos(min(math.pi * 0.49, abs(obs.rel_gate_yaw_rad))))
        cos_bear = max(0.20, math.cos(min(math.pi * 0.49, abs(obs.bearing_rad))))
        return max(0.02, min(40.0, base * inv_dist3 * far_penalty * (cos_view * cos_view) * (cos_bear * cos_bear)))

    def _update_stall_motion_scale(self, perception: GatePerceptionState) -> None:
        """Attenuate odometry integration when optical motion and PnP depth show the car is physically stalled."""
        m_score = float(perception.motion_score)
        if m_score < 0.55:
            scale = 0.0
        elif m_score < 1.35:
            scale = (m_score - 0.55) / 0.80
        else:
            scale = 1.0

        t_obs = perception.target_observation
        if (
            self._speed_mps > 0.06
            and t_obs is not None
            and t_obs.side == "front"
        ):
            if (
                self._last_target_gate_id == t_obs.gate_number
                and self._last_target_dist_m is not None
                and (self._last_target_dist_m - t_obs.distance_m) < 0.0025
            ):
                self._pnp_stall_frames += 1
            else:
                self._pnp_stall_frames = 0
            self._last_target_gate_id = t_obs.gate_number
            self._last_target_dist_m = t_obs.distance_m
            if self._pnp_stall_frames >= 4 and m_score < 2.2:
                scale = min(scale, 0.15)
        else:
            self._pnp_stall_frames = 0
            if t_obs is not None and t_obs.side == "front":
                self._last_target_gate_id = t_obs.gate_number
                self._last_target_dist_m = t_obs.distance_m
            else:
                self._last_target_gate_id = None
                self._last_target_dist_m = None

        self._odom_motion_scale = max(0.0, min(1.0, scale))

    def update(self, perception: GatePerceptionState) -> MapSnapshot:
        """Fuse all detected gates in `perception`: localize car against anchored gates, then add/refine gates."""
        if not perception.is_valid:
            return self.snapshot()

        if self._start_timestamp is None:
            self._start_timestamp = perception.timestamp
        rel_time = max(0.0, perception.timestamp - self._start_timestamp)
        self._last_rel_time = rel_time

        self._update_stall_motion_scale(perception)

        # Phase 1: Gently correct car pose drift using mature, close-anchored multi-marker gates.
        # Guardrail: NEVER let a freshly-spotted oblique gate fight active odometry turns (real paper/cardboard gates
        # have +/-20-35 deg oblique solvePnP yaw bias that previously erased ~20 deg of turn per gate!).
        corr_w_sum = 0.0
        corr_dx = 0.0
        corr_dy = 0.0
        corr_dh_sin = 0.0
        corr_dh_cos = 0.0
        anchor_x_sum = 0.0
        anchor_y_sum = 0.0
        anchor_h_sin = 0.0
        anchor_h_cos = 0.0
        anchor_ids_used: set[int] = set()

        for obs in perception.observations:
            existing = self._gates.get(obs.gate_number)
            if existing is None:
                continue
            # Require a settled close-anchored gate (or already-passed gate) before letting it anchor pose
            is_settled_anchor = (
                (existing.trusted_anchor_obs >= 3 and existing.min_obs_dist_m <= 0.45 and existing.weight_sum >= 8.0)
                or (existing.passed_time is not None and existing.trusted_anchor_obs >= 2)
            )
            if not is_settled_anchor:
                continue
            if (
                obs.distance_m > 0.72
                or len(obs.marker_ids) < 2
                or abs(obs.bearing_rad) > math.radians(28.0)
                or abs(obs.rel_gate_yaw_rad) > math.radians(36.0)
            ):
                continue
            # Compute implied car pose from anchored gate + current solvePnP observation
            implied_h = wrap_angle(existing.yaw_rad - obs.rel_gate_yaw_rad)
            ch, sh = math.cos(implied_h), math.sin(implied_h)
            implied_x = existing.x_m - (obs.forward_m * ch - obs.right_m * sh)
            implied_y = existing.y_m - (obs.forward_m * sh + obs.right_m * ch)

            # Reject wild single-frame PnP outlier jumps (> 30 cm or > 25 deg)
            pos_err = math.hypot(implied_x - self.car_x, implied_y - self.car_y)
            ang_err = abs(wrap_angle(implied_h - self.car_heading))
            if pos_err > 0.30 or ang_err > math.radians(25.0):
                continue

            w = self._obs_quality_weight(obs)
            corr_w_sum += w
            corr_dx += w * (implied_x - self.car_x)
            corr_dy += w * (implied_y - self.car_y)
            dh = wrap_angle(implied_h - self.car_heading)
            corr_dh_sin += w * math.sin(dh)
            corr_dh_cos += w * math.cos(dh)
            anchor_x_sum += w * implied_x
            anchor_y_sum += w * implied_y
            anchor_h_sin += w * math.sin(implied_h)
            anchor_h_cos += w * math.cos(implied_h)
            anchor_ids_used.add(obs.gate_number)

        co_vis_pose: tuple[float, float, float] | None = None
        if corr_w_sum > 0.0:
            # Instantaneous car pose implied by co-visible settled anchor(s)
            co_vis_pose = (
                anchor_x_sum / corr_w_sum,
                anchor_y_sum / corr_w_sum,
                math.atan2(anchor_h_sin, anchor_h_cos),
            )
            # Gentle bounded complementary position correction
            gain_pos = min(0.32, 0.16 + 0.012 * corr_w_sum)
            step_dx = gain_pos * (corr_dx / corr_w_sum)
            step_dy = gain_pos * (corr_dy / corr_w_sum)
            step_d = math.hypot(step_dx, step_dy)
            if step_d > 0.06:
                s_cap = 0.06 / step_d
                step_dx *= s_cap
                step_dy *= s_cap
            self.car_x += step_dx
            self.car_y += step_dy

            # Heading correction guardrail: on real curved cardboard gates, oblique PnP yaw under-rotates by
            # ~7-15 deg per gate while turning. Only apply PnP heading correction on true loop closures (passed
            # gates) OR when driving nearly straight (|steer| <= 5 deg), so real turns are NEVER erased!
            has_passed_anchor = any(
                (self._gates[gid].passed_time is not None) for gid in anchor_ids_used if gid in self._gates
            )
            driving_straight = abs(self._steer_rad) <= math.radians(5.0)
            if has_passed_anchor or driving_straight:
                gain_ang = min(0.18, 0.07 + 0.008 * corr_w_sum)
                avg_dh = math.atan2(corr_dh_sin, corr_dh_cos)
                step_dh = max(-math.radians(3.0), min(math.radians(3.0), gain_ang * avg_dh))
                self.car_heading = wrap_angle(self.car_heading + step_dh)
        elif abs(self._steer_rad) <= math.radians(5.0):
            # Gentle bearing-only heading anchor only when driving nearly straight toward an already-settled gate
            b_w_sum = 0.0
            b_dh_sin = 0.0
            b_dh_cos = 0.0
            for obs in perception.observations:
                existing = self._gates.get(obs.gate_number)
                if existing is None or obs.distance_m > 1.10:
                    continue
                if not (
                    (existing.trusted_anchor_obs >= 6 and existing.min_obs_dist_m <= 0.45)
                    or (existing.passed_time is not None and existing.min_obs_dist_m <= 0.45)
                ):
                    continue
                dx_g = existing.x_m - self.car_x
                dy_g = existing.y_m - self.car_y
                if math.hypot(dx_g, dy_g) < 0.22:
                    continue
                world_angle = math.atan2(dy_g, dx_g)
                implied_h = wrap_angle(world_angle - obs.bearing_rad)
                dh = wrap_angle(implied_h - self.car_heading)
                if abs(dh) > math.radians(24.0):
                    continue
                bw = 1.0 / max(0.25, obs.distance_m)
                b_w_sum += bw
                b_dh_sin += bw * math.sin(dh)
                b_dh_cos += bw * math.cos(dh)
            if b_w_sum > 0.0:
                avg_bdh = math.atan2(b_dh_sin, b_dh_cos)
                step_bdh = max(-math.radians(2.0), min(math.radians(2.0), 0.14 * avg_bdh))
                self.car_heading = wrap_angle(self.car_heading + step_bdh)

        # Phase 2: Add newly discovered gates (with multi-frame candidate confirmation for single-marker sightings)
        # and refine existing gates (using direct co-visibility G_a -> G_b when an anchored gate is visible!)
        for obs in perception.observations:
            if obs.distance_m > 2.6:
                continue

            co_visible_anchored = (co_vis_pose is not None) and (obs.gate_number not in anchor_ids_used)
            if co_visible_anchored and co_vis_pose is not None:
                gx, gy, gyaw = self._obs_to_world_from_pose(obs, co_vis_pose[0], co_vis_pose[1], co_vis_pose[2])
            else:
                gx, gy, gyaw = self._obs_to_world_gate_pose(obs)

            w = self._obs_quality_weight(obs) * (1.35 if co_visible_anchored else 1.0)
            # Only trust multi-marker yaw when close AND reasonably centered (oblique >28 deg views bias solvePnP yaw!)
            max_trust_dist = 0.65 if co_visible_anchored else 0.55
            is_trusted = (
                len(obs.marker_ids) >= 2
                and obs.distance_m <= max_trust_dist
                and abs(obs.bearing_rad) <= math.radians(28.0)
                and abs(obs.rel_gate_yaw_rad) <= math.radians(36.0)
            )
            existing = self._gates.get(obs.gate_number)

            if existing is None:
                # Multi-marker detections promote immediately; single-marker detections must pass
                # multi-frame candidate confirmation (>=4 consistent sightings within 1.5s) to block hallucinations!
                if len(obs.marker_ids) >= 2 or self.single_marker_confirm_obs <= 1:
                    pend = self._pending_gates.pop(obs.gate_number, None)
                    first_t = pend.first_seen_time if (pend is not None and (rel_time - pend.last_seen_time) <= self.single_marker_confirm_window_s) else round(rel_time, 3)
                    self._gates[obs.gate_number] = MappedGate(
                        gate_id=obs.gate_number,
                        first_seen_time=first_t,
                        last_updated_time=round(rel_time, 3),
                        x_m=gx,
                        y_m=gy,
                        yaw_rad=gyaw,
                        observations=1,
                        weight_sum=w if is_trusted else min(w, 0.5),
                        trusted_anchor_obs=1 if is_trusted else 0,
                        min_obs_dist_m=obs.distance_m,
                    )
                else:
                    pend = self._pending_gates.get(obs.gate_number)
                    if pend is not None:
                        # Prune timestamps outside the sliding confirmation window
                        fresh_ts = [t for t in pend.timestamps if (rel_time - t) <= self.single_marker_confirm_window_s]
                        cand_x = pend.x_sum / max(pend.w_sum, 1e-6)
                        cand_y = pend.y_sum / max(pend.w_sum, 1e-6)
                        if (not fresh_ts) or math.hypot(gx - cand_x, gy - cand_y) > 0.45:
                            pend = None
                        else:
                            pend.timestamps = fresh_ts
                    if pend is None:
                        self._pending_gates[obs.gate_number] = _PendingGateCandidate(
                            gate_id=obs.gate_number,
                            first_seen_time=round(rel_time, 3),
                            last_seen_time=round(rel_time, 3),
                            x_sum=gx * w,
                            y_sum=gy * w,
                            sin_yaw_sum=math.sin(gyaw) * w,
                            cos_yaw_sum=math.cos(gyaw) * w,
                            w_sum=w,
                            min_dist_m=obs.distance_m,
                            timestamps=[rel_time],
                        )
                    else:
                        pend.last_seen_time = round(rel_time, 3)
                        pend.x_sum += gx * w
                        pend.y_sum += gy * w
                        pend.sin_yaw_sum += math.sin(gyaw) * w
                        pend.cos_yaw_sum += math.cos(gyaw) * w
                        pend.w_sum += w
                        pend.min_dist_m = min(pend.min_dist_m, obs.distance_m)
                        pend.timestamps.append(rel_time)
                        if len(pend.timestamps) >= self.single_marker_confirm_obs:
                            self._pending_gates.pop(obs.gate_number, None)
                            self._gates[obs.gate_number] = MappedGate(
                                gate_id=obs.gate_number,
                                first_seen_time=pend.first_seen_time,
                                last_updated_time=round(rel_time, 3),
                                x_m=pend.x_sum / max(pend.w_sum, 1e-6),
                                y_m=pend.y_sum / max(pend.w_sum, 1e-6),
                                yaw_rad=math.atan2(pend.sin_yaw_sum, pend.cos_yaw_sum),
                                observations=len(pend.timestamps),
                                weight_sum=min(pend.w_sum, 0.8),
                                trusted_anchor_obs=0,
                                min_obs_dist_m=pend.min_dist_m,
                            )
            else:
                jump = math.hypot(gx - existing.x_m, gy - existing.y_m)
                # Lock already-passed (or closely-observed) gates against late drifted loop-closure teleportation!
                # Example: revisiting Gate 1 after a full 360-deg loop must NEVER drag Gate 1 across the map!
                if existing.passed_time is not None and (jump > 0.30 or obs.distance_m > existing.min_obs_dist_m + 0.25):
                    existing.observations += 1
                    existing.last_updated_time = round(rel_time, 3)
                    continue
                if existing.observations >= 10 and existing.min_obs_dist_m <= 0.35 and jump > 0.40 and obs.distance_m > 0.45:
                    existing.observations += 1
                    existing.last_updated_time = round(rel_time, 3)
                    continue
                # Never let single-marker IPPE planar mirror flips corrupt a gate that already has multi-marker views
                if existing.trusted_anchor_obs > 0 and len(obs.marker_ids) < 2:
                    existing.observations += 1
                    existing.last_updated_time = round(rel_time, 3)
                    continue
                if existing.trusted_anchor_obs == 0 and is_trusted:
                    # First close/co-visible multi-marker observation cleanly replaces prior far/single-marker guesses
                    existing.x_m = gx
                    existing.y_m = gy
                    existing.yaw_rad = gyaw
                    existing.weight_sum = w
                    existing.observations += 1
                    existing.trusted_anchor_obs = 1
                    existing.min_obs_dist_m = min(existing.min_obs_dist_m, obs.distance_m)
                    existing.last_updated_time = round(rel_time, 3)
                    continue
                # Reject obvious far single-marker outliers once a gate has strong close observations
                if existing.weight_sum > 12.0 and jump > 0.30 and len(obs.marker_ids) < 2:
                    continue
                if existing.trusted_anchor_obs == 0 and not is_trusted:
                    # Cap accumulated weight of far/single-marker sightings so a close multi-marker view dominates
                    new_w_sum = min(1.5, existing.weight_sum + min(w, 0.25))
                    alpha = min(1.0, w / max(new_w_sum, 1e-6))
                elif (
                    obs.gate_number in anchor_ids_used
                    and len(anchor_ids_used) == 1
                    and existing.min_obs_dist_m <= 0.65
                ):
                    # Do not drag a sole close-anchored gate with un-corrected odometry drift
                    new_w_sum = min(150.0, existing.weight_sum + 0.1 * w)
                    alpha = min(0.05, (0.1 * w) / max(new_w_sum, 1e-6))
                else:
                    new_w_sum = min(150.0, existing.weight_sum + w)
                    alpha = min(1.0, w / max(new_w_sum, 1e-6))
                existing.x_m = (1.0 - alpha) * existing.x_m + alpha * gx
                existing.y_m = (1.0 - alpha) * existing.y_m + alpha * gy
                dyaw = wrap_angle(gyaw - existing.yaw_rad)
                existing.yaw_rad = wrap_angle(existing.yaw_rad + alpha * dyaw)
                existing.weight_sum = new_w_sum
                existing.observations += 1
                existing.min_obs_dist_m = min(existing.min_obs_dist_m, obs.distance_m)
                if is_trusted:
                    existing.trusted_anchor_obs += 1
                existing.last_updated_time = round(rel_time, 3)

        # Phase 3: Project visually detected rival car into the ego-start 2D map frame
        rival = perception.rival
        if rival.detected and 0.04 < rival.distance_m < 2.2:
            fwd_r = rival.distance_m * math.cos(rival.bearing_rad)
            right_r = rival.right_m
            c_h, s_h = math.cos(self.car_heading), math.sin(self.car_heading)
            rx_w = self.car_x + fwd_r * c_h - right_r * s_h
            ry_w = self.car_y + fwd_r * s_h + right_r * c_h

            if (
                self._rival_x is not None
                and self._rival_y is not None
                and self._rival_last_seen_t is not None
                and (rel_time - self._rival_last_seen_t) < 0.50
                and math.hypot(rx_w - self._rival_x, ry_w - self._rival_y) < 0.45
            ):
                # Mild smoothing keeps the live rival marker steady without lagging behind fast passes
                alpha_r = 0.65
                self._rival_x = (1.0 - alpha_r) * self._rival_x + alpha_r * rx_w
                self._rival_y = (1.0 - alpha_r) * self._rival_y + alpha_r * ry_w
            else:
                self._rival_x = rx_w
                self._rival_y = ry_w
            self._rival_last_seen_t = rel_time
            self._rival_live = True
            self._rival_source = rival.source
            self._rival_marker_id = rival.marker_id
            self._rival_conf = rival.confidence
        else:
            self._rival_live = False

        return self.snapshot()

    def mark_gate_passed(self, gate_id: int, timestamp: float) -> None:
        if self._start_timestamp is None:
            self._start_timestamp = timestamp
        rel_time = round(max(0.0, timestamp - self._start_timestamp), 3)
        g = self._gates.get(gate_id)
        if g is not None and g.passed_time is None:
            g.passed_time = rel_time

    def get_gate(self, gate_id: int) -> MappedGate | None:
        return self._gates.get(gate_id)

    def mapped_gates_sorted(self) -> list[MappedGate]:
        return [self._gates[k] for k in sorted(self._gates)]

    def snapshot(self) -> MapSnapshot:
        gates_copy = {
            gid: MappedGate(
                gate_id=g.gate_id,
                first_seen_time=g.first_seen_time,
                last_updated_time=g.last_updated_time,
                x_m=g.x_m,
                y_m=g.y_m,
                yaw_rad=g.yaw_rad,
                observations=g.observations,
                weight_sum=g.weight_sum,
                passed_time=g.passed_time,
                trusted_anchor_obs=g.trusted_anchor_obs,
                min_obs_dist_m=g.min_obs_dist_m,
            )
            for gid, g in self._gates.items()
        }
        rival_snap: MappedRival | None = None
        if self._rival_x is not None and self._rival_y is not None and self._rival_last_seen_t is not None:
            age_s = max(0.0, self._last_rel_time - self._rival_last_seen_t)
            if age_s <= 1.2:
                rival_snap = MappedRival(
                    x_m=self._rival_x,
                    y_m=self._rival_y,
                    last_seen_time=round(self._rival_last_seen_t, 3),
                    age_s=round(age_s, 3),
                    live=self._rival_live,
                    source=self._rival_source,
                    marker_id=self._rival_marker_id,
                    confidence=self._rival_conf,
                )
        return MapSnapshot(
            car_x=self.car_x,
            car_y=self.car_y,
            car_heading=self.car_heading,
            gates=gates_copy,
            trail_xy=tuple(self._trail),
            rival=rival_snap,
        )

    def write_csv(self, path: str | Path) -> Path:
        """Write current discovered gate map to `gates_map.csv` (one refined row per discovered gate)."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(GATES_MAP_CSV_HEADER)
            for g in self.mapped_gates_sorted():
                writer.writerow(
                    [
                        g.gate_id,
                        f"{g.first_seen_time:.3f}",
                        f"{g.last_updated_time:.3f}",
                        f"{g.x_m:.4f}",
                        f"{g.y_m:.4f}",
                        f"{g.yaw_deg:.2f}",
                        g.observations,
                        "" if g.passed_time is None else f"{g.passed_time:.3f}",
                    ]
                )
        return out_path
