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

    @property
    def yaw_deg(self) -> float:
        return math.degrees(wrap_angle(self.yaw_rad))

    def front_approach_point(self, standoff_m: float = 0.22) -> tuple[float, float]:
        """Return a 2D alignment point `standoff_m` meters in front (-gy) of this gate's opening."""
        return (
            self.x_m - standoff_m * math.cos(self.yaw_rad),
            self.y_m - standoff_m * math.sin(self.yaw_rad),
        )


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
    ) -> None:
        self.physics_config = physics_config or CarPhysicsConfig()
        self.delay_steps = max(0, int(delay_steps))
        self.max_trail_points = max(20, int(max_trail_points))

        self.car_x: float = 0.0
        self.car_y: float = 0.0
        self.car_heading: float = 0.0
        self._speed_mps: float = 0.0
        self._steer_rad: float = 0.0
        self._cmd_queue: deque[ControlCommand] = deque()
        self._gates: dict[int, MappedGate] = {}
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
        self._cmd_queue.clear()
        for _ in range(self.delay_steps):
            self._cmd_queue.append(ControlCommand.stop())
        self._gates.clear()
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
        """Advance car dead-reckoning pose using delay-aware kinematic bicycle odometry."""
        if dt <= 0.0:
            return
        self._cmd_queue.append(executed_cmd)
        delayed = self._cmd_queue.popleft() if self.delay_steps > 0 else executed_cmd

        cfg = self.physics_config
        if delayed.speed >= 0.0:
            target_v = (delayed.speed / 100.0) * cfg.max_speed_mps
        else:
            target_v = (delayed.speed / 100.0) * cfg.max_reverse_speed_mps

        steer_norm = (delayed.wheel - WHEEL_CENTER) / 50.0
        target_steer = steer_norm * math.radians(cfg.max_steer_deg)

        alpha_v = 1.0 - math.exp(-dt / max(cfg.throttle_tau_s, 1e-4))
        alpha_s = 1.0 - math.exp(-dt / max(cfg.steer_tau_s, 1e-4))
        self._speed_mps += alpha_v * (target_v - self._speed_mps)
        self._steer_rad += alpha_s * (target_steer - self._steer_rad)

        yaw_rate = (self._speed_mps / cfg.wheelbase_m) * math.tan(self._steer_rad)
        mid_h = self.car_heading + 0.5 * yaw_rate * dt
        self.car_x += self._speed_mps * math.cos(mid_h) * dt
        self.car_y += self._speed_mps * math.sin(mid_h) * dt
        self.car_heading = wrap_angle(self.car_heading + yaw_rate * dt)

        if not self._trail or math.hypot(self.car_x - self._trail[-1][0], self.car_y - self._trail[-1][1]) >= 0.025:
            self._trail.append((self.car_x, self.car_y))

    def _obs_to_world_gate_pose(self, obs: GateObservation) -> tuple[float, float, float]:
        c, s = math.cos(self.car_heading), math.sin(self.car_heading)
        gx = self.car_x + obs.forward_m * c - obs.right_m * s
        gy = self.car_y + obs.forward_m * s + obs.right_m * c
        gyaw = wrap_angle(self.car_heading + obs.rel_gate_yaw_rad)
        return gx, gy, gyaw

    @staticmethod
    def _obs_quality_weight(obs: GateObservation) -> float:
        """Strongly favor close, straight-on multi-marker observations over far or oblique glimpses."""
        n_m = len(obs.marker_ids)
        base = 4.0 if n_m >= 3 else 2.2 if n_m == 2 else 0.5
        d = max(0.22, obs.distance_m)
        inv_dist3 = 1.0 / (d * d * d)
        cos_view = max(0.15, math.cos(min(math.pi * 0.49, abs(obs.rel_gate_yaw_rad))))
        return max(0.02, min(30.0, base * inv_dist3 * (cos_view * cos_view)))

    def update(self, perception: GatePerceptionState) -> MapSnapshot:
        """Fuse all detected gates in `perception`: localize car against anchored gates, then add/refine gates."""
        if not perception.is_valid:
            return self.snapshot()

        if self._start_timestamp is None:
            self._start_timestamp = perception.timestamp
        rel_time = max(0.0, perception.timestamp - self._start_timestamp)
        self._last_rel_time = rel_time

        # Phase 1: Correct car pose drift using well-established multi-marker anchored gates
        corr_w_sum = 0.0
        corr_dx = 0.0
        corr_dy = 0.0
        corr_dh_sin = 0.0
        corr_dh_cos = 0.0
        anchor_ids_used: set[int] = set()

        for obs in perception.observations:
            existing = self._gates.get(obs.gate_number)
            if existing is None or existing.trusted_anchor_obs < 2 or existing.weight_sum < 3.0:
                continue
            if obs.distance_m > 1.05 or len(obs.marker_ids) < 2 or abs(obs.rel_gate_yaw_rad) > math.radians(55.0):
                continue
            # Compute implied car pose from anchored gate + current solvePnP observation
            implied_h = wrap_angle(existing.yaw_rad - obs.rel_gate_yaw_rad)
            ch, sh = math.cos(implied_h), math.sin(implied_h)
            implied_x = existing.x_m - (obs.forward_m * ch - obs.right_m * sh)
            implied_y = existing.y_m - (obs.forward_m * sh + obs.right_m * ch)

            # Reject wild single-frame PnP outlier jumps (> 35 cm or > 35 deg)
            pos_err = math.hypot(implied_x - self.car_x, implied_y - self.car_y)
            ang_err = abs(wrap_angle(implied_h - self.car_heading))
            if pos_err > 0.35 or ang_err > math.radians(35.0):
                continue

            w = self._obs_quality_weight(obs) * 1.5
            corr_w_sum += w
            corr_dx += w * (implied_x - self.car_x)
            corr_dy += w * (implied_y - self.car_y)
            dh = wrap_angle(implied_h - self.car_heading)
            corr_dh_sin += w * math.sin(dh)
            corr_dh_cos += w * math.cos(dh)
            anchor_ids_used.add(obs.gate_number)

        if corr_w_sum > 0.0:
            # Crisp complementary correction locks car pose to anchored multi-marker gates
            gain_pos = min(0.75, 0.45 + 0.04 * corr_w_sum)
            gain_ang = min(0.70, 0.40 + 0.04 * corr_w_sum)
            self.car_x += gain_pos * (corr_dx / corr_w_sum)
            self.car_y += gain_pos * (corr_dy / corr_w_sum)
            avg_dh = math.atan2(corr_dh_sin, corr_dh_cos)
            self.car_heading = wrap_angle(self.car_heading + gain_ang * avg_dh)

        # Phase 2: Add newly discovered gates (including distant background gates!) and refine existing ones
        for obs in perception.observations:
            if obs.distance_m > 2.6:
                continue
            gx, gy, gyaw = self._obs_to_world_gate_pose(obs)
            w = self._obs_quality_weight(obs)
            is_trusted = (
                len(obs.marker_ids) >= 2
                and obs.distance_m <= 0.90
                and abs(obs.rel_gate_yaw_rad) <= math.radians(48.0)
            )
            existing = self._gates.get(obs.gate_number)

            if existing is None:
                self._gates[obs.gate_number] = MappedGate(
                    gate_id=obs.gate_number,
                    first_seen_time=round(rel_time, 3),
                    last_updated_time=round(rel_time, 3),
                    x_m=gx,
                    y_m=gy,
                    yaw_rad=gyaw,
                    observations=1,
                    weight_sum=w if is_trusted else min(w, 0.5),
                    trusted_anchor_obs=1 if is_trusted else 0,
                )
            else:
                # Never let single-marker IPPE planar mirror flips corrupt a gate that already has multi-marker views
                if existing.trusted_anchor_obs > 0 and len(obs.marker_ids) < 2:
                    existing.observations += 1
                    existing.last_updated_time = round(rel_time, 3)
                    continue
                if existing.trusted_anchor_obs == 0 and is_trusted:
                    # First multi-marker observation cleanly replaces prior far/single-marker guesses
                    existing.x_m = gx
                    existing.y_m = gy
                    existing.yaw_rad = gyaw
                    existing.weight_sum = w
                    existing.observations += 1
                    existing.trusted_anchor_obs = 1
                    existing.last_updated_time = round(rel_time, 3)
                    continue
                # Reject obvious far single-marker outliers once a gate has strong close observations
                jump = math.hypot(gx - existing.x_m, gy - existing.y_m)
                if existing.weight_sum > 12.0 and jump > 0.30 and len(obs.marker_ids) < 2:
                    continue
                if existing.trusted_anchor_obs == 0 and not is_trusted:
                    # Cap accumulated weight of far/single-marker sightings so a close multi-marker view dominates
                    new_w_sum = min(1.5, existing.weight_sum + min(w, 0.25))
                    alpha = min(1.0, w / max(new_w_sum, 1e-6))
                elif obs.gate_number in anchor_ids_used and len(anchor_ids_used) == 1:
                    # Do not drag a sole active anchor gate with un-corrected odometry drift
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
