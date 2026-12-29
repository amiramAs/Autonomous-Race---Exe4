"""Shared 2-car 2x2 m Gate-Arena physics & competition world (M10.1).

Manages 2 independent cars inside the same 4x4 m indoor room with:
  - Side-by-side starting grid (~40 cm ahead of Gate 1, +/-6 cm lateral offset).
  - Rigid 2D car-to-car collision physics (push-out + momentum stall on head-on/gate jams).
  - Ghost gate pillars (flagging hits without stopping) + rigid 4x4 m room walls & >2.5x2.5 m props.
  - Independent per-car FPV rendering (each car sees the rival modeled from real car photos).
  - Live scoreboard, winner detection, and race_summary.json export.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.core.models import ControlCommand
from src.gates.spec import DEFAULT_GATE_SPEC_PATH, GateArenaSpec, load_gate_spec
from src.simulator.gate_arena import (
    ArenaFloorTheme,
    GateArenaLayout,
    GateGroundTruth,
    GateLayoutDifficulty,
    RealismProfile,
    TrafficLightMode,
    TrafficLightSide,
    TrafficLightState,
    generate_gate_arena_layout,
)
from src.simulator.gate_env import GatePhysicsRealismConfig
from src.simulator.gate_renderer import GateArenaRenderer, GateRealismConfig, RivalCarVisual
from src.simulator.physics import CarPhysics, CarPhysicsConfig
from src.simulator.renderer import CameraConfig
from src.simulator.track import wrap_angle

CAR_COLORS_BGR: dict[int, tuple[int, int, int]] = {
    1: (45, 192, 242),  # Car 1: Yellow Porsche-style mini SUV (matches user's real car photos!)
    2: (52, 62, 228),   # Car 2: Racing crimson-red mini SUV
}
CAR_NAMES: dict[int, str] = {1: "Car 1 (Yellow)", 2: "Car 2 (Red)"}


@dataclass
class _CarSlot:
    car_id: int
    name: str
    color_bgr: tuple[int, int, int]
    marker_id: int
    physics: CarPhysics
    rng: np.random.Generator
    latest_cmd: ControlCommand
    prev_cmd: ControlCommand
    trim_wheel_offset: float = 0.0
    battery_scale: float = 1.0
    target_gate: int | None = 1
    gates_passed: int = 0
    just_passed_gate: int | None = None
    split_times: list[float] | None = None
    false_start: bool = False
    gate_collision: bool = False
    was_in_gate_collision: bool = False
    gate_collision_count: int = 0
    wall_collision: bool = False
    prop_collision: bool = False
    car_collision: bool = False
    car_collision_count: int = 0
    finish_time_s: float | None = None


class TwoCarArenaWorld:
    """Shared deterministic 2-car gate-racing world with rigid car-to-car collisions & scoreboard."""

    def __init__(
        self,
        spec: GateArenaSpec | None = None,
        *,
        fps: float = 25.0,
        seed: int = 42,
        difficulty: GateLayoutDifficulty = "standard",
        floor_theme: ArenaFloorTheme = "lab_tiles",
        realism_profile: RealismProfile = "realistic",
        traffic_light_mode: TrafficLightMode = "auto",
        traffic_light_side: TrafficLightSide = "right",
        show_rival_markers: bool = True,
        physics_config: CarPhysicsConfig | None = None,
        camera_config: CameraConfig | None = None,
    ) -> None:
        self.spec = spec or load_gate_spec(DEFAULT_GATE_SPEC_PATH)
        self.fps = float(fps)
        self.dt = 1.0 / self.fps
        self.seed = int(seed)
        self.difficulty: GateLayoutDifficulty = difficulty
        self.floor_theme: ArenaFloorTheme = floor_theme
        self.realism_profile: RealismProfile = realism_profile
        self.traffic_light_mode: TrafficLightMode = traffic_light_mode
        self.traffic_light_side: TrafficLightSide = traffic_light_side
        self.show_rival_markers = bool(show_rival_markers)

        self._base_phys_cfg = physics_config or CarPhysicsConfig()
        self._phys_realism = GatePhysicsRealismConfig.from_profile(realism_profile)
        self._opt_realism = GateRealismConfig.from_profile(realism_profile)

        # Separate renderers per car so camera jitter/noise streams stay cleanly independent
        self._renderers: dict[int, GateArenaRenderer] = {
            1: GateArenaRenderer(self.spec, camera=camera_config or CameraConfig(), realism=self._opt_realism, floor_theme=floor_theme, seed=self.seed + 11),
            2: GateArenaRenderer(self.spec, camera=camera_config or CameraConfig(), realism=self._opt_realism, floor_theme=floor_theme, seed=self.seed + 22),
        }

        self.layout: GateArenaLayout = generate_gate_arena_layout(
            self.spec,
            seed=self.seed,
            difficulty=self.difficulty,
            traffic_light_side=self.traffic_light_side,
            gate_tilt_std_deg=self._opt_realism.gate_tilt_deg,
        )

        self._cars: dict[int, _CarSlot] = {
            1: _CarSlot(
                car_id=1,
                name=CAR_NAMES[1],
                color_bgr=CAR_COLORS_BGR[1],
                marker_id=self.spec.aruco.rival_car_1_id,
                physics=CarPhysics(self._base_phys_cfg),
                rng=np.random.default_rng(self.seed + 101),
                latest_cmd=ControlCommand.stop(),
                prev_cmd=ControlCommand.stop(),
                split_times=[],
            ),
            2: _CarSlot(
                car_id=2,
                name=CAR_NAMES[2],
                color_bgr=CAR_COLORS_BGR[2],
                marker_id=self.spec.aruco.rival_car_2_id,
                physics=CarPhysics(self._base_phys_cfg),
                rng=np.random.default_rng(self.seed + 202),
                latest_cmd=ControlCommand.stop(),
                prev_cmd=ControlCommand.stop(),
                split_times=[],
            ),
        }

        self.frame_id: int = 0
        self.elapsed_time: float = 0.0
        self._auto_red_duration_s: float = 3.0
        self._auto_yellow_duration_s: float = 1.0
        self.winner_car_id: int | None = None
        self.total_car_collisions: int = 0
        self._was_cars_colliding: bool = False
        self.reset()

    @property
    def traffic_light_state(self) -> TrafficLightState:
        if self.traffic_light_mode != "auto":
            return self.traffic_light_mode  # type: ignore[return-value]
        if self.elapsed_time < self._auto_red_duration_s:
            return "red"
        if self.elapsed_time < (self._auto_red_duration_s + self._auto_yellow_duration_s):
            return "yellow"
        return "green"

    def set_floor_theme(self, theme: ArenaFloorTheme) -> None:
        self.floor_theme = theme
        for r in self._renderers.values():
            r.set_floor_theme(theme)

    def set_realism_profile(self, profile: RealismProfile) -> None:
        self.realism_profile = profile
        self._phys_realism = GatePhysicsRealismConfig.from_profile(profile)
        self._opt_realism = GateRealismConfig.from_profile(profile)
        for r in self._renderers.values():
            r.set_realism(self._opt_realism)
        self._sample_car_imperfections()

    def set_traffic_light_mode(self, mode: TrafficLightMode) -> None:
        self.traffic_light_mode = mode

    def regenerate_layout(
        self,
        *,
        seed: int | None = None,
        difficulty: GateLayoutDifficulty | None = None,
    ) -> None:
        if seed is not None:
            self.seed = int(seed)
        if difficulty is not None:
            self.difficulty = difficulty
        self.layout = generate_gate_arena_layout(
            self.spec,
            seed=self.seed,
            difficulty=self.difficulty,
            traffic_light_side=self.traffic_light_side,
            gate_tilt_std_deg=self._opt_realism.gate_tilt_deg,
        )
        self.reset()

    def _sample_car_imperfections(self) -> None:
        pr = self._phys_realism
        for cid, slot in self._cars.items():
            if pr.steering_trim_std_deg > 1e-4:
                trim_deg = float(slot.rng.uniform(-pr.steering_trim_std_deg, pr.steering_trim_std_deg))
                slot.trim_wheel_offset = (trim_deg / max(5.0, self._base_phys_cfg.max_steer_deg)) * 50.0
            else:
                slot.trim_wheel_offset = 0.0
            lo, hi = pr.battery_scale_range
            slot.battery_scale = float(slot.rng.uniform(lo, hi)) if hi > lo else float(lo)

    def reset(self) -> None:
        """Reset both cars to the side-by-side starting grid (~40 cm ahead of Gate 1, +/-6 cm)."""
        tl_rng = np.random.default_rng(self.seed + 997)
        self._auto_red_duration_s = float(tl_rng.uniform(2.0, 4.5))
        self.frame_id = 0
        self.elapsed_time = 0.0
        self.winner_car_id = None
        self.total_car_collisions = 0
        self._was_cars_colliding = False

        sx, sy, sh = self.layout.start_pose
        rx, ry = -math.sin(sh), math.cos(sh)
        lateral_grid = {1: -0.06, 2: +0.06}

        for cid, slot in self._cars.items():
            slot.rng = np.random.default_rng(self.seed + cid * 101)
            lat = lateral_grid[cid]
            slot.physics.reset(sx + lat * rx, sy + lat * ry, sh)
            slot.latest_cmd = ControlCommand.stop()
            slot.prev_cmd = ControlCommand.stop()
            slot.target_gate = 1
            slot.gates_passed = 0
            slot.just_passed_gate = None
            slot.split_times = []
            slot.false_start = False
            slot.gate_collision = False
            slot.was_in_gate_collision = False
            slot.gate_collision_count = 0
            slot.wall_collision = False
            slot.prop_collision = False
            slot.car_collision = False
            slot.car_collision_count = 0
            slot.finish_time_s = None

        self._sample_car_imperfections()

    def set_car_command(self, car_id: int, command: ControlCommand) -> None:
        if car_id not in self._cars:
            raise KeyError(f"Invalid car_id={car_id}; expected 1 or 2.")
        self._cars[car_id].latest_cmd = command

    def set_car_pose(self, car_id: int, x: float, y: float, heading: float) -> None:
        """Directly place a car at a specific pose (useful for collision/deadlock unit tests)."""
        self._cars[car_id].physics.reset(x, y, heading)

    def _apply_imperfections(self, slot: _CarSlot, cmd: ControlCommand) -> ControlCommand:
        pr = self._phys_realism
        eff = cmd
        if pr.delay_jitter_prob > 0.0 and float(slot.rng.random()) < pr.delay_jitter_prob:
            eff = slot.prev_cmd
        slot.prev_cmd = cmd

        wheel = eff.wheel + slot.trim_wheel_offset
        speed = eff.speed
        if abs(speed) > 0.5:
            steer_effort = min(1.0, abs(eff.wheel - 50.0) / 50.0)
            scrub = 1.0 - pr.turn_scrub_factor * (steer_effort ** 1.5)
            speed = speed * scrub * slot.battery_scale
        return ControlCommand(wheel=wheel, speed=speed)

    def _resolve_car_to_car_collision(self) -> bool:
        """Enforce rigid 2D car-to-car separation and momentum stall when both cars collide."""
        s1 = self._cars[1].physics.state
        s2 = self._cars[2].physics.state
        min_sep = 0.052  # ~5.2 cm center-to-center rigid collision diameter for 3.0 x 6.5 cm RC cars

        dx = s2.x - s1.x
        dy = s2.y - s1.y
        dist = math.hypot(dx, dy)
        if dist >= min_sep:
            self._cars[1].car_collision = False
            self._cars[2].car_collision = False
            self._was_cars_colliding = False
            return False

        nx, ny = (dx / dist, dy / dist) if dist > 1e-6 else (1.0, 0.0)
        overlap = min_sep - dist
        # Push both cars apart symmetrically
        s1.x -= 0.5 * overlap * nx
        s1.y -= 0.5 * overlap * ny
        s2.x += 0.5 * overlap * nx
        s2.y += 0.5 * overlap * ny

        # Damp forward velocity components pushing INTO each other (realistic physical stall / jam!)
        v1x, v1y = s1.speed_mps * math.cos(s1.heading), s1.speed_mps * math.sin(s1.heading)
        v2x, v2y = s2.speed_mps * math.cos(s2.heading), s2.speed_mps * math.sin(s2.heading)
        if (v1x * nx + v1y * ny) > 0.0:
            s1.speed_mps *= 0.12
        if (v2x * (-nx) + v2y * (-ny)) > 0.0:
            s2.speed_mps *= 0.12

        self._cars[1].car_collision = True
        self._cars[2].car_collision = True
        if not self._was_cars_colliding:
            self.total_car_collisions += 1
            self._cars[1].car_collision_count += 1
            self._cars[2].car_collision_count += 1
        self._was_cars_colliding = True
        return True

    def _resolve_wall_and_props(self, slot: _CarSlot) -> None:
        s = slot.physics.state
        car_rad = max(0.02, 0.5 * slot.physics.config.car_length_m * 0.72)
        wall_limit = self.layout.room_half_size_m - car_rad

        wall_hit = False
        if s.x > wall_limit:
            s.x = wall_limit
            wall_hit = True
        elif s.x < -wall_limit:
            s.x = -wall_limit
            wall_hit = True
        if s.y > wall_limit:
            s.y = wall_limit
            wall_hit = True
        elif s.y < -wall_limit:
            s.y = -wall_limit
            wall_hit = True
        if wall_hit:
            s.speed_mps *= 0.25

        prop_hit = False
        for prop in self.layout.props:
            dx, dy = s.x - prop.x, s.y - prop.y
            dist = math.hypot(dx, dy)
            min_d = prop.collision_radius_m + car_rad
            if dist < min_d:
                prop_hit = True
                nx, ny = (dx / dist, dy / dist) if dist > 1e-6 else (1.0, 0.0)
                s.x = prop.x + nx * min_d
                s.y = prop.y + ny * min_d
                v_into = (s.speed_mps * math.cos(s.heading)) * (-nx) + (s.speed_mps * math.sin(s.heading)) * (-ny)
                if v_into > 0.0:
                    s.speed_mps *= 0.15

        slot.wall_collision = wall_hit
        slot.prop_collision = prop_hit

    def _check_ghost_pillars_and_crossing(self, slot: _CarSlot, prev_x: float, prev_y: float) -> None:
        s = slot.physics.state
        g = self.spec.geometry
        hi_w = 0.5 * g.inner_width_m
        ho_w = 0.5 * g.outer_width_m
        car_r = 0.5 * slot.physics.config.car_width_m + 0.004
        pillar_depth = 0.5 * (g.foot_width_mm / 1000.0)

        hit = False
        for gate in self.layout.gates:
            lx, ly = gate.world_to_local_2d(s.x, s.y)
            if abs(ly) <= (pillar_depth + car_r) and (hi_w - car_r) <= abs(lx) <= (ho_w + car_r):
                hit = True
                break
        slot.gate_collision = hit
        if hit and not slot.was_in_gate_collision:
            slot.gate_collision_count += 1
        slot.was_in_gate_collision = hit

        # Forward-only sequential gate pass detection
        slot.just_passed_gate = None
        if slot.target_gate is None:
            return
        gate = self.layout.gate_by_number(slot.target_gate)
        lx0, ly0 = gate.world_to_local_2d(prev_x, prev_y)
        lx1, ly1 = gate.world_to_local_2d(s.x, s.y)
        if ly0 < 0.0 <= ly1:
            t = (-ly0) / max(1e-9, ly1 - ly0)
            lx_cross = lx0 + t * (lx1 - lx0)
            if abs(lx_cross) <= hi_w:
                passed = slot.target_gate
                if passed == self.spec.start_gate_number and self.traffic_light_state != "green":
                    slot.false_start = True
                slot.gates_passed += 1
                assert slot.split_times is not None
                slot.split_times.append(round(self.elapsed_time, 3))
                slot.just_passed_gate = passed
                if slot.gates_passed >= self.spec.gate_count:
                    slot.target_gate = None
                    slot.finish_time_s = round(self.elapsed_time, 3)
                    if self.winner_car_id is None:
                        self.winner_car_id = slot.car_id
                else:
                    slot.target_gate = passed + 1

    def step(self, dt: float | None = None) -> None:
        """Advance both cars by one physics tick, resolve car-to-car/wall/prop collisions, and update race state."""
        step_dt = self.dt if dt is None else float(dt)
        prev_poses = {cid: (slot.physics.state.x, slot.physics.state.y) for cid, slot in self._cars.items()}

        for slot in self._cars.values():
            eff_cmd = self._apply_imperfections(slot, slot.latest_cmd)
            slot.physics.step(eff_cmd, step_dt)

        self.elapsed_time += step_dt
        self.frame_id += 1

        self._resolve_car_to_car_collision()
        for cid, slot in self._cars.items():
            self._resolve_wall_and_props(slot)
            px, py = prev_poses[cid]
            self._check_ghost_pillars_and_crossing(slot, px, py)

    def render_car_fpv(self, car_id: int) -> np.ndarray:
        """Render the independent FPV camera image for Car `car_id`, including the rival car in 3D view."""
        ego = self._cars[car_id]
        rival_id = 2 if car_id == 1 else 1
        rival = self._cars[rival_id]
        rs = rival.physics.state
        rival_vis = RivalCarVisual(
            x=rs.x,
            y=rs.y,
            heading=rs.heading,
            marker_id=rival.marker_id,
            color_bgr=rival.color_bgr,
            show_marker=self.show_rival_markers,
            label=f"C{rival_id}",
        )
        es = ego.physics.state
        return self._renderers[car_id].render(
            self.layout,
            car_x=es.x,
            car_y=es.y,
            heading=es.heading,
            speed_mps=es.speed_mps,
            yaw_rate_rps=es.yaw_rate_rps,
            traffic_light_state=self.traffic_light_state,
            other_cars=(rival_vis,),
        )

    def render_shared_minimap(self, size: int = 420) -> np.ndarray:
        """Render shared 4x4 m top-down arena map showing both cars, FOV cones, gates, and traffic light."""
        c1 = self._cars[1]
        c2 = self._cars[2]
        s1, s2 = c1.physics.state, c2.physics.state
        rival2 = RivalCarVisual(
            x=s2.x, y=s2.y, heading=s2.heading, marker_id=c2.marker_id, color_bgr=c2.color_bgr, label="C2"
        )
        # Render base map with Car 1 as ego and Car 2 as rival, then stamp crisp C1/C2 labels
        img = self._renderers[1].render_top_down(
            self.layout,
            car_x=s1.x,
            car_y=s1.y,
            heading=s1.heading,
            target_gate=c1.target_gate,
            gates_passed=max(c1.gates_passed, c2.gates_passed),
            traffic_light_state=self.traffic_light_state,
            size=size,
            other_cars=(rival2,),
        )
        room_half = self.layout.room_half_size_m

        def _w2px(wx: float, wy: float) -> tuple[int, int]:
            return (
                int(round(((wx + room_half) / (2.0 * room_half)) * (size - 1))),
                int(round(((wy + room_half) / (2.0 * room_half)) * (size - 1))),
            )

        for cid, slot in ((1, c1), (2, c2)):
            s = slot.physics.state
            # Place compact C1/C2 pill cleanly behind each car's rear bumper so side-by-side labels never swap!
            tail_px = _w2px(s.x - 0.19 * math.cos(s.heading), s.y - 0.19 * math.sin(s.heading))
            lbl = f"C{cid}"
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
            tx = max(4, min(size - tw - 6, tail_px[0] - tw // 2))
            ty = max(th + 4, min(size - 4, tail_px[1] + th // 2))
            cv2.rectangle(img, (tx - 3, ty - th - 2), (tx + tw + 3, ty + 2), (18, 22, 28), -1)
            cv2.rectangle(img, (tx - 3, ty - th - 2), (tx + tw + 3, ty + 2), slot.color_bgr, 1)
            cv2.putText(img, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (245, 248, 252), 1, cv2.LINE_AA)

        return img

    def get_car_ground_truth(self, car_id: int) -> GateGroundTruth:
        slot = self._cars[car_id]
        s = slot.physics.state
        dist_m: float | None = None
        angle_deg: float | None = None
        if slot.target_gate is not None:
            tg = self.layout.gate_by_number(slot.target_gate)
            dx, dy = tg.x - s.x, tg.y - s.y
            dist_m = math.hypot(dx, dy)
            angle_deg = math.degrees(wrap_angle(math.atan2(dy, dx) - s.heading))
        return GateGroundTruth(
            x=s.x,
            y=s.y,
            heading=s.heading,
            speed=s.speed_mps,
            target_gate=slot.target_gate,
            gates_passed=slot.gates_passed,
            just_passed_gate=slot.just_passed_gate,
            split_times=tuple(slot.split_times or ()),
            elapsed_time=self.elapsed_time,
            traffic_light_state=self.traffic_light_state,
            false_start=slot.false_start,
            gate_collision=slot.gate_collision,
            gate_collision_count=slot.gate_collision_count,
            wall_collision=slot.wall_collision,
            prop_collision=slot.prop_collision,
            race_finished=(slot.target_gate is None),
            dist_to_target_m=dist_m,
            angle_to_target_deg=angle_deg,
        )

    def get_summary_dict(self) -> dict[str, Any]:
        """Return full competition scoreboard and metadata (also exported as race_summary.json)."""
        cars_info: dict[str, Any] = {}
        for cid, slot in self._cars.items():
            s = slot.physics.state
            cars_info[str(cid)] = {
                "car_id": cid,
                "name": slot.name,
                "target_gate": slot.target_gate,
                "gates_passed": slot.gates_passed,
                "gate_count": self.spec.gate_count,
                "split_times": list(slot.split_times or ()),
                "finish_time_s": slot.finish_time_s,
                "race_finished": slot.target_gate is None,
                "false_start": slot.false_start,
                "gate_collision_count": slot.gate_collision_count,
                "car_collision_count": slot.car_collision_count,
                "speed_mps": round(s.speed_mps, 2),
                "wheel": round(slot.latest_cmd.wheel, 1),
                "speed_pct": round(slot.latest_cmd.speed, 1),
            }
        return {
            "frame_id": self.frame_id,
            "elapsed_time": round(self.elapsed_time, 2),
            "traffic_light_state": self.traffic_light_state,
            "traffic_light_mode": self.traffic_light_mode,
            "seed": self.seed,
            "difficulty": self.difficulty,
            "floor_theme": self.floor_theme,
            "realism_profile": self.realism_profile,
            "show_rival_markers": self.show_rival_markers,
            "winner_car_id": self.winner_car_id,
            "total_car_collisions": self.total_car_collisions,
            "cars": cars_info,
        }

    def export_summary(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            json.dump(self.get_summary_dict(), fh, indent=2)
        return out
