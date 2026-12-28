"""Closed-loop 2x2 m Gate-Arena FPV Simulator implementing VideoSource & CarActuator (M8.2).

Physics & collision rules:
  - Gates: ghost pillars (never stop the car; flag `gate_collision` & increment `gate_collision_count`).
  - Room perimeter (4x4 m walls) & room props (>2.5x2.5 m): rigid physical barriers that stop/slide the car.
  - Realistic car imperfections (controlled by `clean` / `realistic` / `stress` profile):
    wheel-scrub slowdown during sharp turns, slight steering trim drift, battery speed variance,
    and per-step WiFi/RTSP command delay jitter.
  - Sequential forward-only gate passing (1 -> 10) with Gate 1 traffic-light false-start detection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

import numpy as np

from src.core.interfaces import CarActuator, VideoSource
from src.core.models import WHEEL_CENTER, ControlCommand, Frame
from src.gates.spec import DEFAULT_GATE_SPEC_PATH, GateArenaSpec, load_gate_spec
from src.simulator.gate_arena import (
    SUPPORTED_DIFFICULTIES,
    SUPPORTED_FLOOR_THEMES,
    SUPPORTED_REALISM_PROFILES,
    SUPPORTED_TRAFFIC_LIGHT_MODES,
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
from src.simulator.gate_renderer import GateArenaRenderer, GateRealismConfig, RivalCarVisual
from src.simulator.physics import CarPhysics, CarPhysicsConfig
from src.simulator.renderer import CameraConfig
from src.simulator.track import wrap_angle


@dataclass(frozen=True)
class GatePhysicsRealismConfig:
    """Real-world RC car physics imperfections controlled by realism profile."""

    turn_scrub_factor: float = 0.22               # Fractional speed drop at full steering lock
    steering_trim_std_deg: float = 1.0            # Per-run slight steering trim bias (+/- deg)
    battery_scale_range: tuple[float, float] = (0.94, 1.04)  # Per-run battery speed factor
    delay_jitter_prob: float = 0.10               # Probability of 1-frame command delivery jitter

    @classmethod
    def from_profile(cls, profile: RealismProfile) -> GatePhysicsRealismConfig:
        if profile == "clean":
            return cls(
                turn_scrub_factor=0.0,
                steering_trim_std_deg=0.0,
                battery_scale_range=(1.0, 1.0),
                delay_jitter_prob=0.0,
            )
        if profile == "stress":
            return cls(
                turn_scrub_factor=0.35,
                steering_trim_std_deg=2.2,
                battery_scale_range=(0.86, 1.06),
                delay_jitter_prob=0.22,
            )
        return cls()


class GateArenaSimulator(VideoSource, CarActuator):
    """Closed-loop 2x2 m ArUco Gate-Arena simulator inside a 4x4 m indoor room."""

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
        traffic_light_side: TrafficLightSide = "random",
        physics_config: CarPhysicsConfig | None = None,
        camera_config: CameraConfig | None = None,
        headless: bool = False,
    ) -> None:
        if fps <= 0.0:
            raise ValueError(f"fps must be positive, got {fps}")
        if floor_theme not in SUPPORTED_FLOOR_THEMES:
            raise ValueError(f"Unsupported floor_theme={floor_theme!r}")
        if difficulty not in SUPPORTED_DIFFICULTIES:
            raise ValueError(f"Unsupported difficulty={difficulty!r}")
        if realism_profile not in SUPPORTED_REALISM_PROFILES:
            raise ValueError(f"Unsupported realism_profile={realism_profile!r}")
        if traffic_light_mode not in SUPPORTED_TRAFFIC_LIGHT_MODES:
            raise ValueError(f"Unsupported traffic_light_mode={traffic_light_mode!r}")

        self.spec = spec or load_gate_spec(DEFAULT_GATE_SPEC_PATH)
        self._fps = float(fps)
        self.dt = 1.0 / self._fps
        self.headless = bool(headless)

        self.seed = int(seed)
        self.difficulty: GateLayoutDifficulty = difficulty
        self.floor_theme: ArenaFloorTheme = floor_theme
        self.realism_profile: RealismProfile = realism_profile
        self.traffic_light_mode: TrafficLightMode = traffic_light_mode
        self.traffic_light_side: TrafficLightSide = traffic_light_side

        self._base_physics_cfg = physics_config or CarPhysicsConfig()
        self.physics = CarPhysics(self._base_physics_cfg)
        self._phys_realism = GatePhysicsRealismConfig.from_profile(realism_profile)
        self._opt_realism = GateRealismConfig.from_profile(realism_profile)

        self.renderer = GateArenaRenderer(
            self.spec,
            camera=camera_config or CameraConfig(),
            realism=self._opt_realism,
            floor_theme=floor_theme,
            seed=self.seed,
        )

        self._rng = np.random.default_rng(self.seed + 7919)
        self._opened = False
        self._frame_id = 0
        self._elapsed_time = 0.0
        self._latest_command = ControlCommand.stop()
        self._prev_command = ControlCommand.stop()

        # Per-run sampled car imperfections
        self._run_trim_wheel_offset: float = 0.0
        self._run_battery_scale: float = 1.0

        # Traffic light auto-timer parameters
        self._auto_red_duration_s: float = 3.0
        self._auto_yellow_duration_s: float = 1.0

        # Race & collision state
        self._target_gate: int | None = 1
        self._gates_passed: int = 0
        self._just_passed_gate: int | None = None
        self._split_times: list[float] = []
        self._false_start: bool = False
        self._gate_collision: bool = False
        self._was_in_gate_collision: bool = False
        self._gate_collision_count: int = 0
        self._wall_collision: bool = False
        self._prop_collision: bool = False
        self._other_cars: tuple[RivalCarVisual, ...] = ()

        self.layout: GateArenaLayout = generate_gate_arena_layout(
            self.spec,
            seed=self.seed,
            difficulty=self.difficulty,
            traffic_light_side=self.traffic_light_side,
            gate_tilt_std_deg=self._opt_realism.gate_tilt_deg,
        )
        self.reset()

    @classmethod
    def from_spec_file(
        cls,
        spec_path: str | Path = DEFAULT_GATE_SPEC_PATH,
        **kwargs,
    ) -> GateArenaSimulator:
        spec = load_gate_spec(spec_path)
        return cls(spec=spec, **kwargs)

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def traffic_light_state(self) -> TrafficLightState:
        """Return active traffic light lamp ('red' | 'yellow' | 'green')."""
        if self.traffic_light_mode != "auto":
            return self.traffic_light_mode  # type: ignore[return-value]
        if self._elapsed_time < self._auto_red_duration_s:
            return "red"
        if self._elapsed_time < (self._auto_red_duration_s + self._auto_yellow_duration_s):
            return "yellow"
        return "green"

    def set_floor_theme(self, theme: ArenaFloorTheme) -> None:
        if theme not in SUPPORTED_FLOOR_THEMES:
            raise ValueError(f"Unsupported floor_theme={theme!r}")
        self.floor_theme = theme
        self.renderer.set_floor_theme(theme)

    def cycle_floor_theme(self) -> ArenaFloorTheme:
        idx = SUPPORTED_FLOOR_THEMES.index(self.floor_theme)
        nxt = SUPPORTED_FLOOR_THEMES[(idx + 1) % len(SUPPORTED_FLOOR_THEMES)]
        self.set_floor_theme(nxt)
        return nxt

    def set_realism_profile(self, profile: RealismProfile, *, regenerate_layout: bool = False) -> None:
        if profile not in SUPPORTED_REALISM_PROFILES:
            raise ValueError(f"Unsupported realism_profile={profile!r}")
        self.realism_profile = profile
        self._phys_realism = GatePhysicsRealismConfig.from_profile(profile)
        self._opt_realism = GateRealismConfig.from_profile(profile)
        self.renderer.set_realism(self._opt_realism)
        self._sample_run_physics_imperfections()
        if regenerate_layout:
            self.regenerate_layout(seed=self.seed, difficulty=self.difficulty)

    def cycle_realism_profile(self) -> RealismProfile:
        idx = SUPPORTED_REALISM_PROFILES.index(self.realism_profile)
        nxt = SUPPORTED_REALISM_PROFILES[(idx + 1) % len(SUPPORTED_REALISM_PROFILES)]
        self.set_realism_profile(nxt)
        return nxt

    def set_traffic_light_mode(self, mode: TrafficLightMode) -> None:
        if mode not in SUPPORTED_TRAFFIC_LIGHT_MODES:
            raise ValueError(f"Unsupported traffic_light_mode={mode!r}")
        self.traffic_light_mode = mode

    def cycle_traffic_light_mode(self) -> TrafficLightMode:
        idx = SUPPORTED_TRAFFIC_LIGHT_MODES.index(self.traffic_light_mode)
        nxt = SUPPORTED_TRAFFIC_LIGHT_MODES[(idx + 1) % len(SUPPORTED_TRAFFIC_LIGHT_MODES)]
        self.set_traffic_light_mode(nxt)
        return nxt

    def set_other_cars(self, other_cars: Sequence[RivalCarVisual]) -> None:
        """Update visible rival cars in the arena (used by M10 multi-car competition)."""
        self._other_cars = tuple(other_cars)

    def regenerate_layout(
        self,
        *,
        seed: int | None = None,
        difficulty: GateLayoutDifficulty | None = None,
        traffic_light_side: TrafficLightSide | None = None,
    ) -> GateGroundTruth:
        """Generate a new 10-gate course and reset the car to the Gate 1 start pose."""
        if seed is not None:
            self.seed = int(seed)
        if difficulty is not None:
            if difficulty not in SUPPORTED_DIFFICULTIES:
                raise ValueError(f"Unsupported difficulty={difficulty!r}")
            self.difficulty = difficulty
        if traffic_light_side is not None:
            self.traffic_light_side = traffic_light_side

        self.layout = generate_gate_arena_layout(
            self.spec,
            seed=self.seed,
            difficulty=self.difficulty,
            traffic_light_side=self.traffic_light_side,
            gate_tilt_std_deg=self._opt_realism.gate_tilt_deg,
        )
        return self.reset()

    def _sample_run_physics_imperfections(self) -> None:
        pr = self._phys_realism
        if pr.steering_trim_std_deg > 1e-4:
            trim_deg = float(self._rng.uniform(-pr.steering_trim_std_deg, pr.steering_trim_std_deg))
            # Convert degrees into normalized wheel % offset (50% = max_steer_deg)
            self._run_trim_wheel_offset = (trim_deg / max(5.0, self._base_physics_cfg.max_steer_deg)) * 50.0
        else:
            self._run_trim_wheel_offset = 0.0

        lo, hi = pr.battery_scale_range
        self._run_battery_scale = float(self._rng.uniform(lo, hi)) if hi > lo else float(lo)

    def reset(
        self,
        x: float | None = None,
        y: float | None = None,
        heading: float | None = None,
    ) -> GateGroundTruth:
        """Reset car to Gate 1 start pose (or custom pose), timers, splits, and traffic-light countdown."""
        self._rng = np.random.default_rng(self.seed + 7919)
        self._sample_run_physics_imperfections()
        self._auto_red_duration_s = float(self._rng.uniform(2.0, 5.0))

        sx, sy, sh = self.layout.start_pose
        self.physics.reset(
            sx if x is None else float(x),
            sy if y is None else float(y),
            sh if heading is None else float(heading),
        )
        self._frame_id = 0
        self._elapsed_time = 0.0
        self._latest_command = ControlCommand.stop()
        self._prev_command = ControlCommand.stop()

        self._target_gate = 1
        self._gates_passed = 0
        self._just_passed_gate = None
        self._split_times = []
        self._false_start = False
        self._gate_collision = False
        self._was_in_gate_collision = False
        self._gate_collision_count = 0
        self._wall_collision = False
        self._prop_collision = False
        return self.get_ground_truth()

    # --- VideoSource interface ---

    def open(self) -> None:
        self._opened = True

    def read(self) -> Frame | None:
        if self.headless:
            return None
        s = self.physics.state
        img = self.renderer.render(
            self.layout,
            car_x=s.x,
            car_y=s.y,
            heading=s.heading,
            speed_mps=s.speed_mps,
            yaw_rate_rps=s.yaw_rate_rps,
            traffic_light_state=self.traffic_light_state,
            other_cars=self._other_cars,
        )
        return Frame(
            image=img,
            frame_id=self._frame_id,
            timestamp=self._elapsed_time,
            fps=self._fps,
        )

    def close(self) -> None:
        self._opened = False

    # --- CarActuator interface ---

    def connect(self) -> None:
        self._opened = True

    def send(self, command: ControlCommand) -> None:
        self._latest_command = command
        self._advance(command, self.dt)

    def stop(self) -> None:
        self._latest_command = ControlCommand.stop()

    # --- Physics perturbations, collisions & gate crossing ---

    def _apply_physics_imperfections(self, command: ControlCommand) -> ControlCommand:
        pr = self._phys_realism
        # Random 1-frame command delivery jitter (repeat previous packet briefly)
        effective = command
        if pr.delay_jitter_prob > 0.0 and float(self._rng.random()) < pr.delay_jitter_prob:
            effective = self._prev_command
        self._prev_command = command

        # Apply slight steering trim offset
        wheel = effective.wheel + self._run_trim_wheel_offset

        # Apply wheel-scrub speed drag during sharp turns + battery speed scaling
        speed = effective.speed
        if abs(speed) > 0.5:
            steer_effort = min(1.0, abs(effective.wheel - WHEEL_CENTER) / 50.0)
            scrub = 1.0 - pr.turn_scrub_factor * (steer_effort ** 1.5)
            speed = speed * scrub * self._run_battery_scale

        return ControlCommand(wheel=wheel, speed=speed)

    def _resolve_room_and_prop_collisions(self) -> tuple[bool, bool]:
        """Enforce rigid 4x4 m room walls and rigid >2.5x2.5 m room obstacles."""
        s = self.physics.state
        car_rad = max(0.02, 0.5 * self.physics.config.car_length_m * 0.72)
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
            # Damp velocity when pushing into a room wall while still allowing backing out
            vx = s.speed_mps * math.cos(s.heading)
            vy = s.speed_mps * math.sin(s.heading)
            if (s.x >= wall_limit - 1e-6 and vx > 0.0) or (s.x <= -wall_limit + 1e-6 and vx < 0.0):
                s.speed_mps *= 0.25
            if (s.y >= wall_limit - 1e-6 and vy > 0.0) or (s.y <= -wall_limit + 1e-6 and vy < 0.0):
                s.speed_mps *= 0.25

        prop_hit = False
        for prop in self.layout.props:
            dx = s.x - prop.x
            dy = s.y - prop.y
            dist = math.hypot(dx, dy)
            min_dist = prop.collision_radius_m + car_rad
            if dist < min_dist:
                prop_hit = True
                if dist < 1e-6:
                    nx, ny = 1.0, 0.0
                else:
                    nx, ny = dx / dist, dy / dist
                s.x = prop.x + nx * min_dist
                s.y = prop.y + ny * min_dist
                # If moving into the obstacle, damp velocity (still lets car reverse away!)
                v_into = (s.speed_mps * math.cos(s.heading)) * (-nx) + (s.speed_mps * math.sin(s.heading)) * (-ny)
                if v_into > 0.0:
                    s.speed_mps *= 0.15

        return wall_hit, prop_hit

    def _check_ghost_gate_pillar_collision(self) -> bool:
        """Return True if the car body overlaps any gate pillar (ghost: does NOT stop the car)."""
        s = self.physics.state
        g = self.spec.geometry
        hi_w = 0.5 * g.inner_width_m
        ho_w = 0.5 * g.outer_width_m
        car_r = 0.5 * self.physics.config.car_width_m + 0.004  # ~1.9 cm lateral body radius
        pillar_depth = 0.5 * (g.foot_width_mm / 1000.0)        # ~3.5 cm base-foot depth

        for gate in self.layout.gates:
            lx, ly = gate.world_to_local_2d(s.x, s.y)
            if abs(ly) <= (pillar_depth + car_r):
                if (hi_w - car_r) <= abs(lx) <= (ho_w + car_r):
                    return True
        return False

    def _check_target_gate_crossing(self, prev_x: float, prev_y: float, curr_x: float, curr_y: float) -> int | None:
        """Detect strictly sequential, forward-only (-Y -> +Y) crossing of the current target gate opening."""
        if self._target_gate is None:
            return None
        gate = self.layout.gate_by_number(self._target_gate)
        lx0, ly0 = gate.world_to_local_2d(prev_x, prev_y)
        lx1, ly1 = gate.world_to_local_2d(curr_x, curr_y)

        # Must cross plane gy = 0 strictly in forward direction (front -> back)
        if ly0 < 0.0 <= ly1:
            t = (-ly0) / max(1e-9, ly1 - ly0)
            lx_cross = lx0 + t * (lx1 - lx0)
            half_opening = 0.5 * self.spec.geometry.inner_width_m
            if abs(lx_cross) <= half_opening:
                passed = self._target_gate
                if passed == self.spec.start_gate_number and self.traffic_light_state != "green":
                    self._false_start = True
                self._gates_passed += 1
                self._split_times.append(round(self._elapsed_time, 3))
                if self._gates_passed >= self.spec.gate_count:
                    self._target_gate = None
                else:
                    self._target_gate = passed + 1
                return passed
        return None

    def _advance(self, command: ControlCommand, dt: float) -> None:
        prev_x = self.physics.state.x
        prev_y = self.physics.state.y

        eff_cmd = self._apply_physics_imperfections(command)
        self.physics.step(eff_cmd, dt)
        self._elapsed_time += dt
        self._frame_id += 1

        self._wall_collision, self._prop_collision = self._resolve_room_and_prop_collisions()

        hit_pillar = self._check_ghost_gate_pillar_collision()
        self._gate_collision = hit_pillar
        if hit_pillar and not self._was_in_gate_collision:
            self._gate_collision_count += 1
        self._was_in_gate_collision = hit_pillar

        self._just_passed_gate = self._check_target_gate_crossing(
            prev_x, prev_y, self.physics.state.x, self.physics.state.y
        )

    def step(self, command: ControlCommand, dt: float | None = None) -> tuple[Frame | None, GateGroundTruth]:
        """Advance physics by dt (default 1/fps) and return (Frame | None, GateGroundTruth)."""
        self._latest_command = command
        self._advance(command, self.dt if dt is None else dt)
        return self.read(), self.get_ground_truth()

    def get_ground_truth(self) -> GateGroundTruth:
        s = self.physics.state
        dist_m: float | None = None
        angle_deg: float | None = None
        if self._target_gate is not None:
            tg = self.layout.gate_by_number(self._target_gate)
            dx = tg.x - s.x
            dy = tg.y - s.y
            dist_m = math.hypot(dx, dy)
            bearing = math.atan2(dy, dx)
            angle_deg = math.degrees(wrap_angle(bearing - s.heading))

        return GateGroundTruth(
            x=s.x,
            y=s.y,
            heading=s.heading,
            speed=s.speed_mps,
            target_gate=self._target_gate,
            gates_passed=self._gates_passed,
            just_passed_gate=self._just_passed_gate,
            split_times=tuple(self._split_times),
            elapsed_time=self._elapsed_time,
            traffic_light_state=self.traffic_light_state,
            false_start=self._false_start,
            gate_collision=self._gate_collision,
            gate_collision_count=self._gate_collision_count,
            wall_collision=self._wall_collision,
            prop_collision=self._prop_collision,
            race_finished=(self._target_gate is None),
            dist_to_target_m=dist_m,
            angle_to_target_deg=angle_deg,
        )

    def render_top_down(self, size: int = 360) -> np.ndarray:
        s = self.physics.state
        return self.renderer.render_top_down(
            self.layout,
            car_x=s.x,
            car_y=s.y,
            heading=s.heading,
            target_gate=self._target_gate,
            gates_passed=self._gates_passed,
            traffic_light_state=self.traffic_light_state,
            size=size,
            other_cars=self._other_cars,
        )
