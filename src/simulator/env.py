"""FpvSimulator environment implementing VideoSource and CarActuator."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.core.interfaces import CarActuator, VideoSource
from src.core.models import ControlCommand, Frame, GroundTruth
from src.simulator.physics import CarPhysics, CarPhysicsConfig
from src.simulator.renderer import CameraConfig, FpvRenderer, NoiseConfig
from src.simulator.track import SUPPORTED_THEMES, Track, TrackTheme


class FpvSimulator(VideoSource, CarActuator):
    """Closed-loop FPV RC car simulator with Ground Truth and optional headless fast mode."""

    def __init__(
        self,
        track: Track,
        fps: float = 25.0,
        physics_config: CarPhysicsConfig | None = None,
        camera_config: CameraConfig | None = None,
        noise_config: NoiseConfig | None = None,
        headless: bool = False,
        seed: int | None = None,
    ) -> None:
        if fps <= 0.0:
            raise ValueError(f"fps must be positive, got {fps}")
        self.track = track
        self._fps = float(fps)
        self.dt = 1.0 / self._fps
        self.headless = headless

        self.physics = CarPhysics(physics_config)
        self.renderer = FpvRenderer(camera=camera_config, noise=noise_config, seed=seed)

        self._opened = False
        self._frame_id = 0
        self._elapsed_time = 0.0
        self._lap_count = 0
        self._prev_s_norm = 0.0
        self._latest_command = ControlCommand.stop()
        self.reset()

    @classmethod
    def from_track_file(
        cls,
        track_path: str | Path,
        theme: TrackTheme = "dark_mat",
        fps: float = 25.0,
        physics_config: CarPhysicsConfig | None = None,
        camera_config: CameraConfig | None = None,
        noise_config: NoiseConfig | None = None,
        headless: bool = False,
        seed: int | None = None,
    ) -> FpvSimulator:
        """Convenience factory loading a YAML track file."""
        track = Track.from_yaml(track_path, theme=theme)
        return cls(
            track=track,
            fps=fps,
            physics_config=physics_config,
            camera_config=camera_config,
            noise_config=noise_config,
            headless=headless,
            seed=seed,
        )

    @property
    def fps(self) -> float:
        return self._fps

    def reset(
        self,
        x: float | None = None,
        y: float | None = None,
        heading: float | None = None,
        *,
        randomize_scenery: bool = False,
    ) -> GroundTruth:
        """Reset car to the start line (or custom pose) and zero race timers/laps."""
        if randomize_scenery:
            self.renderer.randomize_scenery(self.track)
        sx, sy, sh = self.track.start_pose()
        self.physics.reset(
            sx if x is None else x,
            sy if y is None else y,
            sh if heading is None else heading,
        )
        self._frame_id = 0
        self._elapsed_time = 0.0
        self._lap_count = 0
        self._latest_command = ControlCommand.stop()
        proj = self.track.project(self.physics.state.x, self.physics.state.y, self.physics.state.heading)
        self._prev_s_norm = proj.s_norm
        return self.get_ground_truth()

    def set_theme(self, theme: TrackTheme) -> None:
        """Change visual mat theme on the fly (dark_mat / pink_board / white_board)."""
        self.track.set_theme(theme)

    def cycle_theme(self) -> TrackTheme:
        """Cycle to the next visual track theme and return it."""
        idx = SUPPORTED_THEMES.index(self.track.theme)
        next_theme = SUPPORTED_THEMES[(idx + 1) % len(SUPPORTED_THEMES)]
        self.track.set_theme(next_theme)
        return next_theme

    # --- VideoSource interface ---

    def open(self) -> None:
        self._opened = True

    def read(self) -> Frame | None:
        """Render and return the current FPV Frame (returns None in headless mode)."""
        if self.headless:
            return None
        s = self.physics.state
        img = self.renderer.render(
            self.track,
            car_x=s.x,
            car_y=s.y,
            heading=s.heading,
            yaw_rate_rps=s.yaw_rate_rps,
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
        """Apply a ControlCommand and advance simulation by one frame interval (dt)."""
        self._latest_command = command
        self._advance(command, self.dt)

    def stop(self) -> None:
        self._latest_command = ControlCommand.stop()

    # --- High-level step & Ground Truth API ---

    def _advance(self, command: ControlCommand, dt: float) -> None:
        self.physics.step(command, dt)
        self._elapsed_time += dt
        self._frame_id += 1

        proj = self.track.project(self.physics.state.x, self.physics.state.y, self.physics.state.heading)
        # Detect forward/backward start-line wrap crossing
        delta_s = proj.s_norm - self._prev_s_norm
        if delta_s < -0.5:
            self._lap_count += 1
        elif delta_s > 0.5:
            self._lap_count = max(0, self._lap_count - 1)
        self._prev_s_norm = proj.s_norm

    def step(self, command: ControlCommand, dt: float | None = None) -> tuple[Frame | None, GroundTruth]:
        """Advance physics by dt (default 1/fps) and return (Frame | None, GroundTruth)."""
        self._latest_command = command
        self._advance(command, self.dt if dt is None else dt)
        return self.read(), self.get_ground_truth()

    def get_ground_truth(self) -> GroundTruth:
        """Return exact vehicle & track GroundTruth at the current step.

        Uses strict multi-wheel off-track detection: >1 wheel outside the road border counts as off-track.
        """
        s = self.physics.state
        cfg = self.physics.config
        proj = self.track.project(s.x, s.y, s.heading)
        wheels_out = self.track.count_wheels_outside(
            s.x, s.y, s.heading, car_length_m=cfg.car_length_m, car_width_m=cfg.car_width_m
        )
        return GroundTruth(
            x=s.x,
            y=s.y,
            heading=s.heading,
            speed=s.speed_mps,
            lateral_offset=proj.lateral_offset,
            is_off_track=proj.is_off_track or (wheels_out > 1),
            lap_count=self._lap_count,
            elapsed_time=self._elapsed_time,
        )

    def render_top_down(self, size: int = 360) -> np.ndarray:
        """Render a top-down minimap showing the track and current car pose."""
        s = self.physics.state
        cfg = self.physics.config
        return self.track.render_top_down(
            s.x,
            s.y,
            s.heading,
            size=size,
            car_length_m=cfg.car_length_m,
            car_width_m=cfg.car_width_m,
        )
