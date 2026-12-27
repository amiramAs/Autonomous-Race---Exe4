"""Component 1: FPV Race-Mat Simulator."""

from src.simulator.env import FpvSimulator
from src.simulator.physics import CarPhysics, CarPhysicsConfig, CarState
from src.simulator.renderer import CameraConfig, FpvRenderer, NoiseConfig
from src.simulator.track import SUPPORTED_THEMES, Track, TrackProjection, TrackTheme
from src.simulator.world_props import WorldProp, WorldScenery, generate_world_scenery

__all__ = [
    "CameraConfig",
    "CarPhysics",
    "CarPhysicsConfig",
    "CarState",
    "FpvRenderer",
    "FpvSimulator",
    "NoiseConfig",
    "SUPPORTED_THEMES",
    "Track",
    "TrackProjection",
    "TrackTheme",
    "WorldProp",
    "WorldScenery",
    "generate_world_scenery",
]
