"""Component 1: FPV Race-Mat & Phase 2 Gate-Arena Simulators."""

from src.simulator.env import FpvSimulator
from src.simulator.gate_arena import (
    SUPPORTED_DIFFICULTIES,
    SUPPORTED_FLOOR_THEMES,
    SUPPORTED_REALISM_PROFILES,
    SUPPORTED_TRAFFIC_LIGHT_MODES,
    ArenaFloorTheme,
    ArenaProp,
    GateArenaLayout,
    GateGroundTruth,
    GateLayoutDifficulty,
    GatePose,
    RealismProfile,
    TrafficLightMode,
    TrafficLightPose,
    TrafficLightSide,
    TrafficLightState,
    generate_gate_arena_layout,
)
from src.simulator.gate_env import GateArenaSimulator, GatePhysicsRealismConfig
from src.simulator.gate_renderer import GateArenaRenderer, GateRealismConfig, RivalCarVisual
from src.simulator.physics import CarPhysics, CarPhysicsConfig, CarState
from src.simulator.renderer import CameraConfig, FpvRenderer, NoiseConfig
from src.simulator.track import SUPPORTED_THEMES, Track, TrackProjection, TrackTheme
from src.simulator.world_props import WorldProp, WorldScenery, generate_world_scenery

__all__ = [
    "ArenaFloorTheme",
    "ArenaProp",
    "CameraConfig",
    "CarPhysics",
    "CarPhysicsConfig",
    "CarState",
    "FpvRenderer",
    "FpvSimulator",
    "GateArenaLayout",
    "GateArenaRenderer",
    "GateArenaSimulator",
    "GateGroundTruth",
    "GateLayoutDifficulty",
    "GatePhysicsRealismConfig",
    "GatePose",
    "GateRealismConfig",
    "NoiseConfig",
    "RealismProfile",
    "RivalCarVisual",
    "SUPPORTED_DIFFICULTIES",
    "SUPPORTED_FLOOR_THEMES",
    "SUPPORTED_REALISM_PROFILES",
    "SUPPORTED_THEMES",
    "SUPPORTED_TRAFFIC_LIGHT_MODES",
    "Track",
    "TrackProjection",
    "TrackTheme",
    "TrafficLightMode",
    "TrafficLightPose",
    "TrafficLightSide",
    "TrafficLightState",
    "WorldProp",
    "WorldScenery",
    "generate_gate_arena_layout",
    "generate_world_scenery",
]
