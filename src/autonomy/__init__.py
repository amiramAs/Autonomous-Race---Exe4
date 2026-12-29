"""Component 2: Autonomous driving perception, control, 2D gate SLAM, and benchmarks."""

from src.autonomy.benchmark import SimBenchmarkResult, run_sim_benchmark
from src.autonomy.control import (
    DEFAULT_CONTROLLER_CONFIG_PATH,
    PurePursuitConfig,
    PurePursuitController,
    load_controller_config,
    save_controller_config,
)
from src.autonomy.gate_benchmark import GateBenchmarkResult, compute_map_position_error_vs_gt, run_gate_benchmark_episode
from src.autonomy.gate_controller import (
    GateControlDecision,
    GateControllerConfig,
    GateControllerMode,
    GateNavigationController,
)
from src.autonomy.gate_mapper import GATES_MAP_CSV_HEADER, GateArenaMapper, MapSnapshot, MappedGate
from src.autonomy.gate_perception import (
    DEFAULT_CAMERA_CAL_PATH,
    CameraIntrinsics,
    DetectedLightColor,
    GateObservation,
    GatePerception,
    GatePerceptionState,
    RivalObservation,
    TrafficLightObservation,
)
from src.autonomy.optimize import CandidateScore, evaluate_candidate, optimize_controller
from src.autonomy.perception import ContrastLanePerception, PerceptionConfig

__all__ = [
    "CameraIntrinsics",
    "CandidateScore",
    "ContrastLanePerception",
    "DEFAULT_CAMERA_CAL_PATH",
    "DEFAULT_CONTROLLER_CONFIG_PATH",
    "DetectedLightColor",
    "GATES_MAP_CSV_HEADER",
    "GateArenaMapper",
    "GateBenchmarkResult",
    "GateControlDecision",
    "GateControllerConfig",
    "GateControllerMode",
    "GateNavigationController",
    "GateObservation",
    "GatePerception",
    "GatePerceptionState",
    "MapSnapshot",
    "MappedGate",
    "PerceptionConfig",
    "PurePursuitConfig",
    "PurePursuitController",
    "RivalObservation",
    "SimBenchmarkResult",
    "TrafficLightObservation",
    "compute_map_position_error_vs_gt",
    "evaluate_candidate",
    "load_controller_config",
    "optimize_controller",
    "run_gate_benchmark_episode",
    "run_sim_benchmark",
    "save_controller_config",
]
