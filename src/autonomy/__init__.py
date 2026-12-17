"""Component 2: Autonomous driving perception (contrast lane CV), Pure Pursuit control, and optimizer."""

from src.autonomy.benchmark import SimBenchmarkResult, run_sim_benchmark
from src.autonomy.control import (
    DEFAULT_CONTROLLER_CONFIG_PATH,
    PurePursuitConfig,
    PurePursuitController,
    load_controller_config,
    save_controller_config,
)
from src.autonomy.optimize import CandidateScore, evaluate_candidate, optimize_controller
from src.autonomy.perception import ContrastLanePerception, PerceptionConfig

__all__ = [
    "CandidateScore",
    "ContrastLanePerception",
    "DEFAULT_CONTROLLER_CONFIG_PATH",
    "PerceptionConfig",
    "PurePursuitConfig",
    "PurePursuitController",
    "SimBenchmarkResult",
    "evaluate_candidate",
    "load_controller_config",
    "optimize_controller",
    "run_sim_benchmark",
    "save_controller_config",
]
