"""Component 2: Autonomous driving perception (contrast lane CV) and Pure Pursuit control."""

from src.autonomy.benchmark import SimBenchmarkResult, run_sim_benchmark
from src.autonomy.control import PurePursuitConfig, PurePursuitController
from src.autonomy.perception import ContrastLanePerception, PerceptionConfig

__all__ = [
    "ContrastLanePerception",
    "PerceptionConfig",
    "PurePursuitConfig",
    "PurePursuitController",
    "SimBenchmarkResult",
    "run_sim_benchmark",
]
