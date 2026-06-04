"""churn — Python bindings for the deterministic DiLoCo simulator."""
from . import _native  # noqa: F401  (the compiled PyO3 module)
from ._run import RunResult, compare, run
from .policy import Baseline, Straggler, StragglerConfig
from .result import AbResult, Event, Metrics, parse_trace
from .scenario import (
    ClearPartition,
    Crash,
    Leave,
    Partition,
    Restore,
    Scenario,
    Slow,
    WorkerSpec,
)

__all__ = [
    "Scenario", "WorkerSpec", "Crash", "Leave", "Slow", "Partition", "ClearPartition", "Restore",
    "Baseline", "Straggler", "StragglerConfig",
    "Metrics", "Event", "AbResult", "parse_trace",
    "run", "compare", "RunResult",
]
