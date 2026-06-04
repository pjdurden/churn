"""High-level run()/compare() wrapping the native module."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional

from . import _native
from .policy import Baseline, StragglerConfig
from .result import AbResult, Metrics, parse_trace
from .scenario import Scenario


@dataclass
class RunResult:
    metrics: Metrics
    trace: list  # list[Event]


def run(scenario: Scenario, policy=None) -> RunResult:
    """Run a scenario under a policy (default Baseline()). Returns metrics + typed trace."""
    if policy is None:
        policy = Baseline()
    metrics_json, trace_jsonl = _native.run(scenario.to_json(), policy.to_json())
    return RunResult(metrics=Metrics.from_dict(json.loads(metrics_json)), trace=parse_trace(trace_jsonl))


def compare(scenario: Scenario, config: Optional[StragglerConfig] = None) -> AbResult:
    """A/B the scenario under baseline vs straggler. Returns both Metrics + deltas."""
    if config is None:
        config = StragglerConfig()
    out = json.loads(_native.ab_compare(scenario.to_json(), json.dumps(config.to_dict())))
    return AbResult(baseline=Metrics.from_dict(out["baseline"]), straggler=Metrics.from_dict(out["straggler"]))
