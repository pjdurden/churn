"""Typed results parsed from the native layer's JSON output."""
from __future__ import annotations

import json
from dataclasses import dataclass, field


@dataclass
class Metrics:
    wall_clock: int
    outer_steps_completed: int
    compute_busy_time: int
    straggler_stall_time: int
    joiner_stall_time: int
    evictions: int
    sidelines: int

    @classmethod
    def from_dict(cls, d: dict) -> "Metrics":
        return cls(
            wall_clock=d["wall_clock"],
            outer_steps_completed=d["outer_steps_completed"],
            compute_busy_time=d["compute_busy_time"],
            straggler_stall_time=d["straggler_stall_time"],
            joiner_stall_time=d["joiner_stall_time"],
            evictions=d["evictions"],
            sidelines=d["sidelines"],
        )

    def utilization(self) -> float:
        """busy / (busy + straggler_stall); 1.0 when no time elapsed. Mirrors Rust."""
        denom = self.compute_busy_time + self.straggler_stall_time
        return 1.0 if denom == 0 else self.compute_busy_time / denom


@dataclass
class Event:
    kind: str
    data: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "Event":
        return cls(kind=d["kind"], data={k: v for k, v in d.items() if k != "kind"})

    @property
    def at(self):
        return self.data.get("at")


def parse_trace(jsonl: str) -> list:
    """Parse newline-delimited JSON trace into a list of typed Events."""
    return [Event.from_dict(json.loads(line)) for line in jsonl.splitlines() if line.strip()]


@dataclass
class AbResult:
    baseline: Metrics
    straggler: Metrics

    @property
    def wall_clock_speedup(self) -> float:
        if self.straggler.wall_clock == 0:
            return 1.0
        return self.baseline.wall_clock / self.straggler.wall_clock

    @property
    def utilization_gain(self) -> float:
        return self.straggler.utilization() - self.baseline.utilization()

    @property
    def stall_reduction(self) -> int:
        return self.baseline.straggler_stall_time - self.straggler.straggler_stall_time
