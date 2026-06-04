"""Scenario builders that serialize to the engine's existing JSON schema."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class WorkerSpec:
    id: int
    join_at: int
    inner_step_mean: int
    inner_step_jitter: int

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "join_at": self.join_at,
            "inner_step_mean": self.inner_step_mean,
            "inner_step_jitter": self.inner_step_jitter,
        }


# --- Inject variants (each tags itself with the serde "op" discriminant) ---
@dataclass
class Crash:
    id: int
    at: int

    def to_dict(self) -> dict:
        return {"op": "Crash", "id": self.id, "at": self.at}


@dataclass
class Leave:
    id: int
    at: int

    def to_dict(self) -> dict:
        return {"op": "Leave", "id": self.id, "at": self.at}


@dataclass
class Slow:
    id: int
    at: int
    factor: int

    def to_dict(self) -> dict:
        return {"op": "Slow", "id": self.id, "at": self.at, "factor": self.factor}


@dataclass
class Partition:
    at: int
    groups: list

    def to_dict(self) -> dict:
        return {"op": "Partition", "at": self.at, "groups": self.groups}


@dataclass
class ClearPartition:
    at: int

    def to_dict(self) -> dict:
        return {"op": "ClearPartition", "at": self.at}


@dataclass
class Restore:
    id: int
    at: int

    def to_dict(self) -> dict:
        return {"op": "Restore", "id": self.id, "at": self.at}


_INJECT_BY_OP = {
    "Crash": lambda d: Crash(id=d["id"], at=d["at"]),
    "Leave": lambda d: Leave(id=d["id"], at=d["at"]),
    "Slow": lambda d: Slow(id=d["id"], at=d["at"], factor=d["factor"]),
    "Partition": lambda d: Partition(at=d["at"], groups=d["groups"]),
    "ClearPartition": lambda d: ClearPartition(at=d["at"]),
    "Restore": lambda d: Restore(id=d["id"], at=d["at"]),
}


def _inject_from_dict(d: dict):
    op = d["op"]
    if op not in _INJECT_BY_OP:
        raise ValueError(f"unknown inject op: {op}")
    return _INJECT_BY_OP[op](d)


@dataclass
class Scenario:
    seed: int
    inner_steps: int
    target_outer_steps: int
    horizon: int
    heartbeat_period: int
    heartbeat_miss_threshold: int
    base_latency: int
    bandwidth_bpus: int
    state_bytes: int
    workers: list
    injects: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "seed": self.seed,
            "workers": [w.to_dict() for w in self.workers],
            "injects": [i.to_dict() for i in self.injects],
            "inner_steps": self.inner_steps,
            "target_outer_steps": self.target_outer_steps,
            "horizon": self.horizon,
            "heartbeat_period": self.heartbeat_period,
            "heartbeat_miss_threshold": self.heartbeat_miss_threshold,
            "base_latency": self.base_latency,
            "bandwidth_bpus": self.bandwidth_bpus,
            "state_bytes": self.state_bytes,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, d: dict) -> "Scenario":
        return cls(
            seed=d["seed"],
            inner_steps=d["inner_steps"],
            target_outer_steps=d["target_outer_steps"],
            horizon=d["horizon"],
            heartbeat_period=d["heartbeat_period"],
            heartbeat_miss_threshold=d["heartbeat_miss_threshold"],
            base_latency=d["base_latency"],
            bandwidth_bpus=d["bandwidth_bpus"],
            state_bytes=d["state_bytes"],
            workers=[WorkerSpec(**w) for w in d["workers"]],
            injects=[_inject_from_dict(i) for i in d.get("injects", [])],
        )

    @classmethod
    def from_json(cls, s: str) -> "Scenario":
        return cls.from_dict(json.loads(s))

    @classmethod
    def from_file(cls, path) -> "Scenario":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
