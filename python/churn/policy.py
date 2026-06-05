"""Policy selectors. Built-in policies only — the logic stays in Rust."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Optional


@dataclass
class StragglerConfig:
    k: float = 3.0
    quorum: float = 0.75
    max_sidelines: int = 3
    history: int = 8
    min_deadline: int = 1

    def to_dict(self) -> dict:
        return {
            "k": self.k,
            "quorum": self.quorum,
            "max_sidelines": self.max_sidelines,
            "history": self.history,
            "min_deadline": self.min_deadline,
        }


@dataclass
class Baseline:
    def to_json(self) -> str:
        return json.dumps({"kind": "baseline"})


@dataclass
class Straggler:
    config: Optional[StragglerConfig] = None  # defaults to StragglerConfig() in __post_init__

    def __post_init__(self):
        if self.config is None:
            self.config = StragglerConfig()

    def to_json(self) -> str:
        return json.dumps({"kind": "straggler", "config": self.config.to_dict()})
