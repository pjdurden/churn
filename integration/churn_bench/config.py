from __future__ import annotations
from dataclasses import dataclass, field, asdict

@dataclass
class ModelConfig:
    kind: str = "mlp"          # "mlp" | "nanogpt"
    # mlp:
    in_dim: int = 64
    hidden: int = 128
    out_dim: int = 8
    # nanogpt:
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    block_size: int = 256
    vocab_size: int = 0   # filled from data
    def __post_init__(self):
        if self.kind not in ("mlp", "nanogpt"):
            raise ValueError(f"unknown model kind {self.kind}")

@dataclass
class StragglerConfig:
    quorum: float = 0.6
    k: float = 2.0
    min_deadline: float = 0.0
    sideline_evict_after: int = 2
    def __post_init__(self):
        if not 0.0 < self.quorum <= 1.0:
            raise ValueError("quorum must be in (0, 1]")

@dataclass
class BackendConfig:
    name: str = "gloo_single_node"
    port: int = 29500
    hard_cap: float = 30.0

@dataclass
class RunConfig:
    world_size: int = 4
    slow_rank: int = -1            # -1 => last rank, resolved in __post_init__
    slow_factor: float = 10.0
    H: int = 8                     # inner steps per outer step
    lr: float = 3e-4
    outer_lr: float = 0.7          # DiLoCo outer optimizer lr
    outer_momentum: float = 0.9    # Nesterov; 0.0 => plain averaging
    outer_steps: int = 50
    target_loss: float = 0.0       # 0 => run all outer_steps, no early target
    batch: int = 32
    seed: int = 42
    model: ModelConfig = field(default_factory=ModelConfig)
    straggler: StragglerConfig = field(default_factory=StragglerConfig)
    backend: BackendConfig = field(default_factory=BackendConfig)
    def __post_init__(self):
        if self.slow_rank < 0:
            self.slow_rank = self.world_size - 1
    def to_dict(self): return asdict(self)
    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d["model"] = ModelConfig(**d.get("model", {}))
        d["straggler"] = StragglerConfig(**d.get("straggler", {}))
        d["backend"] = BackendConfig(**d.get("backend", {}))
        return cls(**d)
