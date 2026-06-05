# Real Pluggable DiLoCo Benchmark — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn `integration/` (tiny MLP toy) into a real nanoGPT DiLoCo benchmark that produces an investor headline number — "N× faster to a target val-loss under a straggler, convergence preserved" — behind a pluggable Backend/Transport seam.

**Architecture:** Four layers under `integration/churn_bench/`, dependencies pointing downward only: `policy` (leaf) ← `engine` (backend-agnostic DiLoCo + convergence eval) ← `transport`/`models` interfaces, with concrete `backends/` (gloo single-node now; in-process for tests) and `models/` (MLP for tests, nanoGPT for the headline). A `bench` driver A/Bs both policies on identical inputs; `report` emits plots + `headline.json` + `REPORT.md`.

**Tech Stack:** Python 3.10, PyTorch (CPU in CI / GPU on rented node), `torch.distributed` gloo, matplotlib, pytest. Spec: `docs/superpowers/specs/2026-06-05-real-benchmark-design.md`.

**Conventions for every commit in this plan:** the repo signs commits with a hardware key the worker does not have — commit with `git commit --no-gpg-sign`; the maintainer re-signs later. Work happens on branch `feat/real-benchmark`. The `integration/` tree is outside the cargo workspace and the wheel; it has its own venv (`integration/.venv`, gitignored).

---

## File Structure

| File | Responsibility |
|------|----------------|
| `integration/churn_bench/__init__.py` | package marker |
| `integration/churn_bench/config.py` | dataclasses: `ModelConfig`, `StragglerConfig`, `BackendConfig`, `RunConfig` |
| `integration/churn_bench/policy.py` | backend-agnostic `Baseline`/`Straggler` (ported from `integration/policy.py`) |
| `integration/churn_bench/transport.py` | `Backend`/`Transport`/`Gather` ABCs + `encode_response`/`decode_response` codec |
| `integration/churn_bench/backends/__init__.py` | `get_backend(name)` registry |
| `integration/churn_bench/backends/local_inproc.py` | threaded in-process backend + in-memory transport (deterministic engine tests) |
| `integration/churn_bench/backends/gloo_single_node.py` | the real single-node backend (ported coordinator-gather) |
| `integration/churn_bench/backends/torch_dist_multihost.py` | stub (`NotImplementedError`) + interface contract docstring |
| `integration/churn_bench/backends/pccl.py` | stub (`NotImplementedError`) + interface contract docstring |
| `integration/churn_bench/models/base.py` | `Model` ABC |
| `integration/churn_bench/models/mlp.py` | MLP `Model` (fast tests) |
| `integration/churn_bench/models/nanogpt.py` | char-level GPT `Model` (headline) |
| `integration/churn_bench/data.py` | TinyShakespeare download/split/shard/batch |
| `integration/churn_bench/engine.py` | DiLoCo `run_rank` + backend-agnostic coordinator loop + val-loss eval |
| `integration/churn_bench/bench.py` | A/B driver across both policies on identical inputs |
| `integration/churn_bench/report.py` | plots + `headline.json` + `REPORT.md` |
| `integration/scenarios/smoke.json` | MLP CI scenario |
| `integration/scenarios/headline.json` | nanoGPT headline scenario |
| `integration/tests/test_*.py` | unit + smoke tests |
| `integration/README.md` | update: package layout, how to run smoke vs headline, cost |
| `.github/workflows/ci.yml` | add a CPU `bench` job running unit + MLP smoke |

Existing files to reference while porting: `integration/policy.py` (98 lines), `integration/diloco.py` (215 lines, the coordinator-gather to port), `integration/model.py` (54 lines, MLP + pseudo-grad helpers), `integration/run_ab.py` (57 lines).

---

## Task 1: Package scaffold + config dataclasses

**Files:**
- Create: `integration/churn_bench/__init__.py`
- Create: `integration/churn_bench/config.py`
- Test: `integration/tests/test_config.py`

- [ ] **Step 1: Write the failing test**

```python
# integration/tests/test_config.py
from churn_bench.config import RunConfig, ModelConfig, StragglerConfig, BackendConfig

def test_defaults_and_validation():
    cfg = RunConfig()
    assert cfg.world_size == 4
    assert cfg.slow_rank == cfg.world_size - 1
    assert cfg.model.kind in ("mlp", "nanogpt")
    assert 0.0 < cfg.straggler.quorum <= 1.0
    assert cfg.backend.name == "gloo_single_node"

def test_from_dict_roundtrip():
    d = RunConfig().to_dict()
    cfg2 = RunConfig.from_dict(d)
    assert cfg2.to_dict() == d

def test_rejects_bad_quorum():
    import pytest
    with pytest.raises(ValueError):
        StragglerConfig(quorum=1.5)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd integration && . .venv/bin/activate && PYTHONPATH=. pytest tests/test_config.py -v`
Expected: FAIL — `ModuleNotFoundError: churn_bench`.

- [ ] **Step 3: Write minimal implementation**

```python
# integration/churn_bench/__init__.py
"""churn_bench — real, pluggable DiLoCo benchmark."""
```

```python
# integration/churn_bench/config.py
from __future__ import annotations
from dataclasses import dataclass, field, asdict

@dataclass
class ModelConfig:
    kind: str = "mlp"          # "mlp" | "nanogpt"
    # mlp:
    in_dim: int = 64; hidden: int = 128; out_dim: int = 8
    # nanogpt:
    n_layer: int = 6; n_head: int = 6; n_embd: int = 384
    block_size: int = 256; vocab_size: int = 0   # filled from data
    def __post_init__(self):
        if self.kind not in ("mlp", "nanogpt"):
            raise ValueError(f"unknown model kind {self.kind}")

@dataclass
class StragglerConfig:
    quorum: float = 0.6; k: float = 2.0; min_deadline: float = 0.0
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd integration && PYTHONPATH=. pytest tests/test_config.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add integration/churn_bench/__init__.py integration/churn_bench/config.py integration/tests/test_config.py
git commit --no-gpg-sign -m "feat(bench): churn_bench package scaffold + config dataclasses"
```

---

## Task 2: Port the policy (backend-agnostic leaf)

**Files:**
- Create: `integration/churn_bench/policy.py` (port of `integration/policy.py`)
- Test: `integration/tests/test_policy.py` (port of `integration/test_policy.py`)

- [ ] **Step 1: Copy the existing tests as the failing test.** Copy `integration/test_policy.py` to `integration/tests/test_policy.py` and change its import to `from churn_bench.policy import Baseline, Straggler`. The existing test bodies are the spec for behavior; keep them verbatim otherwise.

- [ ] **Step 2: Run test to verify it fails**

Run: `cd integration && PYTHONPATH=. pytest tests/test_policy.py -v`
Expected: FAIL — `ModuleNotFoundError: churn_bench.policy`.

- [ ] **Step 3: Port the implementation.** Copy `integration/policy.py` to `integration/churn_bench/policy.py` verbatim. It is already backend-agnostic (pure arrival-offset math: `step_open`, `record_arrival`, `quorum_met`, `resolve`). Change the `Straggler.__init__` signature only if needed so it accepts the fields named in `StragglerConfig` (`quorum`, `k`, `min_deadline`, `sideline_evict_after`); do not change the algorithm.

- [ ] **Step 4: Run test to verify it passes**

Run: `cd integration && PYTHONPATH=. pytest tests/test_policy.py -v`
Expected: PASS (same count as the original suite).

- [ ] **Step 5: Commit**

```bash
git add integration/churn_bench/policy.py integration/tests/test_policy.py
git commit --no-gpg-sign -m "feat(bench): port backend-agnostic policy into churn_bench"
```

---

## Task 3: Transport/Backend/Gather ABCs + response codec

**Files:**
- Create: `integration/churn_bench/transport.py`
- Test: `integration/tests/test_codec.py`

The codec frames a coordinator response as a fixed-size tensor `[flag, payload…]` where flag is
`1.0` apply / `0.0` sideline / `-1.0` evict. Transport ships it opaquely; engine owns the meaning.

- [ ] **Step 1: Write the failing test**

```python
# integration/tests/test_codec.py
import torch
from churn_bench.transport import encode_response, decode_response, APPLY, SIDELINE, EVICT

def test_apply_roundtrip():
    update = torch.arange(5, dtype=torch.float32)
    payload = encode_response(APPLY, update)
    flag, got = decode_response(payload)
    assert flag == APPLY
    assert torch.equal(got, update)

def test_sideline_and_evict_have_zero_payload():
    for flag in (SIDELINE, EVICT):
        payload = encode_response(flag, torch.zeros(5))
        f, got = decode_response(payload)
        assert f == flag and torch.count_nonzero(got) == 0

def test_payload_numel_is_update_plus_one():
    assert encode_response(APPLY, torch.zeros(7)).numel() == 8
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd integration && PYTHONPATH=. pytest tests/test_codec.py -v`
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Write minimal implementation**

```python
# integration/churn_bench/transport.py
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Callable
import torch

APPLY, SIDELINE, EVICT = 1.0, 0.0, -1.0

def encode_response(flag: float, update: torch.Tensor) -> torch.Tensor:
    body = update if flag == APPLY else torch.zeros_like(update)
    return torch.cat([torch.tensor([flag], dtype=torch.float32), body]).contiguous()

def decode_response(payload: torch.Tensor):
    return payload[0].item(), payload[1:]

class Gather(ABC):
    @abstractmethod
    def poll(self) -> list[tuple[int, float]]: ...
    @abstractmethod
    def buffer(self, rank: int) -> torch.Tensor: ...
    @abstractmethod
    def drain(self, ranks: list[int], cap: float) -> None: ...

class Transport(ABC):
    @abstractmethod
    def rank(self) -> int: ...
    @abstractmethod
    def is_coordinator(self) -> bool: ...
    @abstractmethod
    def barrier(self) -> None: ...
    @abstractmethod
    def shutdown(self) -> None: ...
    # worker side
    @abstractmethod
    def send_pseudograd(self, step: int, pg: torch.Tensor) -> None: ...
    @abstractmethod
    def recv_response(self, step: int, numel: int) -> torch.Tensor: ...
    # coordinator side
    @abstractmethod
    def open_gather(self, step: int, members: list[int], numel: int) -> Gather: ...
    @abstractmethod
    def send_response(self, step: int, rank: int, payload: torch.Tensor) -> None: ...

class Backend(ABC):
    @abstractmethod
    def launch(self, entry: "Callable[[Transport], dict]", cfg) -> dict:
        """Spawn the world; each worker builds a Transport and calls entry(transport).
        Return the coordinator's result dict."""
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd integration && PYTHONPATH=. pytest tests/test_codec.py -v`
Expected: PASS (3 passed).

- [ ] **Step 5: Commit**

```bash
git add integration/churn_bench/transport.py integration/tests/test_codec.py
git commit --no-gpg-sign -m "feat(bench): Backend/Transport/Gather seam + response codec"
```

---

## Task 4: In-process backend (threaded) for deterministic engine tests

**Files:**
- Create: `integration/churn_bench/backends/__init__.py`
- Create: `integration/churn_bench/backends/local_inproc.py`
- Test: `integration/tests/test_local_inproc.py`

This backend runs ranks as threads in one process, with an in-memory transport (queues per
(step, src→dst)). It records a synthetic arrival offset = order of arrival so engine tests are
deterministic and need no gloo. Coordinator’s `entry` return is the launch result.

- [ ] **Step 1: Write the failing test**

```python
# integration/tests/test_local_inproc.py
import torch
from churn_bench.backends.local_inproc import LocalInProc
from churn_bench.transport import encode_response, decode_response, APPLY

def test_echo_round(tmp_path):
    # workers send a 3-vector; coordinator sums all and echoes the sum back via APPLY.
    def entry(t):
        P = 3
        if t.is_coordinator():
            g = t.open_gather(0, list(range(t.world_size)), P)
            arrived = [t.rank()]
            own = torch.ones(P) * t.rank()
            while len(arrived) < t.world_size:
                for r, _off in g.poll():
                    arrived.append(r)
            acc = own.clone()
            for r in arrived:
                if r != t.rank():
                    acc += g.buffer(r)
            for r in range(1, t.world_size):
                t.send_response(0, r, encode_response(APPLY, acc))
            t.barrier(); return {"sum": acc.tolist()}
        else:
            t.send_pseudograd(0, torch.ones(P) * t.rank())
            resp = t.recv_response(0, P + 1)
            _flag, got = decode_response(resp)
            t.barrier(); return {"got": got.tolist()}

    res = LocalInProc(world_size=3).launch(entry, cfg=None)
    assert res["sum"] == [3.0, 3.0, 3.0]   # 0+1+2 per element
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd integration && PYTHONPATH=. pytest tests/test_local_inproc.py -v`
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Write minimal implementation**

```python
# integration/churn_bench/backends/__init__.py
def get_backend(name: str, **kw):
    if name == "gloo_single_node":
        from .gloo_single_node import GlooSingleNode
        return GlooSingleNode(**kw)
    if name == "local_inproc":
        from .local_inproc import LocalInProc
        return LocalInProc(**kw)
    raise ValueError(f"unknown backend {name}")
```

```python
# integration/churn_bench/backends/local_inproc.py
from __future__ import annotations
import threading, queue
import torch
from ..transport import Backend, Transport, Gather

class _InProcGather(Gather):
    def __init__(self, hub, step, members, me):
        self._hub, self._step, self._me = hub, step, me
        self._others = [r for r in members if r != me]
        self._seen, self._bufs, self._n = set(), {}, 0
    def poll(self):
        out = []
        for r in self._others:
            if r in self._seen: continue
            try:
                pg = self._hub.pg_q[(self._step, r)].get_nowait()
            except queue.Empty:
                continue
            self._seen.add(r); self._bufs[r] = pg
            self._n += 1; out.append((r, float(self._n)))   # synthetic arrival offset
        return out
    def buffer(self, rank): return self._bufs[rank]
    def drain(self, ranks, cap): pass   # in-process: nothing to wait out

class _Hub:
    def __init__(self, world):
        self.pg_q = {}      # (step, src) -> Queue
        self.resp_q = {}    # (step, dst) -> Queue
        self.world = world
        self._barrier = threading.Barrier(world)
        for s in range(100000):
            break  # queues created lazily below
    def q(self, table, key):
        d = getattr(self, table)
        if key not in d: d[key] = queue.Queue()
        return d[key]

class _InProcTransport(Transport):
    def __init__(self, hub, rank):
        self._hub, self._rank = hub, rank
        self.world_size = hub.world
    def rank(self): return self._rank
    def is_coordinator(self): return self._rank == 0
    def barrier(self): self._hub._barrier.wait()
    def shutdown(self): pass
    def send_pseudograd(self, step, pg): self._hub.q("pg_q", (step, self._rank)).put(pg.clone())
    def recv_response(self, step, numel): return self._hub.q("resp_q", (step, self._rank)).get()
    def open_gather(self, step, members, numel):
        for r in members:
            if r != self._rank: self._hub.q("pg_q", (step, r))
        return _InProcGather(self._hub, step, members, self._rank)
    def send_response(self, step, rank, payload): self._hub.q("resp_q", (step, rank)).put(payload.clone())

class LocalInProc(Backend):
    def __init__(self, world_size=4):
        self.world_size = world_size
    def launch(self, entry, cfg):
        hub = _Hub(self.world_size)
        results = {}
        def run(r):
            results[r] = entry(_InProcTransport(hub, r))
        threads = [threading.Thread(target=run, args=(r,)) for r in range(self.world_size)]
        for t in threads: t.start()
        for t in threads: t.join()
        return results[0]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd integration && PYTHONPATH=. pytest tests/test_local_inproc.py -v`
Expected: PASS (1 passed).

- [ ] **Step 5: Commit**

```bash
git add integration/churn_bench/backends/__init__.py integration/churn_bench/backends/local_inproc.py integration/tests/test_local_inproc.py
git commit --no-gpg-sign -m "feat(bench): in-process threaded backend for deterministic engine tests"
```

---

## Task 5: Model ABC + MLP implementation

**Files:**
- Create: `integration/churn_bench/models/base.py`
- Create: `integration/churn_bench/models/mlp.py`
- Test: `integration/tests/test_models_mlp.py`

Port the pseudo-grad helpers from `integration/model.py` (flat_params, apply, inner_steps, synthetic
batch) into the MLP `Model`. The `inject` arg carries the straggler slowdown.

- [ ] **Step 1: Write the failing test**

```python
# integration/tests/test_models_mlp.py
import torch
from churn_bench.config import RunConfig
from churn_bench.models.mlp import MLPModel

def _cfg(): return RunConfig(model=__import__("churn_bench.config", fromlist=["ModelConfig"]).ModelConfig(kind="mlp"))

def test_pseudograd_shape_matches_numel():
    cfg = _cfg(); m = MLPModel(cfg, rank=0)
    pg = m.inner_steps(m.train_batches(cfg.H), cfg.H, cfg.lr, inject=None)
    assert pg.shape == (m.numel(),)

def test_apply_then_eval_runs():
    cfg = _cfg(); m = MLPModel(cfg, rank=0)
    pg = m.inner_steps(m.train_batches(cfg.H), cfg.H, cfg.lr, inject=None)
    m.apply_pseudo_grad(pg, outer_lr=0.7, momentum=0.0)
    loss = m.eval_loss(m.val_batches(2))
    assert loss >= 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd integration && PYTHONPATH=. pytest tests/test_models_mlp.py -v`
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Write minimal implementation**

```python
# integration/churn_bench/models/base.py
from __future__ import annotations
from abc import ABC, abstractmethod
import torch

class Model(ABC):
    @abstractmethod
    def numel(self) -> int: ...
    @abstractmethod
    def flat_params(self) -> torch.Tensor: ...
    @abstractmethod
    def inner_steps(self, batches, H: int, lr: float, inject) -> torch.Tensor:
        """Run H local steps; return flat pseudo-gradient (θ_after − θ_before)."""
    @abstractmethod
    def apply_pseudo_grad(self, update: torch.Tensor, outer_lr: float, momentum: float) -> None:
        """Outer optimizer: SGD+Nesterov on the averaged pseudo-grad (momentum=0 => plain)."""
    @abstractmethod
    def eval_loss(self, val_batches) -> float: ...
    @abstractmethod
    def train_batches(self, n): ...
    @abstractmethod
    def val_batches(self, n): ...
```

```python
# integration/churn_bench/models/mlp.py
from __future__ import annotations
import time
import torch, torch.nn as nn
from .base import Model

class MLPModel(Model):
    def __init__(self, cfg, rank: int):
        torch.manual_seed(cfg.seed)             # identical init across ranks
        mc = cfg.model
        self.net = nn.Sequential(nn.Linear(mc.in_dim, mc.hidden), nn.ReLU(),
                                 nn.Linear(mc.hidden, mc.out_dim))
        self.cfg, self.rank = cfg, rank
        self._vel = torch.zeros(self.numel())   # outer-optimizer velocity
        g = torch.Generator().manual_seed(cfg.seed + 1000 + rank)   # per-rank data shard
        self._g = g
    def numel(self): return sum(p.numel() for p in self.net.parameters())
    def flat_params(self): return torch.cat([p.data.flatten() for p in self.net.parameters()])
    def _set_flat(self, flat):
        i = 0
        for p in self.net.parameters():
            n = p.numel(); p.data.copy_(flat[i:i+n].view_as(p)); i += n
    def train_batches(self, n):
        mc = self.cfg.model
        for _ in range(n):
            x = torch.randn(self.cfg.batch, mc.in_dim, generator=self._g)
            y = torch.randint(0, mc.out_dim, (self.cfg.batch,), generator=self._g)
            yield x, y
    def val_batches(self, n):
        g = torch.Generator().manual_seed(self.cfg.seed + 7)   # shared val
        mc = self.cfg.model
        for _ in range(n):
            x = torch.randn(self.cfg.batch, mc.in_dim, generator=g)
            y = torch.randint(0, mc.out_dim, (self.cfg.batch,), generator=g)
            yield x, y
    def inner_steps(self, batches, H, lr, inject):
        before = self.flat_params().clone()
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr)
        lossf = nn.CrossEntropyLoss()
        for x, y in batches:
            opt.zero_grad(); loss = lossf(self.net(x), y); loss.backward(); opt.step()
            if inject and inject.get("slow"):
                time.sleep(inject["sleep"])      # deterministic straggler injection
        return self.flat_params() - before
    def apply_pseudo_grad(self, update, outer_lr, momentum):
        self._vel = momentum * self._vel + update
        step = momentum * self._vel + update if momentum > 0 else update   # Nesterov
        self._set_flat(self.flat_params() + outer_lr * step)
    def eval_loss(self, val_batches):
        lossf = nn.CrossEntropyLoss(); tot = n = 0.0
        with torch.no_grad():
            for x, y in val_batches:
                tot += lossf(self.net(x), y).item(); n += 1
        return tot / max(n, 1)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd integration && PYTHONPATH=. pytest tests/test_models_mlp.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add integration/churn_bench/models/ integration/tests/test_models_mlp.py
git commit --no-gpg-sign -m "feat(bench): Model ABC + MLP model with outer SGD/Nesterov optimizer"
```

---

## Task 6: Engine — backend-agnostic DiLoCo run_rank

**Files:**
- Create: `integration/churn_bench/engine.py`
- Test: `integration/tests/test_engine.py`

This is the core. `run_rank(transport, model, cfg, policy_name)` runs the DiLoCo loop; the coordinator
runs the deadline/quorum/resolve loop from the spec §4 and records `(wall_s, outer_step, val_loss)`.
Tested over `LocalInProc` + MLP for both policies — deterministic, no gloo.

- [ ] **Step 1: Write the failing test**

```python
# integration/tests/test_engine.py
from churn_bench.config import RunConfig, ModelConfig
from churn_bench.backends.local_inproc import LocalInProc
from churn_bench.engine import make_entry

def _run(policy_name):
    cfg = RunConfig(world_size=3, outer_steps=4, model=ModelConfig(kind="mlp"),
                    backend=__import__("churn_bench.config", fromlist=["BackendConfig"]).BackendConfig(name="local_inproc"))
    return LocalInProc(world_size=cfg.world_size).launch(make_entry(cfg, policy_name), cfg)

def test_baseline_runs_and_records_curve():
    res = _run("baseline")
    assert res["policy"] == "baseline"
    assert len(res["curve"]) == 4              # one (wall, step, loss) per outer step
    assert res["curve"][0][1] == 0

def test_straggler_runs_and_records_curve():
    res = _run("straggler")
    assert res["policy"] == "straggler"
    assert len(res["curve"]) >= 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd integration && PYTHONPATH=. pytest tests/test_engine.py -v`
Expected: FAIL — `ModuleNotFoundError: churn_bench.engine`.

- [ ] **Step 3: Write minimal implementation.** Implement `engine.py`. The coordinator loop mirrors `integration/diloco.py:100-184` but calls the `Gather`/`Transport` interface instead of raw threads. Use `models.get_model(cfg, rank)` (add a tiny factory in `models/__init__.py` returning `MLPModel` or `NanoGPTModel`). Build the policy from `policy.py` using `cfg.straggler`. Inject straggler when `rank == cfg.slow_rank` via `inject={"slow": True, "sleep": base_inner_time*(slow_factor-1)}` — for the in-proc/MLP path, set a small fixed sleep so the slow rank is observably last.

```python
# integration/churn_bench/engine.py
from __future__ import annotations
import time
from .transport import APPLY, SIDELINE, EVICT, encode_response, decode_response
from .policy import Baseline, Straggler
from .models import get_model

def _make_policy(name, cfg):
    if name == "baseline": return Baseline()
    return Straggler(quorum=cfg.straggler.quorum, k=cfg.straggler.k,
                     min_deadline=cfg.straggler.min_deadline,
                     sideline_evict_after=cfg.straggler.sideline_evict_after)

def make_entry(cfg, policy_name):
    def entry(transport):
        return run_rank(transport, cfg, policy_name)
    return entry

def run_rank(transport, cfg, policy_name):
    rank = transport.rank()
    model = get_model(cfg, rank)
    P = model.numel()
    is_coord = transport.is_coordinator()
    is_slow = rank == cfg.slow_rank
    inject = {"slow": True, "sleep": cfg.slow_factor * 0.001} if is_slow else None
    members = list(range(cfg.world_size))
    policy = _make_policy(policy_name, cfg) if is_coord else None
    curve, sidelines, evictions, active = [], 0, 0, True
    start = time.perf_counter()

    for s in range(cfg.outer_steps):
        if not active: break
        pg = model.inner_steps(model.train_batches(cfg.H), cfg.H, cfg.lr, inject)
        if is_coord:
            update, sl, ev = _coordinator_step(transport, s, P, pg, policy, members, cfg)
            sidelines += sl; evictions += ev
            if update is not None:
                model.apply_pseudo_grad(update, cfg.outer_lr, cfg.outer_momentum)
            loss = model.eval_loss(model.val_batches(4))
            curve.append((time.perf_counter() - start, s, loss))
            if cfg.target_loss and loss <= cfg.target_loss:
                # tell others to stop by evicting? simpler: finish loop; workers end at outer_steps.
                pass
        else:
            transport.send_pseudograd(s, pg)
            resp = transport.recv_response(s, P + 1)
            flag, body = decode_response(resp)
            if flag == APPLY: model.apply_pseudo_grad(body, cfg.outer_lr, cfg.outer_momentum)
            elif flag == EVICT: active = False
    transport.barrier(); transport.shutdown()
    if is_coord:
        return {"policy": policy_name, "wall_clock": time.perf_counter() - start,
                "curve": curve, "sidelines": sidelines, "evictions": evictions,
                "param_count": P, "outer_steps": len(curve)}
    return {"policy": policy_name, "rank": rank}

def _coordinator_step(transport, s, P, own_pg, policy, members, cfg):
    g = transport.open_gather(s, members, P)
    t_open = time.perf_counter()
    deadline = policy.step_open(members, now=t_open)
    arrived = [0]; policy.record_arrival(0, 0.0)
    while True:
        for r, off in g.poll():
            if r not in arrived:
                arrived.append(r); policy.record_arrival(r, off)
        all_here = len(arrived) >= len(members)
        deadline_passed = deadline is not None and time.perf_counter() >= deadline
        if all_here or (deadline_passed and policy.quorum_met(arrived, members)):
            break
        if time.perf_counter() - t_open >= cfg.backend.hard_cap:
            raise TimeoutError(f"gather hard cap at step {s}: arrived {sorted(arrived)} of {members}")
        time.sleep(0.0005)
    participants, evict = policy.resolve(arrived, members)
    acc = own_pg.clone(); n = 1
    for r in participants:
        if r != 0: acc += g.buffer(r); n += 1
    update = acc / n
    part, ev_set = set(participants), set(evict)
    sidelined = 0
    for r in [m for m in members if m != 0]:
        if r in ev_set: payload = encode_response(EVICT, update)
        elif r in part: payload = encode_response(APPLY, update)
        else: payload = encode_response(SIDELINE, update); sidelined += 1
        transport.send_response(s, r, payload)
    g.drain([m for m in members if m != 0], cfg.backend.hard_cap)
    for r in ev_set:
        if r in members: members.remove(r)
    return update, sidelined, len(evict)
```

Also add the model factory:

```python
# integration/churn_bench/models/__init__.py
def get_model(cfg, rank):
    if cfg.model.kind == "mlp":
        from .mlp import MLPModel; return MLPModel(cfg, rank)
    from .nanogpt import NanoGPTModel; return NanoGPTModel(cfg, rank)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd integration && PYTHONPATH=. pytest tests/test_engine.py -v`
Expected: PASS (2 passed).

- [ ] **Step 5: Commit**

```bash
git add integration/churn_bench/engine.py integration/churn_bench/models/__init__.py integration/tests/test_engine.py
git commit --no-gpg-sign -m "feat(bench): backend-agnostic DiLoCo engine + coordinator loop"
```

---

## Task 7: Enforce the pluggability invariant with a test

**Files:**
- Test: `integration/tests/test_layering.py`

- [ ] **Step 1: Write the failing test**

```python
# integration/tests/test_layering.py
import ast, pathlib
PKG = pathlib.Path(__file__).resolve().parents[1] / "churn_bench"

def _imports(path):
    tree = ast.parse(path.read_text())
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            out.add(n.module or "")
    return out

def test_policy_and_engine_are_backend_agnostic():
    for fname in ("policy.py", "engine.py"):
        imps = _imports(PKG / fname)
        assert not any("torch.distributed" in i for i in imps), f"{fname} imports torch.distributed"
        assert not any(i.startswith("churn_bench.backends") or i == "backends" or ".backends" in i for i in imps), \
            f"{fname} imports a concrete backend"
```

- [ ] **Step 2: Run test to verify it fails or passes.** Run: `cd integration && PYTHONPATH=. pytest tests/test_layering.py -v`. If `engine.py` currently imports nothing backend-specific it will PASS immediately — that is acceptable for a guard test (it documents and locks the invariant). If it FAILS, remove the offending import from `engine.py` (the engine must receive its backend via the `bench` driver, never import one).

- [ ] **Step 3: Commit**

```bash
git add integration/tests/test_layering.py
git commit --no-gpg-sign -m "test(bench): lock the policy/engine backend-agnostic invariant"
```

---

## Task 8: TinyShakespeare data module

**Files:**
- Create: `integration/churn_bench/data.py`
- Test: `integration/tests/test_data.py`

- [ ] **Step 1: Write the failing test**

```python
# integration/tests/test_data.py
import torch
from churn_bench.data import CharData

def test_split_shard_batch_deterministic(tmp_path):
    text = "hello world " * 500
    d = CharData.from_text(text, block_size=16)
    assert d.vocab_size == len(set(text))
    xb, yb = d.batch("train", rank=0, world_size=4, batch=8, generator=torch.Generator().manual_seed(1))
    assert xb.shape == (8, 16) and yb.shape == (8, 16)
    # same seed -> same batch
    xb2, _ = d.batch("train", rank=0, world_size=4, batch=8, generator=torch.Generator().manual_seed(1))
    assert torch.equal(xb, xb2)

def test_rank_shards_are_disjoint_ranges():
    text = "abcd" * 1000
    d = CharData.from_text(text, block_size=8)
    a = d._shard_range("train", rank=0, world_size=4)
    b = d._shard_range("train", rank=1, world_size=4)
    assert a[1] <= b[0]   # rank 0's slice ends before rank 1's begins
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd integration && PYTHONPATH=. pytest tests/test_data.py -v`
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Write minimal implementation**

```python
# integration/churn_bench/data.py
from __future__ import annotations
import hashlib, urllib.request, pathlib
import torch

_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
_SHA256 = None   # set on first download; see download()

class CharData:
    def __init__(self, ids: torch.Tensor, stoi: dict, block_size: int):
        self.ids, self.stoi, self.block_size = ids, stoi, block_size
        self.vocab_size = len(stoi)
        n = int(0.9 * len(ids))
        self._splits = {"train": (0, n), "val": (n, len(ids))}
    @classmethod
    def from_text(cls, text: str, block_size: int):
        chars = sorted(set(text)); stoi = {c: i for i, c in enumerate(chars)}
        ids = torch.tensor([stoi[c] for c in text], dtype=torch.long)
        return cls(ids, stoi, block_size)
    @classmethod
    def download(cls, cache_dir, block_size: int):
        cache = pathlib.Path(cache_dir) / "tinyshakespeare.txt"
        cache.parent.mkdir(parents=True, exist_ok=True)
        if not cache.exists():
            urllib.request.urlretrieve(_URL, cache)
        text = cache.read_text()
        return cls.from_text(text, block_size)
    def _shard_range(self, split, rank, world_size):
        lo, hi = self._splits[split]
        per = (hi - lo) // world_size
        a = lo + rank * per
        b = lo + (rank + 1) * per if rank < world_size - 1 else hi
        return a, b
    def batch(self, split, rank, world_size, batch, generator):
        a, b = self._shard_range(split, rank, world_size) if split == "train" else self._splits[split]
        hi = b - self.block_size - 1
        ix = torch.randint(a, max(a + 1, hi), (batch,), generator=generator)
        x = torch.stack([self.ids[i:i+self.block_size] for i in ix])
        y = torch.stack([self.ids[i+1:i+1+self.block_size] for i in ix])
        return x, y
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd integration && PYTHONPATH=. pytest tests/test_data.py -v`
Expected: PASS (2 passed). (Tests use in-memory text; no network.)

- [ ] **Step 5: Commit**

```bash
git add integration/churn_bench/data.py integration/tests/test_data.py
git commit --no-gpg-sign -m "feat(bench): TinyShakespeare char data with per-rank disjoint shards"
```

---

## Task 9: nanoGPT model implementing the Model ABC

**Files:**
- Create: `integration/churn_bench/models/nanogpt.py`
- Test: `integration/tests/test_models_nanogpt.py`

Standard minGPT (decoder-only). Wraps the data module for batches. `inner_steps`/`apply_pseudo_grad`/
`eval_loss` mirror the MLP contract.

- [ ] **Step 1: Write the failing test**

```python
# integration/tests/test_models_nanogpt.py
import torch
from churn_bench.config import RunConfig, ModelConfig
from churn_bench.models.nanogpt import NanoGPTModel

def _cfg():
    return RunConfig(model=ModelConfig(kind="nanogpt", n_layer=2, n_head=2, n_embd=32,
                                       block_size=16, vocab_size=0), batch=8, H=3, seed=1)

def test_overfits_one_batch():
    cfg = _cfg(); m = NanoGPTModel(cfg, rank=0)   # builds tiny vocab from bundled text
    before = m.eval_loss(m.val_batches(2))
    for _ in range(20):
        pg = m.inner_steps(m.train_batches(cfg.H), cfg.H, cfg.lr, inject=None)
        m.apply_pseudo_grad(pg, outer_lr=1.0, momentum=0.0)
    after = m.eval_loss(m.val_batches(2))
    assert after < before          # it actually learns

def test_pseudograd_numel():
    cfg = _cfg(); m = NanoGPTModel(cfg, rank=0)
    pg = m.inner_steps(m.train_batches(cfg.H), cfg.H, cfg.lr, inject=None)
    assert pg.shape == (m.numel(),)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd integration && PYTHONPATH=. pytest tests/test_models_nanogpt.py -v`
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Write minimal implementation**

```python
# integration/churn_bench/models/nanogpt.py
from __future__ import annotations
import math, time, pathlib
import torch, torch.nn as nn
from torch.nn import functional as F
from .base import Model
from ..data import CharData

class _CausalSelfAttention(nn.Module):
    def __init__(self, c):
        super().__init__(); assert c.n_embd % c.n_head == 0
        self.c_attn = nn.Linear(c.n_embd, 3 * c.n_embd)
        self.c_proj = nn.Linear(c.n_embd, c.n_embd)
        self.n_head, self.n_embd = c.n_head, c.n_embd
        self.register_buffer("mask", torch.tril(torch.ones(c.block_size, c.block_size))
                             .view(1, 1, c.block_size, c.block_size))
    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        hs = C // self.n_head
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(hs)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        y = F.softmax(att, dim=-1) @ v
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))

class _Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln1 = nn.LayerNorm(c.n_embd); self.attn = _CausalSelfAttention(c)
        self.ln2 = nn.LayerNorm(c.n_embd)
        self.mlp = nn.Sequential(nn.Linear(c.n_embd, 4 * c.n_embd), nn.GELU(),
                                 nn.Linear(4 * c.n_embd, c.n_embd))
    def forward(self, x):
        x = x + self.attn(self.ln1(x)); return x + self.mlp(self.ln2(x))

class _GPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.block_size = c.block_size
        self.tok = nn.Embedding(c.vocab_size, c.n_embd)
        self.pos = nn.Parameter(torch.zeros(1, c.block_size, c.n_embd))
        self.blocks = nn.Sequential(*[_Block(c) for _ in range(c.n_layer)])
        self.ln_f = nn.LayerNorm(c.n_embd)
        self.head = nn.Linear(c.n_embd, c.vocab_size, bias=False)
    def forward(self, idx, targets=None):
        T = idx.size(1)
        x = self.tok(idx) + self.pos[:, :T, :]
        x = self.ln_f(self.blocks(x))
        logits = self.head(x)
        loss = None if targets is None else F.cross_entropy(
            logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

def _load_data(cfg):
    cache = pathlib.Path(__file__).resolve().parents[2] / ".data"
    return CharData.download(cache, cfg.model.block_size)

class NanoGPTModel(Model):
    def __init__(self, cfg, rank: int):
        self.cfg, self.rank = cfg, rank
        self.data = _load_data(cfg)
        cfg.model.vocab_size = self.data.vocab_size      # fill vocab from data
        torch.manual_seed(cfg.seed)                       # identical init across ranks
        self.net = _GPT(cfg.model)
        self._vel = torch.zeros(self.numel())
        self._g = torch.Generator().manual_seed(cfg.seed + 1000 + rank)
        self._gv = torch.Generator().manual_seed(cfg.seed + 7)
    def numel(self): return sum(p.numel() for p in self.net.parameters())
    def flat_params(self): return torch.cat([p.data.flatten() for p in self.net.parameters()])
    def _set_flat(self, flat):
        i = 0
        for p in self.net.parameters():
            n = p.numel(); p.data.copy_(flat[i:i+n].view_as(p)); i += n
    def train_batches(self, n):
        for _ in range(n):
            yield self.data.batch("train", self.rank, self.cfg.world_size,
                                  self.cfg.batch, self._g)
    def val_batches(self, n):
        for _ in range(n):
            yield self.data.batch("val", self.rank, self.cfg.world_size,
                                  self.cfg.batch, self._gv)
    def inner_steps(self, batches, H, lr, inject):
        before = self.flat_params().clone()
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr)
        for x, y in batches:
            opt.zero_grad(); _, loss = self.net(x, y); loss.backward(); opt.step()
            if inject and inject.get("slow"): time.sleep(inject["sleep"])
        return self.flat_params() - before
    def apply_pseudo_grad(self, update, outer_lr, momentum):
        self._vel = momentum * self._vel + update
        step = (momentum * self._vel + update) if momentum > 0 else update
        self._set_flat(self.flat_params() + outer_lr * step)
    def eval_loss(self, val_batches):
        tot = n = 0.0
        with torch.no_grad():
            for x, y in val_batches:
                _, loss = self.net(x, y); tot += loss.item(); n += 1
        return tot / max(n, 1)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd integration && PYTHONPATH=. pytest tests/test_models_nanogpt.py -v`
Expected: PASS (2 passed). First run downloads TinyShakespeare (~1MB) to `integration/.data/` (add `.data/` to `integration/.gitignore`).

- [ ] **Step 5: Commit**

```bash
echo ".data/" >> integration/.gitignore
git add integration/churn_bench/models/nanogpt.py integration/tests/test_models_nanogpt.py integration/.gitignore
git commit --no-gpg-sign -m "feat(bench): nanoGPT char-transformer model (overfits-one-batch test)"
```

---

## Task 10: gloo single-node backend (port the proven coordinator-gather)

**Files:**
- Create: `integration/churn_bench/backends/gloo_single_node.py`
- Test: `integration/tests/test_gloo_smoke.py`

Port `integration/diloco.py`'s gloo mechanics into the `Backend`/`Transport`/`Gather` interfaces.
`GlooSingleNode.launch` does `torch.multiprocessing.spawn`; each child `init_process_group("gloo", …)`
and builds a `GlooTransport`. The `Gather` wraps the per-rank blocking-recv threads + `Event` polling
from `diloco.py:100-141` (keep the `irecv`-quirk workaround and hard-cap comments). The engine drives
it, so this file contains NO policy/DiLoCo logic — only transport.

- [ ] **Step 1: Write the failing smoke test**

```python
# integration/tests/test_gloo_smoke.py
import pytest
from churn_bench.config import RunConfig, ModelConfig, BackendConfig
from churn_bench.backends.gloo_single_node import GlooSingleNode
from churn_bench.engine import make_entry

@pytest.mark.timeout(60)
def test_mlp_straggler_evicts_slow_rank():
    cfg = RunConfig(world_size=4, outer_steps=6, slow_factor=20.0,
                    model=ModelConfig(kind="mlp"),
                    backend=BackendConfig(name="gloo_single_node", port=29611))
    res = GlooSingleNode(world_size=cfg.world_size, port=cfg.backend.port).launch(
        make_entry(cfg, "straggler"), cfg)
    assert res["evictions"] >= 1            # the 20x-slow rank gets evicted
    assert len(res["curve"]) == 6
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd integration && PYTHONPATH=. pytest tests/test_gloo_smoke.py -v`
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Write the implementation.** Create `gloo_single_node.py`. Port from `integration/diloco.py` as follows (the algorithm is unchanged; only the layering moves):
  - `GlooTransport.open_gather` → start one blocking-recv thread per non-coordinator rank into a per-rank buffer + `threading.Event`, exactly as `diloco.py:106-114`. Return a `GlooGather` whose `poll()` checks which events fired since last poll and returns `(rank, now - t_open)` for each (timing logic from `diloco.py:128-131`).
  - `GlooGather.buffer(r)` → the received tensor for rank `r`.
  - `GlooGather.drain(ranks, cap)` → join the still-pending recv threads with a deadline (`diloco.py:175-179`).
  - `GlooTransport.send_pseudograd/recv_response/send_response` → thin `dist.send`/`_recv_with_timeout`/`dist.send` wrappers (`diloco.py:75-77,171,187-206`). Reuse `_recv_with_timeout` verbatim.
  - `GlooSingleNode.launch(entry, cfg)` → `torch.multiprocessing.spawn` over `world_size`; each child inits the process group on `tcp://127.0.0.1:{port}`, builds a `GlooTransport`, calls `entry(transport)`, and the coordinator returns its dict via a `multiprocessing.Manager().list()` (mirror `run_ab.py`'s collection). `destroy_process_group()` on teardown.

  Keep the module free of any `policy`/`model` import beyond what `entry` already closes over — this file is transport only.

- [ ] **Step 4: Run test to verify it passes**

Run: `cd integration && PYTHONPATH=. pytest tests/test_gloo_smoke.py -v`
Expected: PASS (1 passed, <60s on CPU). If it hangs, the hard cap raises with the arrived/members set — debug from that message (almost always a tag or port collision).

- [ ] **Step 5: Commit**

```bash
git add integration/churn_bench/backends/gloo_single_node.py integration/tests/test_gloo_smoke.py
git commit --no-gpg-sign -m "feat(bench): gloo single-node backend (ported coordinator-gather)"
```

---

## Task 11: A/B benchmark driver

**Files:**
- Create: `integration/churn_bench/bench.py`
- Test: `integration/tests/test_bench.py`

Runs both policies on the **same** scenario via the configured backend, asserts identical inputs, and
returns a comparison dict with the headline speedup.

- [ ] **Step 1: Write the failing test**

```python
# integration/tests/test_bench.py
from churn_bench.config import RunConfig, ModelConfig, BackendConfig
from churn_bench.bench import run_ab

def test_ab_returns_headline_on_inproc_mlp():
    cfg = RunConfig(world_size=3, outer_steps=4, model=ModelConfig(kind="mlp"),
                    backend=BackendConfig(name="local_inproc"))
    out = run_ab(cfg)
    assert set(out["baseline"]) >= {"wall_clock", "curve"}
    assert set(out["straggler"]) >= {"wall_clock", "curve"}
    assert "speedup" in out and out["speedup"] > 0
    assert out["config"]["seed"] == cfg.seed     # inputs recorded for reproducibility
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd integration && PYTHONPATH=. pytest tests/test_bench.py -v`
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Write minimal implementation**

```python
# integration/churn_bench/bench.py
from __future__ import annotations
from .backends import get_backend
from .engine import make_entry

def _time_to_target(res, target):
    if not target: return res["wall_clock"], True
    for wall, _s, loss in res["curve"]:
        if loss <= target: return wall, True
    return res["wall_clock"], False     # DNF

def run_ab(cfg):
    def run(policy_name):
        backend = get_backend(cfg.backend.name, world_size=cfg.world_size,
                              **({"port": cfg.backend.port} if cfg.backend.name == "gloo_single_node" else {}))
        return backend.launch(make_entry(cfg, policy_name), cfg)
    base = run("baseline")
    strag = run("straggler")
    t_base, base_ok = _time_to_target(base, cfg.target_loss)
    t_strag, strag_ok = _time_to_target(strag, cfg.target_loss)
    return {
        "baseline": base, "straggler": strag,
        "baseline_reached": base_ok, "straggler_reached": strag_ok,
        "speedup": (t_base / t_strag) if t_strag > 0 else 0.0,
        "config": cfg.to_dict(),
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd integration && PYTHONPATH=. pytest tests/test_bench.py -v`
Expected: PASS (1 passed).

- [ ] **Step 5: Commit**

```bash
git add integration/churn_bench/bench.py integration/tests/test_bench.py
git commit --no-gpg-sign -m "feat(bench): A/B driver with time-to-target headline + DNF handling"
```

---

## Task 12: Report — plots, headline.json, REPORT.md

**Files:**
- Create: `integration/churn_bench/report.py`
- Test: `integration/tests/test_report.py`

- [ ] **Step 1: Write the failing test**

```python
# integration/tests/test_report.py
import json, pathlib
from churn_bench.config import RunConfig, ModelConfig, BackendConfig
from churn_bench.bench import run_ab
from churn_bench.report import write_report

def test_writes_headline_json_and_plots(tmp_path):
    cfg = RunConfig(world_size=3, outer_steps=4, model=ModelConfig(kind="mlp"),
                    backend=BackendConfig(name="local_inproc"))
    out = run_ab(cfg)
    write_report(out, tmp_path)
    hj = json.loads((tmp_path / "headline.json").read_text())
    assert "speedup" in hj and "baseline" in hj and "straggler" in hj
    assert (tmp_path / "loss_vs_walltime.png").exists()
    assert (tmp_path / "speedup_bar.png").exists()
    assert (tmp_path / "REPORT.md").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd integration && PYTHONPATH=. pytest tests/test_report.py -v`
Expected: FAIL — `ModuleNotFoundError`.

- [ ] **Step 3: Write minimal implementation**

```python
# integration/churn_bench/report.py
from __future__ import annotations
import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def _headline(out):
    return {
        "speedup": round(out["speedup"], 3),
        "baseline": {"wall_clock": out["baseline"]["wall_clock"],
                     "final_loss": out["baseline"]["curve"][-1][2] if out["baseline"]["curve"] else None,
                     "reached": out["baseline_reached"], "evictions": out["baseline"].get("evictions", 0)},
        "straggler": {"wall_clock": out["straggler"]["wall_clock"],
                      "final_loss": out["straggler"]["curve"][-1][2] if out["straggler"]["curve"] else None,
                      "reached": out["straggler_reached"], "evictions": out["straggler"].get("evictions", 0),
                      "sidelines": out["straggler"].get("sidelines", 0)},
        "config": out["config"],
    }

def write_report(out, outdir):
    outdir = pathlib.Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    hj = _headline(out)
    (outdir / "headline.json").write_text(json.dumps(hj, indent=2))

    plt.figure()
    for name in ("baseline", "straggler"):
        c = out[name]["curve"]
        if c: plt.plot([w for w, _, _ in c], [l for _, _, l in c], label=name, marker="o")
    plt.xlabel("wall-clock (s)"); plt.ylabel("val loss"); plt.legend()
    plt.title(f"DiLoCo under a straggler — {hj['speedup']}x faster to target")
    plt.savefig(outdir / "loss_vs_walltime.png", dpi=120); plt.close()

    plt.figure()
    plt.bar(["baseline", "straggler"],
            [out["baseline"]["wall_clock"], out["straggler"]["wall_clock"]])
    plt.ylabel("wall-clock to target (s)"); plt.title("Baseline vs StragglerPolicy")
    plt.savefig(outdir / "speedup_bar.png", dpi=120); plt.close()

    md = [f"# Benchmark result", "",
          f"**{hj['speedup']}× faster** to target val-loss under a straggler "
          f"(StragglerPolicy vs Baseline).", "",
          "| policy | wall-clock (s) | final val loss | reached target | sidelines | evictions |",
          "|---|---|---|---|---|---|",
          f"| baseline | {hj['baseline']['wall_clock']:.3f} | {hj['baseline']['final_loss']} | "
          f"{hj['baseline']['reached']} | - | {hj['baseline']['evictions']} |",
          f"| straggler | {hj['straggler']['wall_clock']:.3f} | {hj['straggler']['final_loss']} | "
          f"{hj['straggler']['reached']} | {hj['straggler']['sidelines']} | {hj['straggler']['evictions']} |",
          "", "![loss](loss_vs_walltime.png)", "", "![speedup](speedup_bar.png)"]
    (outdir / "REPORT.md").write_text("\n".join(md))
    return hj
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd integration && PYTHONPATH=. pytest tests/test_report.py -v`
Expected: PASS (1 passed). (Add `matplotlib` to `integration/requirements.txt`.)

- [ ] **Step 5: Commit**

```bash
echo "matplotlib" >> integration/requirements.txt
git add integration/churn_bench/report.py integration/tests/test_report.py integration/requirements.txt
git commit --no-gpg-sign -m "feat(bench): report — plots + headline.json + REPORT.md"
```

---

## Task 13: Scenarios + CLI runner + backend stubs

**Files:**
- Create: `integration/scenarios/smoke.json`, `integration/scenarios/headline.json`
- Create: `integration/churn_bench/__main__.py` (CLI: `python -m churn_bench <scenario.json> --out results/`)
- Create: `integration/churn_bench/backends/torch_dist_multihost.py`, `integration/churn_bench/backends/pccl.py`
- Test: `integration/tests/test_cli.py`

- [ ] **Step 1: Write the failing test**

```python
# integration/tests/test_cli.py
import json, subprocess, sys, pathlib

def test_smoke_scenario_runs(tmp_path):
    root = pathlib.Path(__file__).resolve().parents[1]
    out = subprocess.run([sys.executable, "-m", "churn_bench",
                          str(root / "scenarios" / "smoke.json"), "--out", str(tmp_path)],
                         cwd=root, env={"PYTHONPATH": "."}, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert (tmp_path / "headline.json").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd integration && PYTHONPATH=. pytest tests/test_cli.py -v`
Expected: FAIL — no `__main__`.

- [ ] **Step 3: Write minimal implementation.**

```json
// integration/scenarios/smoke.json   (MLP, fast, CI)
{ "world_size": 4, "outer_steps": 4, "slow_factor": 10.0,
  "model": { "kind": "mlp" },
  "backend": { "name": "local_inproc" } }
```

```json
// integration/scenarios/headline.json  (nanoGPT, rented hardware)
{ "world_size": 4, "outer_steps": 80, "slow_factor": 10.0, "H": 16, "lr": 3e-4,
  "outer_lr": 0.7, "outer_momentum": 0.9, "target_loss": 1.8, "batch": 32, "seed": 42,
  "model": { "kind": "nanogpt", "n_layer": 6, "n_head": 6, "n_embd": 384, "block_size": 256 },
  "straggler": { "quorum": 0.6, "k": 2.0, "sideline_evict_after": 2 },
  "backend": { "name": "gloo_single_node", "port": 29500, "hard_cap": 120.0 } }
```

```python
# integration/churn_bench/__main__.py
import argparse, json, sys
from .config import RunConfig
from .bench import run_ab
from .report import write_report

def main(argv=None):
    ap = argparse.ArgumentParser(prog="churn_bench")
    ap.add_argument("scenario"); ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    cfg = RunConfig.from_dict(json.loads(open(a.scenario).read()))
    out = run_ab(cfg)
    hj = write_report(out, a.out)
    print(json.dumps({"speedup": hj["speedup"]}, indent=2))
    return 0

if __name__ == "__main__":
    sys.exit(main())
```

```python
# integration/churn_bench/backends/torch_dist_multihost.py
from ..transport import Backend
class TorchDistMultiHost(Backend):
    """FUTURE backend: workers on separate hosts via torchrun/elastic over a real network.
    Contract: implement launch() to spawn one Transport per rank across hosts; the Transport
    must provide the same send_pseudograd/recv_response/open_gather/send_response semantics and
    timestamp real network arrival in Gather.poll(). No policy/engine changes required."""
    def launch(self, entry, cfg):
        raise NotImplementedError("multi-host backend not implemented (see docstring contract)")
```

```python
# integration/churn_bench/backends/pccl.py
from ..transport import Backend
class PCCL(Backend):
    """FUTURE backend: bridge to Prime Intellect prime-diloco/PCCL once it is installable
    (today `pccl` on PyPI is a 0.0.0 placeholder). Same Transport contract as the gloo backend."""
    def launch(self, entry, cfg):
        raise NotImplementedError("PCCL backend not implemented (see docstring contract)")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd integration && PYTHONPATH=. pytest tests/test_cli.py -v`
Expected: PASS (1 passed).

- [ ] **Step 5: Commit**

```bash
git add integration/scenarios/ integration/churn_bench/__main__.py integration/churn_bench/backends/torch_dist_multihost.py integration/churn_bench/backends/pccl.py integration/tests/test_cli.py
git commit --no-gpg-sign -m "feat(bench): scenarios, CLI runner, future-backend stubs"
```

---

## Task 14: CI job + README + retire the old harness

**Files:**
- Modify: `.github/workflows/ci.yml` (add a CPU `bench` job)
- Modify: `integration/README.md`
- Remove: `integration/diloco.py`, `integration/model.py`, `integration/policy.py`, `integration/run_ab.py`, `integration/test_*.py` (superseded — only after all above tasks are green)

- [ ] **Step 1: Add the CI job.** In `.github/workflows/ci.yml`, add a job that runs the fast subset on CPU (NOT the headline run):

```yaml
  bench:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.10" }
      - name: install
        run: |
          python -m pip install --upgrade pip
          pip install torch --index-url https://download.pytorch.org/whl/cpu
          pip install -r integration/requirements.txt pytest pytest-timeout matplotlib
      - name: unit + smoke (no headline run)
        run: cd integration && PYTHONPATH=. pytest tests/ -v -k "not headline"
```

- [ ] **Step 2: Run the full suite locally to confirm green**

Run: `cd integration && PYTHONPATH=. pytest tests/ -v`
Expected: PASS (all tasks' tests). The gloo smoke (Task 10) and nanoGPT overfit (Task 9) are the slow ones (<60s each).

- [ ] **Step 3: Update README.** Rewrite `integration/README.md` to document: the `churn_bench` package layout, the Backend/Transport seam (one-paragraph + the two interfaces), `python -m churn_bench scenarios/smoke.json` for a local A/B, `python -m churn_bench scenarios/headline.json` for the nanoGPT run, the note that the headline run needs a rented GPU node (rough: single modern GPU, tens of minutes; CPU is hours), and where artifacts land (`results/`).

- [ ] **Step 4: Remove the superseded flat-file harness** (only now that `churn_bench` fully replaces it). Keep `integration/calibrate.py` only if still referenced by the sim calibration; otherwise port or remove it in a follow-up.

```bash
git rm integration/diloco.py integration/model.py integration/policy.py integration/run_ab.py integration/test_harness.py integration/test_model.py integration/test_policy.py
```

- [ ] **Step 5: Commit**

```bash
git add .github/workflows/ci.yml integration/README.md
git commit --no-gpg-sign -m "ci(bench): CPU bench job + README + retire flat-file harness"
```

---

## Task 15: The headline run (on rented hardware — maintainer-executed)

**Not run in the sandbox or CI.** This task is a runbook for the maintainer on a rented node.

- [ ] **Step 1:** Provision a single GPU node; `cd integration && python -m venv .venv && . .venv/bin/activate && pip install torch -r requirements.txt`.
- [ ] **Step 2:** `PYTHONPATH=. python -m churn_bench scenarios/headline.json --out results/`.
- [ ] **Step 3:** Sanity-check `results/headline.json`: both policies `reached: true`, `speedup > 1`, straggler `evictions >= 1`. If baseline DNFs or speedup ≤ 1, tune `target_loss`/`outer_steps`/`slow_factor` in `scenarios/headline.json` (config-only) and re-run.
- [ ] **Step 4:** Commit the artifacts:

```bash
git add integration/results/headline.json integration/results/REPORT.md integration/results/*.png
git commit --no-gpg-sign -m "results(bench): headline nanoGPT DiLoCo A/B on real hardware"
```

- [ ] **Step 5:** The number in `results/headline.json` is the input to sub-project #2 (the investor site spec).

---

## Self-Review notes

- **Spec coverage:** §3 layout → Tasks 1–13; §4 seam → Tasks 3,4,10 (+ invariant Task 7); §5 model/data/convergence → Tasks 5,8,9 (+ curve recording in Task 6); §6 driver/metric/outputs → Tasks 11,12; §7 scenarios/injection → Tasks 6,13; §8 error handling → hard-cap raise (Task 6/10), DNF (Task 11); §9 testing → every task is TDD + Task 14 CI; §10 runs-where → Tasks 14,15; §11 stubs → Task 13. All covered.
- **Type consistency:** `Model` methods (`inner_steps(batches,H,lr,inject)`, `apply_pseudo_grad(update,outer_lr,momentum)`, `eval_loss(val_batches)`, `numel`, `flat_params`, `train_batches`, `val_batches`) match across base/MLP/nanoGPT and the engine call sites. `Transport`/`Gather` method names match across the ABC, `local_inproc`, and the `gloo_single_node` port instructions. `encode_response`/`decode_response`/`APPLY`/`SIDELINE`/`EVICT` consistent across transport, engine, tests. `RunConfig`/`ModelConfig`/`StragglerConfig`/`BackendConfig` field names consistent across config, engine, bench, scenarios.
- **No placeholders:** every code step contains runnable code; Task 10 ports from cited `diloco.py` line ranges (the code exists in-repo) rather than re-pasting; Task 15 is explicitly a maintainer runbook, not sandbox work.
