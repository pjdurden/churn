# torch/gloo Validation + Calibration Harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a minimal `torch.distributed`+gloo DiLoCo loop (CPU, 2–4 processes) with one artificially-slowed rank, run it under the same two policies the simulator models (baseline vs straggler), and confirm the sim's predicted wall-clock win reproduces on real tensors — then calibrate the sim from the measured timings and cross-check the predicted direction, committing a report.

**Architecture:** A coordinator-gather mechanism (rank 0 collects pseudo-gradients via non-blocking `isend`/`irecv` polled against a soft deadline, then sends the average point-to-point to participants only — never a world broadcast). Both policies share that gather, isolating the policy in the A/B. The straggler decision logic (`median + k·MAD` deadline, quorum, graduated sideline/evict) is a pure-Python port of the Rust `StragglerPolicy`. Everything lives in `integration/`, out of the Cargo workspace and the `churn` wheel/CI; torch lives in a gitignored venv.

**Tech Stack:** Python 3.10, PyTorch (CPU) + `torch.distributed` (gloo), `torch.multiprocessing`. The Rust `churn` engine is reused only for the calibration cross-check (via the `run-scenario --compare` CLI).

**Spec:** `docs/superpowers/specs/2026-06-05-gloo-validation-design.md`.

**Branch:** `feat/gloo-validation` (already created off `master`). Commit each task with `--no-gpg-sign` (the user re-signs with a hardware key — never change git config).

**Important — this is multiprocess timing code.** The gather protocol (Task 4) is the risky part; the self-test (Task 6) is the explicit gate where you RUN it and debug any hang/race until the direction holds. The `pure` units — `policy.py` (Task 2, no torch) and `model.py` (Task 3) — get proper fail-first unit tests.

---

## File Structure

```
integration/
├─ .gitignore               # ignore .venv/ and __pycache__ locally
├─ requirements.txt         # torch (CPU)
├─ README.md                # setup + run instructions
├─ policy.py                # Baseline + Straggler decision logic (pure Python, no torch)
├─ model.py                 # tiny MLP, inner SGD steps, pseudo-gradient (torch, no distributed)
├─ diloco.py                # the distributed worker loop + coordinator-gather protocol
├─ run_ab.py                # spawn the world twice (baseline, straggler); collect per-run metrics
├─ calibrate.py             # measured timings -> sim constants -> Rust ab_compare -> REPORT.md
├─ test_policy.py           # unit tests for policy.py (plain python3, no torch)
├─ test_model.py            # unit tests for model.py (integration venv)
├─ test_harness.py          # end-to-end self-test: straggler wall-clock < baseline; slow rank evicted
└─ results/                 # COMMITTED deliverable
   ├─ calibration.json
   └─ REPORT.md
```

`.venv/` is already gitignored at the repo root (covers `integration/.venv`).

---

### Task 1: integration venv + torch + skeleton

**Files:**
- Create: `integration/requirements.txt`, `integration/.gitignore`, `integration/README.md`

- [ ] **Step 1: Create the requirements + gitignore + README**

Create `integration/requirements.txt`:

```
torch>=2.2,<3
```

Create `integration/.gitignore`:

```
.venv/
__pycache__/
*.pyc
```

Create `integration/README.md`:

```markdown
# integration/ — real-code validation harness (torch/gloo)

A minimal `torch.distributed`+gloo DiLoCo loop used to validate, on real tensors, the
direction of the simulator's straggler-policy win, and to calibrate the sim's timing
constants. Out of the Cargo workspace and the `churn` wheel — run on demand, not in CI.

## Setup (one-time)

    cd integration
    python3 -m venv .venv
    .venv/bin/pip install --upgrade pip -r requirements.txt   # installs CPU torch (~0.5 GB)

## Run

    .venv/bin/python test_harness.py      # fast self-test (small world, direction only)
    .venv/bin/python run_ab.py            # full 4-process A/B (baseline vs straggler)
    .venv/bin/python calibrate.py         # writes results/REPORT.md + results/calibration.json

See `docs/superpowers/specs/2026-06-05-gloo-validation-design.md` for the design.
```

- [ ] **Step 2: Create the venv and install torch**

Run: `cd ~/churn/integration && python3 -m venv .venv && .venv/bin/pip install --quiet --upgrade pip -r requirements.txt`
Expected: completes (downloads ~0.5 GB CPU torch). If it fails on disk/network, STOP and report BLOCKED with the error.

- [ ] **Step 3: Verify torch + gloo are usable**

Run:
```bash
cd ~/churn/integration && .venv/bin/python -c "
import torch, torch.distributed as dist
print('torch', torch.__version__)
print('gloo available:', dist.is_gloo_available())
"
```
Expected: prints a torch version and `gloo available: True`.

- [ ] **Step 4: Commit (skeleton only; .venv is ignored)**

```bash
cd ~/churn && git add integration/requirements.txt integration/.gitignore integration/README.md && git commit --no-gpg-sign -m "chore(integration): torch/gloo harness scaffold + venv setup"
```

---

### Task 2: `policy.py` — Baseline + Straggler decision logic (pure Python)

This is a direct port of the Rust `StragglerPolicy` decision math — fully unit-testable with no torch.

**Files:**
- Create: `integration/policy.py`
- Create: `integration/test_policy.py`

- [ ] **Step 1: Write the failing tests**

Create `integration/test_policy.py`:

```python
"""Unit tests for the pure-Python policy logic (no torch). Run: python3 test_policy.py"""
from policy import Baseline, Straggler, median, mad


def test_median_and_mad():
    assert median([5, 1, 3]) == 3
    assert median([1, 3, 5, 9]) == 4.0          # (3+5)/2
    assert mad([10, 12, 14, 100]) == 2.0        # median(|x-13|) = median([3,1,1,87]) = 2


def test_baseline_waits_for_everyone():
    p = Baseline()
    assert p.step_open([0, 1, 2], 100.0) is None          # no deadline
    parts, evict = p.resolve(arrived=[0, 1], members=[0, 1, 2])
    assert parts == [] and evict == []                    # not all arrived -> no resolution
    parts, evict = p.resolve(arrived=[0, 1, 2], members=[0, 1, 2])
    assert parts == [0, 1, 2] and evict == []


def test_straggler_cold_start_has_no_deadline():
    p = Straggler(k=3.0, quorum=0.75, max_sidelines=3)
    assert p.step_open([0, 1, 2, 3], 100.0) is None       # empty history


def test_straggler_deadline_from_history():
    p = Straggler(k=2.0, quorum=0.75, min_deadline=0.0)
    # seed one round of offsets, then the next step_open returns median + k*mad
    p.record_arrival(0, 0.0); p.record_arrival(1, 0.010); p.record_arrival(2, 0.012); p.record_arrival(3, 0.100)
    p.resolve(arrived=[0, 1, 2, 3], members=[0, 1, 2, 3])  # folds the offsets into history
    off = p.deadline_offset()
    # median([0,10,12,100]ms)=(10+12)/2=11ms; mad=median([11,1,1,89])=6ms; off=11+2*6=23ms
    assert abs(off - 0.023) < 1e-9


def test_straggler_quorum_and_graduated_evict():
    p = Straggler(k=3.0, quorum=0.75, max_sidelines=3)
    m = [0, 1, 2, 3]
    # 3 of 4 arrived (ceil(0.75*4)=3) -> resolve with those, sideline rank 3
    parts, evict = p.resolve(arrived=[0, 1, 2], members=m)
    assert parts == [0, 1, 2] and evict == []
    assert p.consecutive_sidelines.get(3) == 1
    parts, evict = p.resolve(arrived=[0, 1, 2], members=m)   # sideline 2
    parts, evict = p.resolve(arrived=[0, 1, 2], members=m)   # sideline 3 -> evict
    assert evict == [3]


def test_straggler_below_quorum_waits():
    p = Straggler(k=3.0, quorum=0.75, max_sidelines=3)
    parts, evict = p.resolve(arrived=[0, 1], members=[0, 1, 2, 3])  # 2 < ceil(3)
    assert parts == [] and evict == []


def test_timely_arrival_resets_counter():
    p = Straggler(k=3.0, quorum=0.75, max_sidelines=3)
    m = [0, 1, 2, 3]
    p.resolve(arrived=[0, 1, 2], members=m)            # rank 3 sidelined -> 1
    assert p.consecutive_sidelines.get(3) == 1
    p.resolve(arrived=[0, 1, 2, 3], members=m)         # rank 3 timely -> cleared
    assert 3 not in p.consecutive_sidelines


if __name__ == "__main__":
    import sys
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"\n{len(fns)} passed")
    sys.exit(0)
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd ~/churn/integration && python3 test_policy.py`
Expected: FAIL — `ModuleNotFoundError: No module named 'policy'`.

- [ ] **Step 3: Create `policy.py`**

```python
"""Membership policies for the gloo coordinator — a pure-Python port of the Rust
`BaselinePolicy` / `StragglerPolicy` decision logic. No torch; all time in seconds."""
from __future__ import annotations

import math
from collections import deque


def median(values):
    v = sorted(values)
    n = len(v)
    if n == 0:
        return 0.0
    if n % 2 == 1:
        return v[n // 2]
    return (v[n // 2 - 1] + v[n // 2]) / 2


def mad(values):
    if not values:
        return 0.0
    m = median(values)
    return median([abs(x - m) for x in values])


class Baseline:
    """Wait for every member; no deadline; never sideline or evict."""

    def step_open(self, members, now):
        return None

    def record_arrival(self, rank, offset):
        pass

    def resolve(self, arrived, members):
        if members and len(arrived) >= len(members):
            return sorted(arrived), []
        return [], []


class Straggler:
    """Adaptive deadline (median + k*MAD over a rolling offset history), partial-
    participation quorum, and graduated sideline -> evict."""

    def __init__(self, k=3.0, quorum=0.75, max_sidelines=3, history=8, min_deadline=0.0):
        self.k = k
        self.quorum = quorum
        self.max_sidelines = max_sidelines
        self.history = history
        self.min_deadline = min_deadline
        self.round_offsets = []          # this step's arrival offsets (seconds)
        self.offset_history = deque()    # one list per recent step
        self.consecutive_sidelines = {}  # rank -> consecutive sideline count

    def deadline_offset(self):
        flat = [x for r in self.offset_history for x in r]
        if not flat:
            return None
        off = median(flat) + self.k * mad(flat)
        return max(off, self.min_deadline)

    def step_open(self, members, now):
        self.round_offsets = []
        off = self.deadline_offset()
        return None if off is None else now + off

    def record_arrival(self, rank, offset):
        self.round_offsets.append(offset)

    def resolve(self, arrived, members):
        need = math.ceil(self.quorum * len(members))
        if not members or len(arrived) < need:
            return [], []
        # fold this step's offsets into history (cap at `history` steps)
        self.offset_history.append(list(self.round_offsets))
        while len(self.offset_history) > self.history:
            self.offset_history.popleft()
        arrived_set = set(arrived)
        evict = []
        for r in sorted(members):
            if r in arrived_set:
                self.consecutive_sidelines.pop(r, None)
            else:
                c = self.consecutive_sidelines.get(r, 0) + 1
                if c >= self.max_sidelines:
                    evict.append(r)
                    self.consecutive_sidelines.pop(r, None)
                else:
                    self.consecutive_sidelines[r] = c
        return sorted(arrived), evict
```

- [ ] **Step 4: Run to verify it passes**

Run: `cd ~/churn/integration && python3 test_policy.py`
Expected: PASS (7 tests, ends `7 passed`).

- [ ] **Step 5: Commit**

```bash
cd ~/churn && git add integration/policy.py integration/test_policy.py && git commit --no-gpg-sign -m "feat(integration): pure-Python straggler policy port + tests"
```

---

### Task 3: `model.py` — tiny MLP + inner steps + pseudo-gradient

**Files:**
- Create: `integration/model.py`
- Create: `integration/test_model.py`

- [ ] **Step 1: Write the failing tests**

Create `integration/test_model.py`:

```python
"""Run: .venv/bin/python test_model.py"""
import torch
from model import make_model, flat_params, set_flat_params, inner_steps, synthetic_batch


def test_make_model_is_seed_deterministic():
    a = flat_params(make_model(7, 8, 16, 4))
    b = flat_params(make_model(7, 8, 16, 4))
    assert torch.equal(a, b)
    c = flat_params(make_model(8, 8, 16, 4))
    assert not torch.equal(a, c)


def test_flat_roundtrip():
    m = make_model(1, 8, 16, 4)
    f = flat_params(m)
    f2 = f + 1.0
    set_flat_params(m, f2)
    assert torch.allclose(flat_params(m), f2)


def test_inner_steps_returns_pseudo_grad_of_param_size():
    m = make_model(3, 8, 16, 4)
    P = flat_params(m).numel()
    x, y = synthetic_batch(123, 8, 4, n=32)
    pg = inner_steps(m, (x, y), h=3, lr=0.05)
    assert pg.shape == (P,)
    # a non-trivial update moved the params
    assert pg.abs().sum() > 0


def test_inner_steps_deterministic_given_seed():
    m1 = make_model(3, 8, 16, 4); m2 = make_model(3, 8, 16, 4)
    x, y = synthetic_batch(123, 8, 4, n=32)
    pg1 = inner_steps(m1, (x, y), h=3, lr=0.05)
    pg2 = inner_steps(m2, (x, y), h=3, lr=0.05)
    assert torch.allclose(pg1, pg2)


if __name__ == "__main__":
    import sys
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn(); print("ok", fn.__name__)
    print(f"\n{len(fns)} passed"); sys.exit(0)
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd ~/churn/integration && .venv/bin/python test_model.py`
Expected: FAIL — `ModuleNotFoundError: No module named 'model'`.

- [ ] **Step 3: Create `model.py`**

```python
"""Tiny MLP + DiLoCo inner step + pseudo-gradient. Pure torch, no distributed."""
from __future__ import annotations

import time

import torch
import torch.nn as nn


def make_model(seed: int, in_dim: int, hidden: int, out_dim: int) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))


def flat_params(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def set_flat_params(model: nn.Module, flat: torch.Tensor) -> None:
    i = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(flat[i:i + n].reshape(p.shape))
            i += n


def synthetic_batch(seed: int, in_dim: int, out_dim: int, n: int = 64):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, in_dim, generator=g)
    y = torch.randint(0, out_dim, (n,), generator=g)
    return x, y


def inner_steps(model, batch, h: int, lr: float, slow: bool = False, slow_sleep: float = 0.0):
    """Run `h` local SGD steps; return the pseudo-gradient = (params_before - params_after)
    as a 1D tensor. If `slow`, sleep `slow_sleep` seconds per step (models a slow rank)."""
    before = flat_params(model)
    x, y = batch
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(h):
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()
        if slow and slow_sleep > 0:
            time.sleep(slow_sleep)
    after = flat_params(model)
    return before - after  # the DiLoCo "outer gradient" (delta to apply via the outer step)
```

- [ ] **Step 4: Run to verify it passes**

Run: `cd ~/churn/integration && .venv/bin/python test_model.py`
Expected: PASS (4 tests, ends `4 passed`).

- [ ] **Step 5: Commit**

```bash
cd ~/churn && git add integration/model.py integration/test_model.py && git commit --no-gpg-sign -m "feat(integration): tiny MLP + inner-step pseudo-gradient + tests"
```

---

### Task 4: `diloco.py` — distributed worker loop + coordinator-gather

The integration core. No isolated unit test (it's multiprocess); the self-test in Task 6 exercises it end-to-end. Implement the full protocol below.

**Files:**
- Create: `integration/diloco.py`

- [ ] **Step 1: Create `diloco.py`**

```python
"""Distributed DiLoCo worker + coordinator-gather over gloo.

Protocol per outer step `s` (tags: pg = 2*s [worker->0], resp = 2*s+1 [0->worker]):
  - every rank runs H inner steps -> pseudo-gradient `pg`
  - non-coordinator ranks isend `pg` to rank 0, then recv a response tensor
    [flag, update...] (size P+1): flag 1.0 = apply update, 0.0 = sidelined this step,
    -1.0 = evicted (stop).
  - rank 0 (also a worker) gathers others' `pg` with non-blocking irecv, polls against a
    soft deadline (policy), averages participants (incl. itself), and sends each active
    non-coordinator rank its response point-to-point (never a world broadcast).
A hard wall-clock cap guards every wait so a bug can't hang forever."""
from __future__ import annotations

import time

import torch
import torch.distributed as dist

from model import apply_pseudo_grad, flat_params, inner_steps, make_model, synthetic_batch
from policy import Baseline, Straggler


def _pg_tag(s):
    return 2 * s


def _resp_tag(s):
    return 2 * s + 1


def run_rank(rank: int, cfg: dict, result_list):
    dist.init_process_group(
        "gloo", rank=rank, world_size=cfg["world_size"],
        init_method=f"tcp://127.0.0.1:{cfg['port']}",
    )
    model = make_model(cfg["seed"], cfg["in_dim"], cfg["hidden"], cfg["out_dim"])
    P = flat_params(model).numel()
    batch = synthetic_batch(cfg["seed"] + rank, cfg["in_dim"], cfg["out_dim"], n=cfg["batch"])
    is_slow = rank == cfg["slow_rank"]
    is_coord = rank == 0
    hard_cap = cfg["hard_cap"]

    policy = None
    if is_coord:
        policy = Baseline() if cfg["policy"] == "baseline" else Straggler(**cfg["straggler"])
    members = list(range(cfg["world_size"]))  # coordinator's live-member view

    inner_times, gather_times = [], []
    sidelines = evictions = 0
    active = True
    start = time.perf_counter()

    for s in range(cfg["outer_steps"]):
        if not active:
            break
        t0 = time.perf_counter()
        pg = inner_steps(model, batch, cfg["H"], cfg["lr"],
                         slow=is_slow, slow_sleep=cfg["slow_sleep"]).contiguous()
        inner_times.append(time.perf_counter() - t0)

        if is_coord:
            update, sl, ev = _coordinator_step(s, P, pg, policy, members, gather_times, hard_cap)
            sidelines += sl
            evictions += ev
            if update is not None:
                apply_pseudo_grad(model, update)
        else:
            if rank not in members:
                break
            dist.isend(pg, dst=0, tag=_pg_tag(s)).wait()
            resp = torch.empty(P + 1)
            _recv_capped(resp, src=0, tag=_resp_tag(s), cap=hard_cap)
            flag = resp[0].item()
            if flag == 1.0:
                apply_pseudo_grad(model, resp[1:])
            elif flag == -1.0:
                active = False  # evicted

    wall = time.perf_counter() - start
    dist.barrier()  # let everyone finish cleanly before teardown
    dist.destroy_process_group()
    if is_coord:
        result_list.append({
            "policy": cfg["policy"],
            "wall_clock": wall,
            "inner_step_median": float(_median(inner_times)) if inner_times else 0.0,
            "gather_median": float(_median(gather_times)) if gather_times else 0.0,
            "sidelines": sidelines,
            "evictions": evictions,
            "param_count": P,
            "outer_steps": cfg["outer_steps"],
        })


def _coordinator_step(s, P, own_pg, policy, members, gather_times, hard_cap):
    others = [r for r in members if r != 0]
    bufs = {r: torch.empty(P) for r in others}
    reqs = {r: dist.irecv(bufs[r], src=r, tag=_pg_tag(s)) for r in others}
    t_open = time.perf_counter()
    deadline = policy.step_open(members, now=t_open)
    arrived = [0]
    policy.record_arrival(0, 0.0)

    while len(arrived) < len(members):
        now = time.perf_counter()
        for r in others:
            if r not in arrived and reqs[r].is_completed():
                arrived.append(r)
                policy.record_arrival(r, now - t_open)
        if len(arrived) >= len(members):
            break
        if deadline is not None and now >= deadline:
            break
        if now - t_open >= hard_cap:
            break
        time.sleep(0.0005)
    gather_times.append(time.perf_counter() - t_open)

    participants, evict = policy.resolve(arrived, members)
    if not participants:
        participants = list(arrived)  # safety: never stall forever in the harness

    # average participants' pseudo-gradients (coordinator always participates)
    acc = own_pg.clone()
    n = 1
    for r in participants:
        if r != 0:
            acc += bufs[r]
            n += 1
    update = acc / n

    resp_apply = torch.cat([torch.tensor([1.0]), update])
    resp_side = torch.cat([torch.tensor([0.0]), torch.zeros(P)])
    resp_evict = torch.cat([torch.tensor([-1.0]), torch.zeros(P)])
    part_set = set(participants)
    sidelined = 0
    for r in others:
        if r in evict:
            resp = resp_evict
        elif r in part_set:
            resp = resp_apply
        else:
            resp = resp_side
            sidelined += 1
        dist.isend(resp.contiguous(), dst=r, tag=_resp_tag(s)).wait()

    # drain any late pseudo-grads from sidelined ranks so they don't linger
    cap = time.perf_counter() + hard_cap
    for r in others:
        if r in evict:
            continue
        while not reqs[r].is_completed() and time.perf_counter() < cap:
            time.sleep(0.0005)
    for r in evict:
        if r in members:
            members.remove(r)
    return update, sidelined, len(evict)


def _recv_capped(tensor, src, tag, cap):
    req = dist.irecv(tensor, src=src, tag=tag)
    deadline = time.perf_counter() + cap
    while not req.is_completed():
        if time.perf_counter() > deadline:
            raise TimeoutError(f"recv from {src} tag {tag} exceeded {cap}s")
        time.sleep(0.0005)


def _median(xs):
    v = sorted(xs)
    n = len(v)
    if n == 0:
        return 0.0
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2
```

- [ ] **Step 2: Add `apply_pseudo_grad` to `model.py`**

The protocol applies the averaged pseudo-gradient as the outer step. Add this to `integration/model.py`:

```python
def apply_pseudo_grad(model, pseudo_grad, outer_lr: float = 1.0):
    """Outer step: params <- params - outer_lr * pseudo_grad (pseudo_grad = before - after)."""
    set_flat_params(model, flat_params(model) - outer_lr * pseudo_grad)
```

- [ ] **Step 3: Sanity-compile (import) check**

Run: `cd ~/churn/integration && .venv/bin/python -c "import diloco, model; print('import ok')"`
Expected: `import ok` (no syntax/import errors). Full behavior is exercised in Task 6.

- [ ] **Step 4: Commit**

```bash
cd ~/churn && git add integration/diloco.py integration/model.py && git commit --no-gpg-sign -m "feat(integration): coordinator-gather DiLoCo protocol over gloo"
```

---

### Task 5: `run_ab.py` — spawn the world twice, collect metrics

**Files:**
- Create: `integration/run_ab.py`

- [ ] **Step 1: Create `run_ab.py`**

```python
"""Run the same DiLoCo workload under baseline then straggler, return both runs' metrics."""
from __future__ import annotations

import json

import torch.multiprocessing as mp

from diloco import run_rank


def default_cfg(world_size=4, outer_steps=8, slow_rank=3, slow_sleep=0.05, port=29500):
    return {
        "world_size": world_size,
        "outer_steps": outer_steps,
        "slow_rank": slow_rank,
        "slow_sleep": slow_sleep,   # seconds of extra sleep per inner step on the slow rank
        "H": 5,
        "lr": 0.05,
        "in_dim": 16,
        "hidden": 32,
        "out_dim": 4,
        "batch": 64,
        "seed": 42,
        "hard_cap": 30.0,           # seconds; guards every wait
        "port": port,
        "straggler": {"k": 3.0, "quorum": 0.75, "max_sidelines": 3, "history": 8, "min_deadline": 0.0},
    }


def run_one(cfg):
    """Spawn `world_size` processes for one policy; return the coordinator's metrics dict."""
    with mp.Manager() as mgr:
        results = mgr.list()
        mp.spawn(run_rank, args=(cfg, results), nprocs=cfg["world_size"], join=True)
        assert len(results) == 1, f"expected one coordinator result, got {len(results)}"
        return dict(results[0])


def run_ab(base_cfg=None):
    base_cfg = base_cfg or default_cfg()
    baseline_cfg = {**base_cfg, "policy": "baseline", "port": base_cfg["port"]}
    straggler_cfg = {**base_cfg, "policy": "straggler", "port": base_cfg["port"] + 1}
    baseline = run_one(baseline_cfg)
    straggler = run_one(straggler_cfg)
    return {"baseline": baseline, "straggler": straggler, "cfg": base_cfg}


if __name__ == "__main__":
    out = run_ab()
    b, s = out["baseline"], out["straggler"]
    print(json.dumps(out, indent=2, default=str))
    speedup = b["wall_clock"] / s["wall_clock"] if s["wall_clock"] else float("nan")
    print(f"\nwall_clock: baseline={b['wall_clock']:.2f}s straggler={s['wall_clock']:.2f}s "
          f"speedup={speedup:.2f}x  straggler_evictions={s['evictions']}")
```

- [ ] **Step 2: Commit (it is exercised by Task 6)**

```bash
cd ~/churn && git add integration/run_ab.py && git commit --no-gpg-sign -m "feat(integration): A/B runner (spawn world twice, collect metrics)"
```

---

### Task 6: `test_harness.py` — end-to-end self-test (the gate)

RUN the harness on a small, exaggerated config and assert the direction. This is where any protocol bug surfaces — debug until it passes.

**Files:**
- Create: `integration/test_harness.py`

- [ ] **Step 1: Create `test_harness.py`**

```python
"""End-to-end self-test. Small world, one badly-slowed rank, few steps. Asserts the
DIRECTION (straggler faster) with margin and that the slow rank is evicted. Run:
    .venv/bin/python test_harness.py
"""
from run_ab import default_cfg, run_ab


def main():
    cfg = default_cfg(world_size=3, outer_steps=6, slow_rank=2, slow_sleep=0.08, port=29700)
    out = run_ab(cfg)
    b, s = out["baseline"], out["straggler"]
    print(f"baseline wall={b['wall_clock']:.2f}s  straggler wall={s['wall_clock']:.2f}s  "
          f"evictions={s['evictions']} sidelines={s['sidelines']}")

    assert s["wall_clock"] < b["wall_clock"] * 0.9, (
        f"expected straggler clearly faster: baseline={b['wall_clock']:.2f} straggler={s['wall_clock']:.2f}")
    assert s["evictions"] >= 1, "the persistently-slow rank should be evicted"
    assert s["sidelines"] >= 1, "expected at least one sideline before eviction"
    print("\nSELF-TEST PASSED")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run it (debug until green)**

Run: `cd ~/churn/integration && timeout 180 .venv/bin/python test_harness.py`
Expected: prints the wall-clock line and `SELF-TEST PASSED`.

If it **hangs** (timeout) or **fails**, debug — the usual culprits in this protocol:
- A worker blocking on `recv` for a response it never gets → ensure rank 0 sends a response to *every* active non-coordinator rank each step (participant / sidelined / evicted), and that an evicted rank stops looping.
- Tag aliasing → confirm `_pg_tag`/`_resp_tag` use `2*s` / `2*s+1`.
- The slowed rank not being evicted within `outer_steps` → raise `outer_steps` or `slow_sleep`, or lower `max_sidelines`, so eviction is reached.
- `mp.spawn` re-import issues → all entry code is under `if __name__ == "__main__":` (it is).
Iterate on `diloco.py` until the self-test passes deterministically (run it 2–3× to confirm it's not flaky; if flaky, increase the margin in the slowdown, not the assertion threshold).

- [ ] **Step 3: Commit**

```bash
cd ~/churn && git add integration/test_harness.py && git commit --no-gpg-sign -m "test(integration): end-to-end self-test (straggler faster, slow rank evicted)"
```

---

### Task 7: `calibrate.py` — timings → sim constants → Rust cross-check → REPORT

**Files:**
- Create: `integration/calibrate.py`

- [ ] **Step 1: Create `calibrate.py`**

```python
"""Run the real A/B, derive sim constants from the measured timings, run the Rust
`ab_compare` with a calibrated scenario, and write results/{calibration.json,REPORT.md}
confirming the sim's predicted direction matches the measured direction."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile

from run_ab import default_cfg, run_ab

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results")


def derive_constants(out):
    """Map measured seconds -> sim integer microseconds. Coarse fit (documented)."""
    cfg = out["cfg"]
    b = out["baseline"]
    fast_inner_us = max(1, round(b["inner_step_median"] * 1e6))   # per inner step, fast rank
    # the slowed rank does +slow_sleep per inner step -> factor over the fast mean
    slow_extra_us = round(cfg["slow_sleep"] * 1e6)
    slow_factor = max(2, round((fast_inner_us + slow_extra_us) / fast_inner_us))
    gather_us = max(1, round(b["gather_median"] * 1e6))
    param_bytes = b["param_count"] * 4
    return {
        "fast_inner_step_us": fast_inner_us,
        "slow_factor": slow_factor,
        "gather_us": gather_us,
        "param_bytes": param_bytes,
    }


def build_scenario(consts, cfg):
    """A churn scenario grounded in the measured constants, mirroring the A/B setup."""
    n = cfg["world_size"]
    workers = [
        {"id": i, "join_at": 0, "inner_step_mean": consts["fast_inner_step_us"], "inner_step_jitter": 0}
        for i in range(n)
    ]
    injects = [{"op": "Slow", "id": cfg["slow_rank"], "at": 0, "factor": consts["slow_factor"]}]
    # coarse network fit: treat the measured gather as bandwidth-dominated
    bandwidth_bpus = max(1, round(consts["param_bytes"] / consts["gather_us"]))
    return {
        "seed": 42,
        "workers": workers,
        "injects": injects,
        "inner_steps": cfg["H"],
        "target_outer_steps": cfg["outer_steps"],
        "horizon": 100_000_000,
        "heartbeat_period": 10_000_000,
        "heartbeat_miss_threshold": 5,
        "base_latency": 100,
        "bandwidth_bpus": bandwidth_bpus,
        "state_bytes": consts["param_bytes"],
    }


def sim_ab(scenario):
    """Run the Rust engine's --compare on the calibrated scenario; parse the metrics."""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(scenario, f)
        path = f.name
    proc = subprocess.run(
        ["cargo", "run", "-q", "-p", "churn-core", "--bin", "run-scenario", "--", "--compare", path],
        cwd=REPO, capture_output=True, text=True,
    )
    os.unlink(path)
    # --compare prints baseline/straggler/delta metrics JSON on stderr
    err = proc.stderr
    base = json.loads(err.split("=== baseline ===")[1].split("=== straggler ===")[0])
    strag = json.loads(err.split("=== straggler ===")[1].split("=== delta ===")[0])
    return base, strag


def main():
    os.makedirs(RESULTS, exist_ok=True)
    out = run_ab(default_cfg())
    consts = derive_constants(out)
    scenario = build_scenario(consts, out["cfg"])
    sim_base, sim_strag = sim_ab(scenario)

    real_b = out["baseline"]["wall_clock"]
    real_s = out["straggler"]["wall_clock"]
    real_dir = "straggler_faster" if real_s < real_b else "baseline_faster"
    sim_dir = "straggler_faster" if sim_strag["wall_clock"] < sim_base["wall_clock"] else "baseline_faster"
    agree = real_dir == sim_dir

    calibration = {"constants": consts, "scenario": scenario, "real": out, "sim": {"baseline": sim_base, "straggler": sim_strag}}
    with open(os.path.join(RESULTS, "calibration.json"), "w") as f:
        json.dump(calibration, f, indent=2, default=str)

    report = f"""# Validation Report — real torch/gloo vs the churn simulator

## Real run (4 processes, gloo, one rank slowed +{out['cfg']['slow_sleep']}s/inner-step)

| policy | wall-clock (s) | sidelines | evictions |
|--------|---------------:|----------:|----------:|
| baseline  | {real_b:.2f} | {out['baseline']['sidelines']} | {out['baseline']['evictions']} |
| straggler | {real_s:.2f} | {out['straggler']['sidelines']} | {out['straggler']['evictions']} |

Real direction: **{real_dir}** (speedup {real_b / real_s:.2f}x).

## Calibrated simulator (constants fitted from the real run)

Constants: fast inner-step ≈ {consts['fast_inner_step_us']} µs, slow factor ≈ {consts['slow_factor']}x,
param bytes = {consts['param_bytes']}, gather ≈ {consts['gather_us']} µs.

| policy | sim wall-clock (µs) |
|--------|--------------------:|
| baseline  | {sim_base['wall_clock']} |
| straggler | {sim_strag['wall_clock']} |

Sim direction: **{sim_dir}**.

## Verdict

Directions agree: **{'✅ YES' if agree else '❌ NO'}** — the simulator's predicted straggler-policy
win {'reproduces' if agree else 'does NOT reproduce'} on real `torch.distributed`/gloo code.
"""
    with open(os.path.join(RESULTS, "REPORT.md"), "w") as f:
        f.write(report)
    print(report)
    assert agree, "sim and real directions disagree — investigate the calibration or the protocol"


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Commit (run is Task 8)**

```bash
cd ~/churn && git add integration/calibrate.py && git commit --no-gpg-sign -m "feat(integration): calibrate sim constants + cross-check direction + REPORT"
```

---

### Task 8: Produce the validated results (the deliverable)

**Files:**
- Create: `integration/results/calibration.json`, `integration/results/REPORT.md` (generated, committed)

- [ ] **Step 1: Run the full calibration end-to-end**

Run: `cd ~/churn/integration && timeout 600 .venv/bin/python calibrate.py`
Expected: prints the report and exits 0 with "Directions agree: ✅ YES". If the directions disagree or it errors, debug: confirm the real A/B shows straggler faster (raise `slow_sleep` if not), and that `sim_ab` parses the `--compare` stderr correctly (run `cargo run -q -p churn-core --bin run-scenario -- --compare <a scenario>` by hand to see the exact stderr markers `=== baseline ===` / `=== straggler ===` / `=== delta ===`). Iterate until the verdict is ✅.

- [ ] **Step 2: Inspect the generated results**

Read `integration/results/REPORT.md` and `integration/results/calibration.json`. Confirm: real straggler wall-clock < baseline; the slow rank was evicted; the calibrated sim predicts straggler faster; verdict ✅. Quote the real wall-clock line and the verdict in your report.

- [ ] **Step 3: Commit the results**

```bash
cd ~/churn && git add integration/results/calibration.json integration/results/REPORT.md && git commit --no-gpg-sign -m "docs(integration): committed validation report — straggler win reproduces on real gloo"
```

---

### Task 9: README polish + final verification

**Files:**
- Modify: `integration/README.md`

- [ ] **Step 1: Add a results pointer to the README**

Append to `integration/README.md`:

```markdown
## Results

`results/REPORT.md` records the latest validated run: the real torch/gloo A/B (baseline vs
straggler wall-clock + eviction of the slow rank) alongside the calibrated simulator's prediction,
with a ✅/❌ on whether the directions agree. Regenerate with `.venv/bin/python calibrate.py`.
```

- [ ] **Step 2: Confirm the core suites are untouched**

Run: `cd ~/churn && cargo test --workspace 2>&1 | tail -3`
Expected: all pass — nothing in `integration/` touches the Cargo workspace.

Run: `cd ~/churn && git status --porcelain integration/.venv | head -1; git check-ignore integration/.venv && echo "venv ignored"`
Expected: `integration/.venv` is ignored (not staged).

- [ ] **Step 3: Re-run the self-test once more for confidence**

Run: `cd ~/churn/integration && timeout 180 .venv/bin/python test_harness.py`
Expected: `SELF-TEST PASSED`.

- [ ] **Step 4: Commit**

```bash
cd ~/churn && git add integration/README.md && git commit --no-gpg-sign -m "docs(integration): README results section"
```

---

## Self-Review

**Spec coverage** (against `2026-06-05-gloo-validation-design.md`):

- Real gloo DiLoCo loop, H inner steps + outer pseudo-grad exchange, one slowed rank → Tasks 3, 4 ✓
- Both policies sharing one gather (Baseline wait-for-all; Straggler deadline+quorum+graduated) → Tasks 2, 4 ✓
- Coordinator-gather (isend/irecv + deadline poll; point-to-point response, no world broadcast) → Task 4 ✓
- Per-step tags + drain of late sends; hard wall-clock cap → Task 4 ✓
- Directional A/B (same seed/config, wall-clock to K steps) → Tasks 5, 6 ✓
- Calibration (measured inner-step/gather → sim constants) + sim cross-check + REPORT → Task 7, 8 ✓
- torch in a gitignored venv, out of wheel/CI → Task 1 ✓
- Self-test (small world, direction-with-margin, evicted) → Task 6 ✓
- Committed results deliverable → Task 8 ✓
- Success criteria (real straggler faster; slow rank evicted; sim agrees) → Tasks 6, 8 ✓

**Placeholder scan:** none — every code step has complete code. Tasks 4/6/8 are explicitly flagged as multiprocess/timing work where the implementer RUNS and iterates; that is debugging guidance, not a placeholder (the success condition — the self-test passing / the ✅ verdict — is concrete).

**Type consistency:** `inner_steps(model, batch, h, lr, slow, slow_sleep)` and `apply_pseudo_grad(model, pg)` (Task 3) match their `diloco.py` call sites (Task 4). `Baseline`/`Straggler` with `step_open`/`record_arrival`/`resolve` (Task 2) match the coordinator's use (Task 4). The run-metrics dict keys (`wall_clock`, `inner_step_median`, `gather_median`, `sidelines`, `evictions`, `param_count`) produced in `diloco.run_rank` (Task 4) match their consumers in `run_ab.py` (Task 5), `test_harness.py` (Task 6), and `calibrate.py` (Task 7). `_pg_tag`/`_resp_tag` are used consistently. `cfg` keys are defined once in `default_cfg` (Task 5) and read in `diloco.py` (Task 4).

**Known modeling note (in-scope, documented):** the calibration's latency/bandwidth split is a coarse one-measurement fit (`build_scenario` treats gather as bandwidth-dominated); the cross-check is **directional**, so the exact split does not affect the verdict. This matches the spec's "directional, not absolute" success criterion.
