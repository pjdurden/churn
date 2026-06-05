# Design — Real, Pluggable DiLoCo Benchmark (churn "real instance")

Date: 2026-06-05
Status: approved (brainstorming) → ready for implementation plan
Scope: sub-project #1 of the churn go-to-market track. The investor marketing site is a
**separate** spec, written later once this produces the headline number.

## 1. Goal & headline

Turn the existing `integration/` proof-of-concept (tiny MLP, 4 CPU procs, ~1.5× toy result, no
convergence tracking) into a **credible, real DiLoCo training benchmark** that produces an
investor-grade headline number on a recognizable model, and is **architecturally pluggable** to
larger / multi-host / real-PCCL backends in the future without rewriting the policy or the engine.

**Headline metric (the number the site will lead with):**

> Wall-clock time to reach a target validation loss, training a real nanoGPT with DiLoCo under an
> injected straggler — **`StragglerPolicy` vs. the wait-for-everyone `BaselinePolicy`**.
> `speedup = t_baseline / t_straggler` at equal target val-loss.

The claim is only credible if convergence is **preserved**, so the benchmark must also show both
policies reach the target loss and produce overlapping loss-vs-wall-clock curves (faster *and* not
worse). Speed alone is not the headline; "same quality, N× faster under churn" is.

### Success criteria
- A real nanoGPT (~10M params, char-level) trains to a target val loss under both policies on a
  single rented node (GPU or strong multi-core CPU), with an identical seed, data sharding, and
  straggler injection.
- The run emits: a machine-readable `headline.json` (the speedup + both wall-clocks + final losses),
  committed plots (loss-vs-wall-clock overlay, speedup bar, sideline/evict timeline), and a
  `REPORT.md` stating the number.
- The straggler policy's win reproduces the *direction* of the sim and the existing toy result, now
  on a real model with a convergence guarantee.
- The backend seam is real working code: one concrete backend (`gloo_single_node`) plus documented
  interface stubs for `torch_dist_multihost` / `pccl`, with the policy/engine importing **nothing**
  backend-specific.

## 2. Audience & framing

Audience is **investors**, not the OSS community (that comes after). Implications baked into the
design: the output is a *number + plots + a one-paragraph claim*, the model is *legible* (a GPT, not
an MLP), and the architecture visibly *scales* (the pluggable seam is the "this is real
infrastructure, not a demo" signal). This sandbox cannot run GPU/multi-host training: **we build and
unit-test here; the headline run executes on rented hardware** and its artifacts are committed back.

## 3. Architecture & module layout

Layered package under `integration/`; dependencies point **downward only**, and `policy` + `engine`
import nothing from `backends/` or `torch.distributed`.

```
integration/
  churn_bench/
    policy.py            # LEAF, backend-agnostic: Baseline / Straggler (moved from integration/policy.py)
    engine.py            # DiLoCo orchestration: inner→pseudo-grad→gather/resolve→apply,
                         #   + per-outer-step val-loss eval. Talks ONLY to Transport + Model.
    transport.py         # Backend / Transport / Gather ABCs  ← the swappable seam
    backends/
      __init__.py        # registry: name -> Backend factory
      gloo_single_node.py  # the ONE concrete backend now (ported coordinator-gather)
      local_inproc.py    # in-process threaded backend + fake transport (deterministic engine tests)
      # torch_dist_multihost.py, pccl.py → documented NotImplementedError stubs (YAGNI now)
    models/
      base.py            # Model ABC: inner_steps / apply_pseudo_grad / eval_loss / flat_params / numel
      mlp.py             # kept — fast path for tests/CI
      nanogpt.py         # real model, config-driven size (~10M default)
    data.py              # TinyShakespeare: download(+checksum), train/val split, per-rank shards, batches
    config.py            # dataclasses: RunConfig / ModelConfig / StragglerConfig / BackendConfig
    bench.py             # A/B driver: both policies, identical seed+data+injection, train to target loss
    report.py            # plots (matplotlib) + REPORT.md + headline.json
  scenarios/             # committed configs: headline.json (nanoGPT) + smoke.json (MLP, for CI)
  results/               # committed: loss curves (csv/json), plots (png), REPORT.md, headline.json
  tests/                 # ported policy tests + model/data/engine unit tests + gloo smoke
  README.md
  requirements.txt
```

**Invariant (enforced by imports + a test):** `engine.py` and `policy.py` depend only on the
`Transport`/`Model` interfaces. Swapping single-node-gloo for a multi-host/PCCL backend = a new file
in `backends/` + a config change, zero edits to policy/engine/bench. A unit test asserts
`policy`/`engine` modules do not import `torch.distributed` or `backends`.

## 4. The pluggable seam

Two interfaces. The *hard* logic (deadline polling, quorum, resolve) lives once in the
backend-agnostic engine; backends only move bytes and report arrival timing.

```python
class Backend(ABC):
    # spawn the world (N local procs now; torchrun/multi-host later); each worker builds a
    # Transport and calls entry(transport); return the coordinator's Result.
    def launch(self, entry: Callable[[Transport], Result], cfg: RunConfig) -> Result: ...

class Transport(ABC):
    def rank(self) -> int
    def is_coordinator(self) -> bool
    def barrier(self) -> None
    def shutdown(self) -> None
    # worker side:
    def send_pseudograd(self, step: int, pg: Tensor) -> None
    def recv_response(self, step: int, numel: int) -> Tensor      # OPAQUE payload
    # coordinator side:
    def open_gather(self, step: int, members: list[int], numel: int) -> "Gather"
    def send_response(self, step: int, rank: int, payload: Tensor) -> None

class Gather(ABC):                                                # one outer step's collection
    def poll(self) -> list[tuple[int, float]]                     # newly-arrived (rank, arrival_offset_s)
    def buffer(self, rank: int) -> Tensor                         # that rank's received pseudo-grad
    def drain(self, ranks: list[int], cap: float) -> None         # wait out stragglers after resolve
```

**Ownership split:**
- **Engine** owns outer-step orchestration: calls `open_gather`, runs the deadline/quorum loop
  against `policy`, averages participants, and builds response tensors. The `[flag, update…]`
  **semantics** (1.0 apply / 0.0 sideline / −1.0 evict) live in the engine; the transport ships those
  tensors as opaque fixed-size payloads.
- **Transport** owns the wire + **arrival timing** (it timestamps recv completion — arrival timing is
  a network property, so it belongs in the backend that owns the network).
- **Straggler injection** is a *scenario* concern the engine applies during inner steps (which rank
  is slow, how slow) — never the transport — so injection is identical across backends.

Backend-agnostic coordinator loop (lives in `engine.py`, written once):

```python
gather = transport.open_gather(step, members, P)
deadline = policy.step_open(members, now); arrived = [coord]; policy.record_arrival(coord, 0.0)
while True:
    for (r, off) in gather.poll(): arrived.append(r); policy.record_arrival(r, off)
    if all_here or (deadline_passed and policy.quorum_met(arrived, members)): break
    if over_hard_cap: raise TimeoutError(...)        # deadlock guard, never silent partial-resolve
participants, evict = policy.resolve(arrived, members)
update = average(own_pg, [gather.buffer(r) for r in participants])
for r in others: transport.send_response(step, r, encode(r, update, participants, evict))
gather.drain(missing, cap)
```

`GlooSingleNode` implements `Backend.launch` via `mp.spawn` + tcp init, and `Gather` via the
already-debugged per-rank blocking-recv threads + `Event` polling (carrying over the `irecv`-quirk
workaround and hard-cap guards from today's `diloco.py`). `LocalInProc` runs ranks as threads with an
in-memory transport for fast deterministic engine tests.

## 5. Model, data, convergence

**Model (`models/nanogpt.py`).** A standard char-level GPT (decoder-only transformer), config-driven
size; default ~10M params (`n_layer=6, n_head=6, n_embd=384, block_size=256`, vocab = unique chars
≈ 65). Implements the `Model` ABC:
- `inner_steps(batch_iter, H, lr, inject) -> pseudo_grad`: run H local AdamW steps, return the
  flattened parameter delta `θ_after − θ_before` (the DiLoCo pseudo-gradient). `inject` carries the
  straggler slowdown (a proportional `sleep` on slow ranks so the effect is deterministic and
  hardware-independent).
- `apply_pseudo_grad(update)`: the **outer optimizer** — SGD with Nesterov momentum on the averaged
  pseudo-gradient (the real DiLoCo recipe; momentum configurable, default 0.9). Simple averaging is a
  config option for parity with today's harness.
- `eval_loss(val_batches) -> float`, `flat_params()`, `numel()`.

**Data (`data.py`).** TinyShakespeare (~1.1 MB, public), downloaded once with a checksum guard.
Char-level encode; deterministic train/val split. **Per-rank training shards** (disjoint slices) so
averaging pseudo-gradients is meaningful (authentic DiLoCo data-parallelism); the val set is shared.
All randomness seeded.

**Convergence tracking.** Each outer step the coordinator evaluates val loss on a fixed val batch
set and records `(wall_clock_s, outer_step, val_loss)`. Because every participant applies the same
averaged global update at each outer boundary, all live models stay in sync — the coordinator's model
is the canonical one to evaluate. The recorded series per policy is the loss-vs-wall-clock curve.

## 6. Benchmark driver, metric, outputs

**`bench.py`.** Runs the **same** scenario (seed, data shards, straggler injection, model init) under
both policies — sequentially, each via `backend.launch(engine.run_rank, cfg)` — and trains each until
`val_loss <= target` or `max_outer_steps` (DNF). It asserts both runs saw identical seed/data/
injection before comparing (no accidental apples-to-oranges).

**Outputs (committed under `results/`):**
- `headline.json` — `{target_loss, baseline:{wall_s, outer_steps, final_loss, reached}, straggler:{…},
  speedup, sidelines, evictions, hardware, model, scenario}`.
- `loss_vs_walltime.png` — both curves overlaid, target-loss line, the speedup annotated.
- `speedup_bar.png` — baseline vs straggler wall-clock-to-target.
- `timeline.png` — arrival offsets per outer step with sideline/evict markers.
- `REPORT.md` — the one-paragraph claim + the table + plots, regenerated from `headline.json`.

If a policy does not reach the target within `max_outer_steps`, the report says **DNF** explicitly
rather than fudging a partial number.

## 7. Scenarios & injection

A scenario (JSON, in `scenarios/`) sets world size, model/data config, `H`, lr, outer optimizer,
target loss, `max_outer_steps`, hard cap, and the injection: `slow_rank`, `slow_factor`, plus
optional `crash`/`leave`/`restore` injects (reusing the sim's vocabulary). Default **headline
scenario**: 4 ranks, rank 3 persistently 10× slow → sidelined twice then evicted. **Smoke scenario**:
MLP, 4 ranks, 2–3 outer steps — for CI.

## 8. Error handling
- **Deadlock guard:** every wait is bounded by a hard cap; on breach the engine **raises** (never
  silently resolves a partial/invalid step) — carried over from today's harness.
- **Determinism:** all seeds fixed; data download checksum-verified; an assert guarantees both
  policies run on byte-identical data/seed/injection.
- **DNF, not fudge:** a policy that misses the target within budget is reported as DNF.
- **Backend faults:** a worker process that dies surfaces as a launch error with its rank/traceback,
  not a hang (the hard cap backstops it).

## 9. Testing
- **Unit (fast, in CI, CPU):** policy (ported tests), model shapes/inner-step on MLP + a *tiny*
  nanoGPT, data split/shard/batch determinism, and the **engine** driven over `LocalInProc` (fake
  transport, threads) — deterministic, no gloo. Plus the import-invariant test (§3).
- **Integration smoke (in CI, CPU):** MLP + `gloo_single_node`, both policies, asserts straggler
  reaches the (loose) target no slower than baseline and the slow rank is sidelined→evicted.
- **Headline run (NOT in CI — rented hardware):** nanoGPT to target loss; produces the committed
  `results/` artifacts. A `make headline` / single command runs it; the README documents expected
  runtime + rough cost on a single GPU node.

## 10. What runs where
- **Here (sandbox):** build everything; run all unit + MLP-gloo smoke tests; optionally a few-step
  nanoGPT CPU sanity check (not the full run).
- **Rented node (user):** the full nanoGPT headline run → commit `results/`. The design assumes a
  single node now; the seam keeps multi-host a future backend, not a rewrite.

## 11. Out of scope / YAGNI (deferred)
- The `torch_dist_multihost` and `pccl` backends (interface stubs only now).
- Geo-distribution, real WAN conditions, a config DSL, distributed/streaming data loaders.
- The investor website (sub-project #2 — its own spec, after the number exists).
- Pseudo-gradient normalization-by-participant-count correctness and sidelined-node re-sync (tracked
  deferred items from the core project).

## 12. Open questions
None blocking. Target val-loss value and exact nanoGPT size for the headline will be tuned on the
first rented run (cheap to adjust; they live in the scenario config, not the code).
