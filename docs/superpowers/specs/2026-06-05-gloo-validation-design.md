# Real-code validation + calibration harness (torch/gloo) — Design Spec

**Date:** 2026-06-05
**Status:** Approved design, pre-implementation
**Part of:** v1.1 (credibility) — the second, heavier sub-project (the first, joiner-stall, is merged).
**Builds on:** the merged `churn` engine + `StragglerPolicy` (Phase 2) and the Python wheel.

## One-line thesis

Turn "compelling in-sim" into "directionally validated on real code": a minimal `torch.distributed`+gloo
DiLoCo loop (CPU, 2–4 processes) with one artificially-slowed rank, run under the *same two policies*
the simulator models, confirming the sim's predicted wall-clock win reproduces on real tensors — and
extracting timing constants that close the loop back to the sim.

## Why this exists

The simulator's headline result (`StragglerPolicy` ~4.6× faster than baseline) is a *relative, in-model*
number. Its credibility gap is **fidelity**: the timing/bandwidth model is uncalibrated and the policy
has never run against real code. Real PCCL is not pip-installable (the `pccl` PyPI name is a `0.0.0`
placeholder; `prime-diloco` is absent), but `torch` (CPU) is — so a minimal `torch.distributed`/gloo
DiLoCo loop is a faithful, fully-reproducible substitute for *directional* validation. This is the
single highest-impact step toward credibility.

## Goals / non-goals

### Goals
- A real DiLoCo loop over gloo: `H` local SGD steps → an outer pseudo-gradient exchange, with one rank
  artificially slowed.
- The same two policies the sim models — **Baseline** (wait for everyone) and **Straggler** (adaptive
  deadline + partial-participation quorum + graduated sideline/evict) — sharing one coordination
  mechanism, so the A/B isolates the policy.
- A directional A/B: same seed + slowed-rank config, measure wall-clock-to-K-outer-steps + utilization
  for both policies.
- Calibration: extract measured inner-step compute time and outer-step communication time, write them to
  `calibration.json`, feed them into a sim scenario, run the Rust `ab_compare`, and confirm the sim's
  predicted *direction* matches the measured *direction* — committing a short `REPORT.md`.

### Non-goals
- Real PCCL (not installable), GPUs, model **quality/convergence** claims, perf benchmarking.
- CI integration — this is `integration/`, out of the core wheel and the `cargo`/`pytest` CI; run on demand.
- Absolute-number matching — validation is **directional**, with margin (wall-clock is inherently noisy).

## Architecture

A new top-level `integration/` directory (out of the Cargo workspace and the `churn` wheel). torch lives
in a separate, gitignored venv.

```
integration/
├─ README.md                 # how to set up + run (torch CPU venv, run_ab, self-test)
├─ requirements.txt          # torch (CPU build) pin
├─ diloco_worker.py          # per-rank loop: tiny MLP, H inner SGD steps, slowdown, gather outer step
├─ coordinator.py            # rank-0 gather/deadline/quorum/sideline/evict; Baseline + Straggler policy
├─ run_ab.py                 # spawn the world twice (baseline, straggler), collect wall-clock/utilization
├─ calibrate.py              # map measured timings → sim constants; run the Rust ab_compare; emit REPORT
├─ test_harness.py           # fast self-test (small world, exaggerated slowdown): straggler < baseline
└─ results/                  # COMMITTED outputs (the deliverable)
   ├─ calibration.json
   └─ REPORT.md
```

### The coordination mechanism — coordinator-gather (why, not dynamic subgroups)

Plain gloo has a **fixed world**; `dist.new_group(...)` is itself a world-collective that blocks on the
slow rank, so a straggler cannot be dynamically dropped from an all-reduce. The harness therefore avoids
dynamic subgroups and uses a **coordinator-gather**:

- **Rank 0 is the membership coordinator.** Each outer step, every worker runs `H` local SGD steps,
  computes its pseudo-gradient (parameter delta), and `isend`s it to rank 0 (non-blocking point-to-point;
  gloo supports `isend`/`irecv`).
- Rank 0 posts an `irecv` per worker and **polls `req.is_completed()` against a soft deadline** (wall-clock).
  It averages whichever pseudo-gradients arrived, then **sends the averaged update point-to-point to the
  participants only** (`isend` per participant — NOT a world `broadcast`, which would re-block on a
  sidelined/evicted rank). Participants apply it and proceed; a sidelined rank receives nothing that step.

Both policies run through this *same* gather, so the A/B isolates the **policy**:

- **Baseline** — no deadline: rank 0 waits for **all** workers (blocks on the slow rank → reproduces
  "one slow node drags the round").
- **Straggler** — a deadline computed exactly as the Rust `StragglerPolicy` does
  (`deadline = median + k·MAD` over a rolling window of per-rank arrival offsets; cold-start = no
  deadline). At the deadline, if a quorum fraction `q` of ranks arrived, resolve with those, **sideline**
  late ranks for this step, and track **consecutive sidelines → evict** a persistently-slow rank (stop
  posting/awaiting its `irecv`). A direct Python port of the Rust policy.

The averaged update is over the **actual participant subset** (correct participant-count normalization),
so sidelining is numerically real — though convergence/quality is explicitly out of scope.

### Workload
A tiny MLP (e.g. 2-layer, small hidden dim) on synthetic data, seeded for reproducible training. The
slowed rank adds a fixed per-inner-step `time.sleep(slow_factor × base_step)`. World size 4 (3 fast + 1
slowed), `H`, `k=3`, `q=0.75`, `M=3` mirror the sim's `persistent_straggler` scenario for a like-for-like
comparison.

## Data flow / outputs

1. `run_ab.py` spawns the world (via `torch.multiprocessing.spawn`) twice — Baseline then Straggler — on
   the same seed + slowed-rank config. Each run reports: wall-clock to K outer steps, per-rank inner-step
   time, outer-step gather time, sideline/evict counts.
2. `calibrate.py` writes `results/calibration.json` (measured `inner_step_mean`, `base_latency`,
   `bandwidth_bpus` derived from gather time vs bytes), constructs a calibrated sim scenario, runs the
   Rust `ab_compare` (via the `run-scenario --compare` CLI or the `churn` wheel), and writes
   `results/REPORT.md` tabulating: real baseline-vs-straggler (wall-clock, utilization, evicted?), the
   calibrated-sim prediction, and a ✅/❌ on "directions agree."

## Error handling
- A hung/deadlocked gather (e.g. a bug in the deadline polling) must not hang forever: rank 0's poll loop
  has a hard wall-clock cap (well above the soft deadline) after which it errors out clearly.
- `run_ab.py` sets a per-run timeout; on timeout it reports the failure rather than hanging the suite.
- Missing torch → `requirements.txt` + README make setup explicit; scripts fail with a clear "install the
  integration venv" message if `import torch` fails.

## Testing
- `test_harness.py`: a fast self-test (world 2–3, few outer steps, exaggerated slowdown) asserting the
  harness runs end-to-end and **straggler wall-clock < baseline wall-clock by a clear margin** (direction
  only) and that the slow rank is sidelined/evicted. Run via the integration venv (`python test_harness.py`),
  not the cargo/pytest CI.
- The Rust/Python core suites are untouched (this lives entirely in `integration/`).

## Success criteria
- The **real** straggler run finishes in less wall-clock than the **real** baseline run (same seed/config).
- The persistently-slow rank is sidelined then evicted in the real run.
- The **calibrated sim** `ab_compare` predicts the same direction.
- `results/REPORT.md` records all three with a ✅.

## Open questions / risks
- **Timing noise:** wall-clock with real `sleep`s is noisy; mitigated by choosing a slowdown large enough
  that the direction is robust, and asserting direction-with-margin (never exact numbers).
- **gloo point-to-point semantics:** `isend`/`irecv` completion polling must be correct so the deadline is
  honored without blocking; the hard cap guards against polling bugs.
- **Stale sends from sidelined ranks:** a late rank's pseudo-gradient `isend` still completes eventually.
  Use a **per-outer-step message tag** so a stale send can never alias a future step's `irecv`, and have
  rank 0 drain/discard outstanding `irecv`s from sidelined ranks (under the hard cap) before the next step.
- **Divergence of sidelined ranks:** a sidelined rank gets no averaged update that step, so its params
  drift; this is irrelevant to the *timing* result (and the persistently-slow rank is evicted after `M`),
  and convergence/quality is explicitly out of scope.
- **Environment portability:** developed/run on this 12-CPU Linux box; the README documents the venv setup
  so it reproduces on the user's hardware. torch CPU wheel (~0.5 GB) installs into a gitignored venv.
