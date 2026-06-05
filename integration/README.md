# integration/ — churn_bench: real DiLoCo benchmark

`churn_bench` is a real-code DiLoCo benchmark that trains a nanoGPT on TinyShakespeare using
multiple simulated workers, injects a straggler worker at a configurable slow factor, and
compares `BaselinePolicy` (always wait for all workers) against `StragglerPolicy` (sideline or
evict slow workers based on arrival-time quorum). The benchmark measures wall-clock time to a
target validation loss for each policy and reports the speedup. It is designed to validate the
direction and magnitude of the policy win seen in the churn simulator, on real tensors.

## Package layout

```
integration/
  churn_bench/
    config.py        — RunConfig dataclass; loads from a JSON scenario file
    policy.py        — BaselinePolicy and StragglerPolicy (backend-agnostic)
    transport.py     — Abstract Backend / Transport / Gather seam + codec helpers
    engine.py        — DiLoCo outer-loop logic (pseudo-grad averaging, Nesterov momentum)
    bench.py         — run_ab(): runs both policies against the same scenario, returns results
    report.py        — write_report(): writes headline.json, REPORT.md, and loss-curve plots
    __main__.py      — CLI entry point (python -m churn_bench)
    data.py          — TinyShakespeare downloader / DataLoader
    models/
      mlp.py         — Tiny MLP for fast smoke tests
      nanogpt.py     — nanoGPT (Karpathy-style transformer) for headline runs
    backends/
      local_inproc.py      — In-process threads + queues; used for smoke tests and CI
      gloo_single_node.py  — Real torch.distributed/gloo on a single node; used for headline runs
      torch_dist_multihost.py  — FUTURE: multi-host via torchrun (stub, not implemented)
      pccl.py              — FUTURE: Prime Intellect PCCL bridge (stub, not implemented)
  tests/             — pytest suite (29 tests)
  scenarios/
    smoke.json       — fast A/B: MLP, local_inproc backend, 4 outer steps
    headline.json    — real A/B: nanoGPT, gloo_single_node backend, 80 outer steps
  results/           — output artifacts (committed: calibration.json, generated: REPORT.md etc.)
  requirements.txt   — Python dependencies (CPU torch, etc.)
```

## Backend / Transport seam

All communication between the coordinator and workers goes through two abstract interfaces
defined in `transport.py`: `Transport` (per-rank send/receive) and `Gather` (coordinator-side
polling for worker arrivals). The policy and engine are entirely backend-agnostic — they call
only these interfaces and never touch `torch.distributed` or threading primitives directly.

The one concrete backend today is `gloo_single_node`, which spawns worker processes on a single
machine using `torch.distributed` with the gloo backend; it is used for headline runs. For fast
unit and smoke tests, `local_inproc` implements the same interfaces using in-process threads and
queues, with no subprocess overhead. `torch_dist_multihost` and `pccl` are documented stubs that
describe what a future implementation would need to satisfy — no code changes to the policy or
engine would be required to plug them in.

## How to run

**Setup (one-time):**

    cd integration
    python3 -m venv .venv
    .venv/bin/pip install --upgrade pip -r requirements.txt

**Fast local A/B (MLP, in-process, seconds):**

    cd integration && PYTHONPATH=. python -m churn_bench scenarios/smoke.json --out results/

**Headline nanoGPT A/B** (turnkey on a rented GPU — see [`RUNBOOK.md`](RUNBOOK.md)):

    bash integration/run_headline.sh        # venv + deps + run + sanity-check
    # or manually:
    cd integration && PYTHONPATH=. python -m churn_bench scenarios/headline.json --out results/headline/

The headline run trains a 6-layer nanoGPT to a target validation loss of 1.8. The nanoGPT model
**automatically uses CUDA when available** (the model and training batches move to the GPU; the
pseudo-gradients exchanged over the gloo collective stay on CPU, since gloo is a CPU backend), so on
a rented single-GPU node it completes in minutes. It also runs on CPU with no changes, just much
slower (several hours). On first run it downloads TinyShakespeare (~1 MB, SHA-256 verified) to
`integration/.data/`.
Output artifacts — `headline.json`, `REPORT.md`, and loss-curve plots — are written to
`results/`.

## How to test

    cd integration && PYTHONPATH=. pytest tests/

The suite (29 tests) covers config parsing, codec round-trips, policy logic, the engine,
model forward passes, data loading, report generation, the CLI, and a gloo smoke test. All
tests run on CPU. The headline scenario (real nanoGPT training loop to convergence) is
excluded from CI via `-k "not headline"`.
