# churn — Design Spec

**Date:** 2026-06-04
**Status:** Approved design, pre-implementation
**Working name:** `churn` (placeholder)

## One-line thesis

PRIME/PCCL already handle *dead* nodes in decentralized DiLoCo training; nobody handles
*slow-but-alive* nodes, and nobody can reproduce membership chaos deterministically. Build
the reproducible testbed, then use it to build and prove the missing straggler policy.

## Background & motivation

Decentralized training over the public internet has crossed from vaporware to real-but-small.
Prime Intellect's stack (the `prime-diloco` framework + `PCCL`, the Prime Collective
Communications Library) is the current leader in permissionless training. Investigation of those
repos shows the *basic* elastic-membership plumbing already exists and works:

- `ElasticDeviceMesh` resizes process groups on join/leave without a cold restart.
- Dead-node detection via heartbeat + a best-effort "deathrattle".
- Mid-training onboarding: peer-hosted HTTP checkpoint servers from `/dev/shm`; joiners skip
  inner steps and enter the outer step with zero pseudo-gradient so they don't stall the swarm.

What is **genuinely under-served**:

1. **Stragglers — alive but slow.** Explicitly unaddressed in both PRIME and PCCL. The only
   tools are retry-on-failure and dead-node eviction. No per-peer adaptive deadline, no
   partial-participation outer step, no slow-node sidelining. A slow-but-alive node drags the
   whole DiLoCo round.
2. **No deterministic churn/fault simulation or chaos-test harness.** Absent in both repos;
   their test suite needs real GPUs (≥2). There is no way to deterministically reproduce a
   partition, a crash mid-collective, or a slow-node scenario.

The second gap is the unlock for a solo engineer with no global GPU fleet: the missing thing
needs *no GPUs to build*, and it is exactly what makes the straggler feature testable.

## Goals / non-goals

### Goals
- **Phase 1 (ships standalone):** a deterministic discrete-event simulator of elastic-membership
  training. Same seed + same scenario → byte-identical event trace. Models join / graceful-leave
  / crash / slow / network-partition over a configurable latency–bandwidth model, with a
  **baseline policy that mirrors PRIME/PCCL today** (heartbeat dead-eviction + retry; stragglers
  block the barrier). Emits metrics + a full event trace.
- **Phase 2 (the missing feature):** a **straggler-aware round policy** (adaptive per-round
  deadline, partial-participation outer step with quorum, graduated slow-node response), built and
  A/B'd against baseline *in the simulator*.

### Non-goals (YAGNI)
- Not simulating gradient math or model quality — we model **time, membership, and coordination**,
  not tensors.
- Not a new training framework, collective library, network layer, or token/credits system.
- Phase 1 does **not** predict absolute throughput — it is for **policy logic and relative
  comparison**, deliberately.

### Explicitly deferred to v1.1 (fast-follow)
- The thin **real-PCCL integration bridge**.
- **Pseudo-gradient normalization-by-participant-count** correctness. In the pure simulator there
  are no real tensors, so partial-participation is only a membership/timing decision; the
  normalization correctness is only exercised against real code, so it rides along with the
  real-PCCL fast-follow.

## Success criteria
- **P1:** a partition/crash/slow scenario is reproducible to an identical trace across runs; the
  baseline policy reproduces the known "one slow node drags the round" pathology.
- **P2:** the straggler policy shows a measurable utilization / wall-clock improvement over
  baseline under slow-node scenarios *in sim*.
- **v1.1 (fast-follow):** the real-PCCL integration reproduces the *directional* win on 2–4 local
  processes.

## Architecture

Single Cargo workspace + a Python package:

```
churn/
├─ crates/
│  ├─ churn-core/        # deterministic simulation engine (pure Rust)
│  └─ churn-py/          # PyO3 bindings → published as the `churn` Python wheel (maturin)
├─ python/churn/         # thin Python layer: scenario builders, metrics dataclasses, plotting
├─ scenarios/            # declarative scenario files (the reproducible chaos library)
└─ integration/          # v1.1 real-PCCL bridge (kept out of the core wheel and default CI)
```

### `churn-core` — the engine

Single-threaded discrete-event simulator. One logical clock, one event queue ordered by
`(time, seq_id)` — no wall-clock, no threads, all randomness from a seeded `ChaCha8Rng`. Same
seed + scenario ⇒ identical trace. **Determinism is an invariant, not a feature.**

Core entities:
- **`Worker`** — lifecycle (`Joining | Active | Slow | Crashed | Left`), a per-inner-step duration
  sampler, a heartbeat clock.
- **`Membership`** — current participant set; resizes on join/evict; exposes the quorum the round
  policy reasons over.
- **`Network`** — pairwise latency + bandwidth model; can impose **partitions** (membership splits
  into groups that cannot deliver messages).
- **`Round`** — the DiLoCo structure: `H` inner steps → an **outer-step barrier** (all current
  members must arrive) → a modeled collective whose duration scales with membership size and the
  bandwidth model. Joiners first fetch shared state from a peer (bandwidth-modeled) and enter the
  outer step with zero pseudo-gradient.
- **`Heartbeat`** — periodic; missed-threshold ⇒ eviction (mirrors PRIME).

### The key seam — `Policy` trait

Everything pluggable lives behind one interface; the engine owns time/membership/network/events,
the policy owns *only* the decisions.

```rust
trait Policy {
    fn on_barrier_open(&mut self, m: &Membership, clock: Time) -> BarrierPlan;   // deadline? quorum?
    fn on_member_arrived(&mut self, id: WorkerId, clock: Time) -> Option<Action>;
    fn on_heartbeat_miss(&mut self, id: WorkerId) -> Action;                     // evict? sideline?
    fn on_deadline(&mut self, arrived: &[WorkerId], m: &Membership) -> RoundResolution;
}
```

- `BaselinePolicy` (phase 1) reproduces PRIME today: barrier waits for everyone, dead nodes
  evicted by heartbeat, stragglers block.
- `StragglerPolicy` (phase 2) is a second `impl` A/B'd in the identical harness.

This trait is *the* architectural boundary — it makes phase 2 a drop-in and keeps engine and
policy independently testable.

### `churn-py` / Python layer

PyO3 exposes `Simulator`, `Scenario`, `Policy` registration, and `run() -> (Metrics, Trace)`.
Scenarios are authored in Python builders or loaded from `scenarios/*.toml`; metrics return as
dataclasses; trace is a list of typed events for golden-file assertions and plotting.

### Outputs
- **`Metrics`** — wall-clock to K outer steps, compute utilization %, stall time attributed to
  stragglers vs joiners, eviction count.
- **`Trace`** — a full ordered list of typed events; the golden-test artifact and the thing diffed
  between policies.

## The straggler policy (phase 2)

Three graduated mechanisms, all expressed through the `Policy` trait so the engine does not change:

1. **Adaptive per-round deadline.** On barrier open, compute a soft deadline from the live arrival
   distribution: `deadline = median_arrival + k · MAD` (median absolute deviation, robust to
   outliers). Set via `BarrierPlan` in `on_barrier_open`. Replaces "wait for the slowest, forever."
2. **Partial-participation outer step with quorum.** At the deadline, if a quorum fraction `q`
   (e.g. ≥ 0.75 of current membership) has arrived, resolve the round with just those participants;
   late-but-alive nodes are **sidelined for this round, not evicted**. Sidelined nodes re-sync
   shared state next round if they have drifted past a revision threshold. (Pseudo-gradient
   normalization correctness is deferred to v1.1 — see Non-goals.)
3. **Graduated slow-node response.** Track consecutive sidelines per worker. Transient slow
   (1 round) → rejoin freely. Persistently slow (≥ M consecutive sidelines) → evict, same path as
   a dead node. This is the missing middle between PRIME's binary "alive vs dead."

A/B'd against `BaselinePolicy` on the *same* seeds and scenarios; the win is the
utilization / wall-clock delta under slow-node scenarios.

## Validation / fidelity strategy

The one real risk in this approach is sim ≠ real. Mitigated in three layers, cheapest first:

- **Calibration:** measure inner-step time, heartbeat timing, and shared-state transfer bandwidth
  from a handful of small local PCCL runs (CPU/gloo, 2–4 processes), and fit the engine's
  timing/bandwidth model to them. Documented as calibration constants, not magic numbers.
- **Golden traces:** every scenario has a committed expected event-trace; CI fails on any
  nondeterminism or unintended drift.
- **Real integration (`integration/`, v1.1):** implement `StragglerPolicy` in a minimal real
  prime-diloco/PCCL loop with artificially-slowed workers; confirm the **direction** of the sim's
  predicted win reproduces on real code. Scoped to *directional* validation, not absolute-number
  matching.

## Testing strategy
- `churn-core`: unit tests per entity; **property tests** (proptest) for the determinism invariant
  — random seeds/scenarios must produce identical traces across two runs.
- Policy tests: scenario-driven golden-trace assertions; baseline reproduces the "one slow node
  stalls the round" pathology, straggler policy does not.
- `churn-py`: smoke tests that the wheel builds (maturin) and a scenario runs end-to-end.
- `integration/` (v1.1): kept out of the wheel and out of default CI (needs the PCCL toolchain);
  run on demand.

## Open questions / risks
- **Sim fidelity** is the headline risk; addressed by the calibration + directional-validation
  strategy above, and bounded by the explicit non-goal of not predicting absolute throughput.
- **Adoption** depends on the PRIME ecosystem caring; mitigated by phase 1 being independently
  useful (a zero-GPU reproducible testbed for membership/fault logic) regardless of upstream uptake.
- **Modeling drift:** the baseline policy must faithfully mirror PRIME/PCCL behavior or the A/B is
  meaningless; the calibration runs and golden traces are the guardrail.
