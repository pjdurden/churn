# Joiner-stall modeling — Design Spec

**Date:** 2026-06-05
**Status:** Approved design, pre-implementation
**Builds on:** the merged `churn-core` engine (Phase 1 + 2, on `master`).
**Part of:** v1.1 (credibility) — see `ROADMAP.md`. The other v1.1 items (PCCL calibration, real-stack
directional validation) are a separate sub-project, deferred (real PCCL is not pip-installable;
that work will use a `torch.distributed`/gloo harness run on real hardware).

## One-line thesis

Model the shared-state **fetch cost** a *late* joiner pays before it can participate, populate the
wired-but-unused `joiner_stall_time` metric, and admit joiners at **outer-step boundaries**
(DiLoCo-faithful) — closing a documented fidelity gap without disturbing the round/barrier logic.

## Background

Today every worker is an initial-cohort joiner at `t=0`: `seed_workers` schedules
`Op::JoinFetchComplete` directly at `join_at`, so a join is **instant** — no transfer latency, and
`Metrics::joiner_stall_time` is always 0. The network model already has `transfer_duration(bytes)`;
it is simply never used by the engine. In real DiLoCo, a joiner fetches shared state from a peer
(bandwidth-modeled) and "enters the outer step with zero pseudo-gradient so it doesn't stall the
swarm" — i.e. it joins at an outer-step boundary, not mid-round.

## Goals / non-goals

### Goals
- A late joiner (`join_at > 0`) pays a bandwidth-modeled state-fetch latency before it can join.
- `Metrics::joiner_stall_time` accumulates those fetch latencies.
- A joiner is admitted to membership at the next **outer-step boundary**, never mid-round, so
  `membership` is constant within a round and the barrier/quorum/`barrier_resolved` logic is untouched.
- Determinism preserved; existing baseline/straggler goldens byte-identical.

### Non-goals (out of scope, deferred)
- Pseudo-gradient normalization-by-participant-count correctness (needs real tensors).
- Re-sync of *sidelined* nodes that have drifted past a revision threshold (distinct from a fresh
  join; a `StragglerPolicy` concern for a later increment).
- The PCCL calibration / real-stack directional-validation harness (separate v1.1 sub-project).

## Success criteria
- A scenario with one late joiner yields `joiner_stall_time == transfer_duration(state_bytes)`.
- In the trace, `JoinFetchStarted` for that worker precedes its `WorkerJoined` by exactly
  `transfer_duration(state_bytes)`, and the worker appears in an `OuterStepResolved.participants`
  only from the round *after* its fetch completes.
- `cargo test --workspace` green; the two existing baseline goldens and the straggler golden are
  unchanged (initial-cohort path is byte-identical).
- Determinism property holds for a late-joiner scenario.

## Design

### Part 1 — fetch latency + metric

Introduce a fetch *start* step so the fetch has a modeled duration:

- **`Op::JoinFetchStart { id }`** (new): scheduled by `seed_workers` at `join_at` (replacing the
  direct `JoinFetchComplete` scheduling).
- **`Simulator::on_join_fetch_start(id)`**:
  - If `self.clock == Time::ZERO` (initial cohort — no shared state exists yet): schedule
    `Op::JoinFetchComplete { id }` at the current clock (instant; no cost, no event). This preserves
    today's behavior exactly.
  - Else (a true late joiner): `let dur = self.network.transfer_duration(self.scenario.state_bytes);`
    `self.metrics.joiner_stall_time += dur.0;` emit `Event::JoinFetchStarted { at: self.clock, id }`;
    schedule `Op::JoinFetchComplete { id }` at `self.clock.saturating_add(dur.0)`.
- **`Event::JoinFetchStarted { at, id }`** (new): added to the `Event` enum + its `at()` arm.

The gap between `JoinFetchStarted` (at `join_at`) and `WorkerJoined` (at `join_at + dur`) is the
joiner's stall; `joiner_stall_time` is the sum of these fetch latencies across late joiners.

### Part 2 — boundary entry (pending-joins)

A late joiner's fetch completing mid-round must not mutate `membership` mid-round.

- Add **`pending_joins: Vec<WorkerId>`** to `Simulator` (initialized empty).
- **`on_join_fetch_complete(id, policy)`** splits by phase:
  - **Initial cohort** (`self.clock == Time::ZERO`): admit immediately, exactly as today — activate,
    set heartbeat, `membership.insert`, schedule heartbeat tick, emit `WorkerJoined` +
    `WorkerActivated`, init `inner_progress`, schedule first inner step.
  - **Late joiner** (`self.clock > Time::ZERO`): emit `WorkerJoined` (the join is visible) and push
    `id` onto `pending_joins`. Do NOT touch `membership`, schedule no inner step yet. (Guard: if the
    worker isn't alive, skip — same as today.)
- **`on_collective_complete`** (the outer-step boundary), after advancing the round, **drains
  `pending_joins`**: for each pending `id` still alive, activate it, set `last_heartbeat`,
  `membership.insert`, schedule its heartbeat tick, emit `WorkerActivated`, init `inner_progress`,
  and schedule its first inner step for the new round. Then clear `pending_joins`.

Because membership only changes at boundaries (collective completion) and at instant t=0 admission,
no barrier is ever open when membership grows → the barrier/quorum/`barrier_resolved` invariants are
untouched. A joiner contributes starting the round after its fetch completes.

Refactor note: the per-worker admission steps (activate, heartbeat, membership.insert, emit
`WorkerActivated`, init progress, schedule inner step) are shared between the initial-cohort path and
the drain; extract a small private `admit_worker(id)` helper to keep both call sites DRY and `sim.rs`
readable (it is already the largest file).

### Determinism

`pending_joins` is drained in insertion order (a `Vec`); all scheduling uses logical time + the
existing `(time, seq)` queue. No new randomness, no maps in an ordering path. The determinism
property test gains a late-joiner scenario.

## File structure (created/modified)

```
crates/churn-core/src/event.rs    # modify: add JoinFetchStarted variant + at() arm
crates/churn-core/src/queue.rs    # modify: add Op::JoinFetchStart
crates/churn-core/src/sim.rs      # modify: pending_joins field; on_join_fetch_start;
                                  #         split on_join_fetch_complete; drain in
                                  #         on_collective_complete; admit_worker helper
crates/churn-core/tests/golden.rs # modify: add late_joiner golden + behavior assertion
crates/churn-core/tests/golden/late_joiner.jsonl   # new (generated, reviewed, committed)
crates/churn-core/tests/determinism.rs             # modify: cover a late-joiner scenario
scenarios/late_joiner.json        # new
```

## Testing strategy
- **Engine unit test** (`sim.rs`): a 3-worker cohort + 1 late joiner; assert `joiner_stall_time ==
  transfer_duration`, the `JoinFetchStarted`→`WorkerJoined` gap equals `transfer_duration`, the
  joiner is absent from the resolution of the round in flight at its fetch-complete and present in a
  later round's `OuterStepResolved.participants`.
- **Golden** `late_joiner.jsonl`: generated, inspected (must show `JoinFetchStarted` then a later
  `WorkerJoined`/`WorkerActivated`, and the joiner entering at a boundary), committed.
- **Determinism**: extend the proptest generator (or add a second property) to include a late joiner;
  two runs byte-identical.
- **Regression**: existing baseline goldens (`slow_node.jsonl`, `crash_evict.jsonl`) and the
  straggler golden (`straggler_persistent.jsonl`) MUST be unchanged — none use late joiners, and the
  `clock==0` path is byte-identical.

## Open questions / risks
- **A late joiner with no round ever completing** (e.g. it joins, but the swarm is stuck): it stays
  pending forever and never contributes. That is acceptable and correct (it mirrors "can't onboard
  into a dead swarm"); the horizon stop bounds the run.
- **Joiner joining after the target outer step is reached**: the run stops at the target, so a
  pending joiner scheduled past that point simply never drains. Fine — the scenario's `join_at` is
  chosen to land before the target so the behavior is exercised.
