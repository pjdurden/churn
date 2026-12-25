# churn

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20574905.svg)](https://doi.org/10.5281/zenodo.20574905)

A deterministic, zero-GPU discrete-event **simulator of elastic-membership DiLoCo-style training** —
plus a **straggler-aware membership policy** that handles the slow-but-alive nodes existing
decentralized-training stacks don't.

> **What it models:** time, membership, and coordination — *not* tensors or gradient math. It is a
> testbed for **policy logic and relative comparison**, deliberately not an absolute-throughput
> predictor.

## Why

Decentralized training over the public internet (e.g. Prime Intellect's `prime-diloco` + `PCCL`)
already handles **dead** nodes — heartbeat eviction, elastic join/leave, mid-training onboarding.
Two things are under-served:

1. **Stragglers — alive but slow.** A single slow-but-alive node drags the whole DiLoCo round.
   OpenDiLoCo can skip slow peers after a fixed timeout (600 s by default) or not wait at all; `churn`
   studies an adaptive deadline with a quorum and a graduated slow-node response.
2. **No deterministic churn/fault testbed.** Reproducing a partition, a crash mid-collective, or a
   slow-node scenario requires real GPUs and is non-deterministic.

`churn` builds the reproducible testbed first, then uses it to build and compare a
straggler policy.

## Highlights

- **Deterministic engine.** One logical clock, a `(time, seq)`-ordered event queue, all randomness
  from a seeded `ChaCha8Rng`. Same seed + scenario ⇒ **byte-identical** event trace. Enforced by a
  property test and committed golden traces.
- **Pluggable `Policy` seam.** The engine owns time/membership/network/events; a policy owns only the
  round decisions.
  - `BaselinePolicy` is a wait-for-everyone barrier: dead nodes evicted by heartbeat, stragglers
    block. It has no timeout, so it is a pessimistic stand-in for stacks that do.
  - `StragglerPolicy` adds an **adaptive per-round deadline** (`median + k·MAD` over a rolling
    arrival-offset history), **partial-participation quorum** with sidelining, and a **graduated
    slow-node response** (transient slow → rejoin; persistently slow → evict).
- **A/B harness.** Run the *same* scenario + seed under both policies and measure the delta.
- **Python wheel.** Build scenarios, run, and compare from Python — Rust does the work.

### Headline result

On a persistent-straggler scenario (4 workers, one 10× slow), `StragglerPolicy` vs `BaselinePolicy`:

| metric        | baseline | straggler |
|---------------|---------:|----------:|
| wall-clock    | 92,050 µs | 20,053 µs |
| barrier utilization | 0.33 | 0.60 |
| worker contributions merged | 20 | 16 |
|               |          | **4.59× faster** |

Baseline blocks on the straggler every round; the straggler policy sidelines it twice, then evicts it.
Barrier utilization is worker-time computing over worker-time computing or waiting at the barrier.

**This is time to 5 outer steps, not time to equal work or equal loss.** The straggler run merges 16
worker updates where the baseline merges 20, so per merged update the gain is 3.67×. The ratio also
follows from the scenario. Varying one input at a time (default policy config, 4 workers, one straggler,
5 outer steps, no jitter unless stated):

| change | speedup | per merged update |
|--------|--------:|------------------:|
| headline scenario | 4.59× | 3.67× |
| straggler 2× slow instead of 10× | 1.66× | 1.33× |
| 2 outer steps / 200 outer steps | 2.34× / 8.94× | 2.05× / 6.72× |
| 1 MB state instead of 100 bytes (10 bytes/µs link) | 1.14× | 0.91× |
| 3 workers, one slow | 1.00× | 1.00× |
| 2 of 4 slow, or 3 of 8 slow (50 steps) | 1.00× | 1.00× |
| 50 steps, ±200 µs jitter, 20 seeds | 6.99× (4.26 to 7.93) | 5.31× |

The policy gives nothing once more than a quarter of the swarm is slow, because the default quorum of
0.75 is never met without the stragglers. The model has no loss curve, so it cannot say whether
dropping updates costs convergence.

## Layout

```
crates/
  churn-core/   # the deterministic simulation engine (pure Rust)
  churn-py/     # thin PyO3 bindings → the `churn` Python wheel (maturin)
python/churn/   # pure-Python package: scenario builders, typed results, run()/compare()
scenarios/      # declarative scenario files (the reproducible chaos library)
docs/superpowers/  # design specs + implementation plans
```

## Quickstart — Rust

```bash
# Run a scenario under the baseline policy (trace → stdout, metrics → stderr)
cargo run -p churn-core --bin run-scenario -- scenarios/persistent_straggler.json

# A/B the same scenario under baseline vs straggler and print the metrics delta
cargo run -p churn-core --bin run-scenario -- --compare scenarios/persistent_straggler.json
```

Use the library directly:

```rust
use churn_core::{Scenario, Simulator, StragglerPolicy, StragglerConfig};

let scenario = Scenario::from_json(&std::fs::read_to_string("scenarios/persistent_straggler.json")?)?;
let mut sim = Simulator::new(scenario);
let mut policy = StragglerPolicy::new(StragglerConfig::default());
sim.run(&mut policy);
println!("{:?}", sim.metrics());
```

## Quickstart — Python

The wheel is built with [maturin](https://www.maturin.rs/):

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install maturin
maturin develop            # build + install `churn` into the venv
```

```python
import churn

sc = churn.Scenario(
    seed=42, inner_steps=2, target_outer_steps=5, horizon=5_000_000,
    heartbeat_period=1000, heartbeat_miss_threshold=5,
    base_latency=100, bandwidth_bpus=10, state_bytes=100,
    workers=[churn.WorkerSpec(id=i, join_at=0, inner_step_mean=1000, inner_step_jitter=0)
             for i in range(4)],
    injects=[churn.Slow(id=3, at=0, factor=10)],
)

res = churn.run(sc, churn.Straggler(churn.StragglerConfig(quorum=0.75)))
print(res.metrics.wall_clock, res.metrics.utilization())
print(len(res.trace), "events")          # trace is a list of typed Event objects

ab = churn.compare(sc, churn.StragglerConfig())
print(f"{ab.wall_clock_speedup:.2f}× faster, +{ab.utilization_gain:.3f} utilization")

# or load a committed scenario
churn.Scenario.from_file("scenarios/persistent_straggler.json")
```

Build a release wheel with `maturin build --release` (output under `target/wheels/`).

## Scenarios

A scenario is declarative JSON — the reproducible workload. Workers have per-inner-step timing;
timed `injects` model membership/fault events (`Crash`, `Leave`, `Slow`, `Restore`, `Partition`,
`ClearPartition`). Example (`scenarios/persistent_straggler.json`):

```json
{
  "seed": 42,
  "workers": [ {"id": 0, "join_at": 0, "inner_step_mean": 1000, "inner_step_jitter": 0}, ... ],
  "injects": [ {"op": "Slow", "id": 3, "at": 0, "factor": 10} ],
  "inner_steps": 2, "target_outer_steps": 5, "horizon": 5000000,
  "heartbeat_period": 1000, "heartbeat_miss_threshold": 5,
  "base_latency": 100, "bandwidth_bpus": 10, "state_bytes": 100
}
```

A **crash** is a *silent* death — the worker keeps its membership slot until the heartbeat monitor
detects the silence and evicts it (mirroring PRIME). A graceful **leave** removes it immediately.

## Testing

```bash
cargo test --workspace        # engine unit tests + determinism property test + golden traces
cargo clippy --workspace --all-targets -- -D warnings
maturin develop && pytest python/tests/   # Python smoke tests (build + end-to-end + determinism)
```

Determinism is an invariant, not a feature: a proptest asserts identical traces across runs, and
golden traces guard against drift (and demonstrate the baseline "one slow node drags the round"
pathology that the straggler policy avoids).

## Status & roadmap

- ✅ **Phase 1** — deterministic engine + `BaselinePolicy` + CLI + golden traces.
- ✅ **Phase 2** — `StragglerPolicy` + A/B harness (the headline win above).
- ✅ **Python wheel** — `churn` bindings + scenario builders + `run()`/`compare()`.
- ✅ **Joiner-stall modeling** — late joiners pay a bandwidth-modeled state fetch (`joiner_stall_time`).
- ✅ **Real-stack validation** — a `torch.distributed`/gloo DiLoCo harness (`integration/`) runs both
  policies on real code; the sim's straggler win **reproduces directionally**, at a much smaller
  1.32× in the committed run against 5.5× in the sim calibrated to it (see
  [`integration/results/REPORT.md`](integration/results/REPORT.md)).
- ✅ **CI gate** — GitHub Actions runs `cargo test`/`clippy`, the determinism proptest, golden-trace
  diffs, and the Python smoke tests on every push.
- ⏳ **Deferred** — pseudo-gradient normalization-by-participant-count correctness; sidelined-node
  re-sync; parameter sweeps, published wheels, and plotting (see [ROADMAP.md](ROADMAP.md)).

See **[ROADMAP.md](ROADMAP.md)** for the mission and the phased plan (calibration + real-PCCL
validation, rigor/sweeps, adoption, research surface). Design specs and implementation plans for
shipped work live under [`docs/superpowers/`](docs/superpowers/).

## Citation

If you use churn or its straggler policy, please cite the accompanying paper
(archived on Zenodo, DOI [10.5281/zenodo.20574905](https://doi.org/10.5281/zenodo.20574905)):

```bibtex
@misc{chittori2026stragglerpolicy,
  author    = {Chittori, Prajjwal},
  title     = {{StragglerPolicy: Straggler-Aware Elastic Membership for Decentralized Training}},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.20574905},
  url       = {https://doi.org/10.5281/zenodo.20574905}
}
```

## License

Dual-licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

at your option. Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in this work by you, as defined in the Apache-2.0 license, shall be dual-licensed
as above, without any additional terms or conditions.
