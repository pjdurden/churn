# churn-py (Python wheel) — Design Spec

**Date:** 2026-06-04
**Status:** Approved design, pre-implementation
**Builds on:** the merged `churn-core` engine (Phase 1 + 2 `StragglerPolicy`, on `master`).
**Parent spec:** `2026-06-04-churn-design.md` (§ "`churn-py` / Python layer").

## One-line thesis

Ship `churn` as a Python wheel (built with maturin) so the deterministic simulator is usable
from notebooks and scripts: build scenarios, run the baseline or straggler policy, get
`Metrics` + `Trace`, and A/B compare — with Python-native ergonomics and Rust doing the work.

## Goals / non-goals

### Goals
- A `churn` wheel exposing: scenario builders, `run()` (baseline & straggler), `compare()`
  (A/B), and typed `Metrics` / `Event` / `Trace` / `AbResult`.
- Python out of the simulation hot loop — determinism and speed inherited unchanged from the
  Rust engine.
- A thin, JSON-marshaled PyO3 boundary; ergonomics live in a pure-Python package that is easy to
  evolve without touching Rust.

### Non-goals (v1, deferred)
- **Plotting helpers** — v1 returns structured data; users plot with their own matplotlib/pandas.
- **Custom Python policies** (callbacks into Python from the engine) — Python selects the built-in
  `BaselinePolicy` / `StragglerPolicy(config)`; policy logic stays in Rust.
- **PyPI publishing / release automation** — the wheel is built locally via maturin.
- **TOML scenario files** — JSON only (reusing the engine's serde).
- Joiner-stall modeling and PCCL calibration — separate deferred items, untouched here.

## Success criteria
- `maturin develop` builds the cdylib and installs the `churn` package into the active venv.
- From Python: build a scenario, `run()` it under both policies, and `compare()` reproduces the
  A/B win (`wall_clock_speedup > 1`, straggler utilization > baseline).
- Two `run()` calls on the same scenario produce **byte-identical** trace JSONL (determinism holds
  across the boundary).
- `cargo build --workspace` and `cargo test --workspace` stay green (engine untouched).

## Architecture

Maturin **mixed Rust/Python** project: a thin PyO3 cdylib (`churn-py`) plus a pure-Python package
(`python/churn`) where all ergonomics live.

```
churn/
├─ crates/
│  ├─ churn-core/        # unchanged
│  └─ churn-py/          # NEW: thin PyO3 cdylib — JSON in, JSON out
│     ├─ Cargo.toml      # crate-type=["cdylib"]; pyo3 (extension-module); churn-core path dep
│     └─ src/lib.rs      # #[pymodule] exposing churn._native
├─ python/
│  └─ churn/             # NEW: pure-Python package
│     ├─ __init__.py     # re-exports the public API
│     ├─ scenario.py     # Scenario / WorkerSpec / Inject dataclasses + to_json/from_dict/from_file
│     ├─ policy.py       # Baseline / Straggler / StragglerConfig selectors → policy JSON
│     ├─ result.py       # Metrics / Event / Trace / AbResult dataclasses (parsed from JSON)
│     └─ _run.py         # run() / compare() wrapping churn._native
├─ python/tests/         # NEW: pytest smoke tests (run after `maturin develop`)
└─ pyproject.toml        # NEW: [tool.maturin] python-source="python", module-name="churn._native"
```

### The PyO3 boundary — `churn._native` (deliberately tiny, all JSON strings)

```
run(scenario_json: str, policy_json: str) -> tuple[str, str]   # (metrics_json, trace_jsonl)
ab_compare(scenario_json: str, config_json: str) -> str        # AbResult json (both Metrics)
```

- `scenario_json` is parsed by the existing `Scenario::from_json`.
- `policy_json` is `{"kind":"baseline"}` or
  `{"kind":"straggler","config":{"k":..,"quorum":..,"max_sidelines":..,"history":..,"min_deadline":..}}`.
  The native layer matches `kind`, builds the Rust policy, runs `Simulator`, and returns
  `serde_json::to_string(metrics)` + `trace.to_jsonl()`.
- `ab_compare` calls the existing `churn_core::ab_compare(&Scenario, StragglerConfig)` and serializes
  both `Metrics` into one JSON object `{"baseline":{..},"straggler":{..}}`.
- No Python executes inside the simulation loop, so determinism and performance are unchanged.

To keep `StragglerConfig` JSON-constructible, derive `serde::{Serialize, Deserialize}` on
`StragglerConfig` in `churn-core` (small additive change; it currently derives only `Clone`).
`Metrics` already derives `Serialize`; `Scenario`/`WorkerSpec`/`Inject` already round-trip JSON.

### Error handling
- Invalid scenario JSON, unknown `policy_json.kind`, or malformed config → the native function
  returns a Python `ValueError` carrying the serde error message (via `PyValueError::new_err`), never
  a panic. PyO3 maps the `Result::Err` to the raised exception.

### The pure-Python package (`python/churn`)

Dataclasses mirror the Rust serde shapes exactly, so `to_json()` feeds the existing parser unchanged.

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
res.metrics.wall_clock        # int µs
res.metrics.utilization()     # float (computed: busy / (busy + straggler_stall)), mirrors Rust
res.trace                     # list[churn.Event] — typed (kind + fields)

ab = churn.compare(sc, churn.StragglerConfig())
ab.wall_clock_speedup         # ~4.59
ab.baseline, ab.straggler     # Metrics each

churn.Scenario.from_file("scenarios/persistent_straggler.json")   # load existing JSON
```

Component responsibilities (each independently testable):
- **`scenario.py`** — `Scenario`, `WorkerSpec`, and the `Inject` variants as Python builders
  (`Crash`, `Leave`, `Slow`, `Partition`, `ClearPartition`, `Restore`), each with the `{"op":..}`
  tagging the serde enum expects. `Scenario.to_json()`, `Scenario.from_dict()`, `Scenario.from_file()`.
- **`policy.py`** — `Baseline()` and `Straggler(StragglerConfig(...))`; `.to_json()` emits the
  `policy_json` the native layer expects. `StragglerConfig` defaults match the Rust defaults
  (k=3.0, quorum=0.75, max_sidelines=3, history=8, min_deadline=1).
- **`result.py`** — `Metrics` dataclass (fields mirror Rust `Metrics`, plus a `utilization()`
  helper matching the Rust formula), `Event` (parsed from a JSONL line: `kind` + fields),
  `Trace` = `list[Event]`, `AbResult` (`baseline`, `straggler`, `wall_clock_speedup`,
  `utilization_gain`, `stall_reduction`).
- **`_run.py`** — `run(scenario, policy=Baseline()) -> RunResult(metrics, trace)` and
  `compare(scenario, config=StragglerConfig()) -> AbResult`, calling `churn._native` and parsing
  the JSON back into the dataclasses.
- **`__init__.py`** — re-exports `Scenario`, `WorkerSpec`, the inject builders, `Baseline`,
  `Straggler`, `StragglerConfig`, `Metrics`, `Event`, `AbResult`, `run`, `compare`.

## Build

- `pyproject.toml`: `[build-system] requires=["maturin>=1,<2"]`, backend `maturin`;
  `[tool.maturin] python-source="python"`, `module-name="churn._native"`, `manifest-path` →
  `crates/churn-py/Cargo.toml`.
- `crates/churn-py/Cargo.toml`: `[lib] crate-type=["cdylib"]`; `pyo3` with `features=["extension-module"]`;
  `churn-core = { path = "../churn-core" }`; `serde_json`.
- Add `crates/churn-py` to the workspace `members`. On Linux the `extension-module` feature builds
  the cdylib without linking libpython, so `cargo build --workspace` stays green; Python resolves
  symbols at import time.
- Dev: `maturin develop`. Release: `maturin build --release` → `churn-*.whl`.

## Testing

- **Python smoke tests** (`python/tests/`, pytest; assume `maturin develop` has run):
  1. `Scenario` dataclass round-trips to/from JSON and equals `Scenario.from_file` on a committed
     scenario (e.g. `scenarios/persistent_straggler.json`).
  2. Baseline `run()` on the persistent-straggler scenario → `metrics.outer_steps_completed == 5`
     and a non-empty typed `Trace`.
  3. `compare()` → `wall_clock_speedup > 1` and `straggler.utilization() > baseline.utilization()`.
  4. **Determinism:** two `run()` calls on the same scenario produce byte-identical trace JSONL
     (compare the raw native output, or `len(trace)` + per-event equality).
  5. Straggler `run()` surfaces ≥1 `WorkerSidelined` event and exactly one `WorkerEvicted`
     (parsed from the typed trace).
- **Rust:** `cargo test --workspace` unchanged (engine untouched, `StragglerConfig` gains serde
  derives only). `cargo build -p churn-py` confirms the binding compiles.
- CI note: the Python tests need the maturin/Python toolchain and are run on demand, not part of the
  default `cargo` CI.

## File structure (created/modified)

```
crates/churn-core/src/straggler.rs   # modify: derive Serialize+Deserialize on StragglerConfig
crates/churn-py/Cargo.toml            # new
crates/churn-py/src/lib.rs            # new: #[pymodule] churn._native (run, ab_compare)
python/churn/__init__.py              # new
python/churn/scenario.py              # new
python/churn/policy.py                # new
python/churn/result.py                # new
python/churn/_run.py                  # new
python/tests/test_smoke.py            # new
pyproject.toml                        # new
Cargo.toml                            # modify: add crates/churn-py to members
```

## Open questions / risks
- **maturin not yet installed** in the environment — the plan's first task installs it
  (`pip install maturin`) and verifies `maturin --version` before building.
- **`extension-module` + `cargo test`**: on Linux this links fine (no libpython needed for a cdylib);
  if a future non-Linux CI runner trips on it, gate the feature behind a maturin-only profile. Not a
  v1 concern (development is on Linux).
- **Schema drift**: the Python dataclasses duplicate the Rust serde field names. A round-trip test
  against a committed scenario (test #1) guards against silent drift; if the Rust schema changes, that
  test fails first.
