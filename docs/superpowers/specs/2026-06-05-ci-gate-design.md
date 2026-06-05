# CI gate (GitHub Actions) — Design Spec

**Date:** 2026-06-05
**Status:** Approved design, pre-implementation
**Part of:** v1.2 (rigor) — the first of three sub-projects (the others: parameter sweep; richer
scenarios). See `ROADMAP.md`.
**Builds on:** the merged `churn` engine + Python wheel (Phase 1/2 + v1.1).

## One-line thesis

A GitHub Actions workflow that runs the full quality gate — Rust tests/clippy/fmt (which already
include the determinism property test and golden-trace diffs) plus the Python wheel smoke tests — on
every push to `master` and every PR, producing the named status checks that branch protection will
require.

## Why

There is no CI today; every gate (`cargo test`, clippy, fmt, the determinism proptest, golden
traces, the Python smoke tests) is run manually. For a repo about to take outside contributors, an
automated gate on every PR is the foundation of "rigor" — and it produces the status checks the
`scripts/apply-branch-protection.sh` helper is waiting to require.

## Goals / non-goals

### Goals
- One workflow, Ubuntu, two parallel jobs (`rust`, `python`) triggered on `push` to `master` and on
  `pull_request`.
- The `rust` job enforces formatting, clippy (`-D warnings`), and `cargo test --workspace` — the
  latter already runs the unit tests, the determinism proptests (200 cases each), and the golden
  tests (a trace drift is a failed assertion), so the "determinism + golden gate" needs no separate
  steps.
- The `python` job builds the wheel via `maturin develop` and runs `pytest python/tests/` (the 15
  smoke tests).
- Fast feedback: dependency caching; cancel superseded runs per ref.

### Non-goals
- The `integration/` torch/gloo harness — explicitly out of default CI (a ~0.5 GB torch install,
  run on demand). Its pure-Python `test_policy.py` is left out too, to keep the integration boundary
  clean; the policy logic it ports is covered by the Rust `StragglerPolicy` tests in the `rust` job.
- Cross-platform (macOS/Windows) — Linux-only for now; cross-platform wheels are a v1.3 adoption item.
- Release/publish steps, coverage upload, doc builds.

## Success criteria
- A PR that breaks a test, clippy, fmt, a golden trace, the determinism invariant, or a Python smoke
  test shows a **failing** `rust` or `python` check.
- A clean PR shows both checks green.
- The two checks are named `rust` and `python` so they can be required by branch protection later.

## Design

### `.github/workflows/ci.yml`

```
name: ci
on:
  push:
    branches: [master]
  pull_request:
concurrency:
  group: ci-${{ github.ref }}
  cancel-in-progress: true
```

**Job `rust`** (ubuntu-latest):
1. `actions/checkout@v4`
2. `dtolnay/rust-toolchain@stable` with `components: rustfmt, clippy`
3. `Swatinem/rust-cache@v2` (caches `~/.cargo` registry/git + `target`)
4. `cargo fmt --all --check`
5. `cargo clippy --workspace --all-targets -- -D warnings`
6. `cargo test --workspace`

**Job `python`** (ubuntu-latest):
1. `actions/checkout@v4`
2. `actions/setup-python@v5` with `python-version: "3.10"`
3. `dtolnay/rust-toolchain@stable` + `Swatinem/rust-cache@v2` (the cdylib is compiled by maturin)
4. `pip install "maturin>=1,<2" pytest`
5. `maturin develop` (builds `churn._native` + installs the `churn` package into the runner's Python)
6. `pytest python/tests/ -q`

The two jobs run in parallel; each is an independent required-status-check candidate.

### Pinned action versions
Use tagged major versions (`@v4`, `@v2`, `@v5`, `dtolnay/rust-toolchain@stable`) — standard, widely
used, and Dependabot-updatable later. No third-party action beyond these well-known ones.

## Error handling / cost
- Each step fails the job on non-zero exit (default), surfacing the exact failing gate.
- `concurrency.cancel-in-progress` stops superseded runs so pushes don't pile up.
- Private-repo free tier is 2,000 Actions-minutes/month; a run is a few minutes — comfortably within
  budget for the project's pace. Caching keeps subsequent runs fast.

## Testing the workflow itself
- The workflow is exercised by being pushed and observed on a PR: open the CI PR and confirm both
  `rust` and `python` checks run and pass on the (green) branch.
- A negative check is optional but recommended once: a throwaway commit that breaks a test should
  turn the `rust` check red (then revert) — documented in the plan as a manual confirmation, not a
  committed artifact.

## Follow-ups (out of scope here)
- Once merged, add `rust` and `python` to `required_status_checks` in
  `scripts/apply-branch-protection.sh` (that script lives on the unmerged `chore/branch-protection`
  branch; wiring the check names is a one-line edit when it lands).
- macOS/Windows matrix + published wheels — v1.3 (adoption).
