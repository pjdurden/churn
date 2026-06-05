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

## Results

`results/REPORT.md` records the latest validated run: the real torch/gloo A/B (baseline vs
straggler wall-clock + eviction of the slow rank) alongside the calibrated simulator's prediction,
with a ✅/❌ on whether the directions agree. Regenerate with `.venv/bin/python calibrate.py`.
