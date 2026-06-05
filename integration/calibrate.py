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
    H = cfg["H"]
    # `inner_step_median` is the wall time for ALL H inner steps of one outer step;
    # the sim's `inner_step_mean` is PER single inner step, so divide by H.
    fast_inner_us = max(1, round(b["inner_step_median"] / H * 1e6))   # per single inner step, fast rank
    # the slowed rank sleeps +slow_sleep per inner step -> factor over the per-step fast mean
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
    # Surface a cargo failure (or unexpected output) with context, instead of a cryptic
    # IndexError/JSONDecodeError from parsing markers that aren't there.
    err = proc.stderr
    if proc.returncode != 0 or "=== baseline ===" not in err or "=== straggler ===" not in err:
        raise RuntimeError(
            f"`run-scenario --compare` failed (returncode {proc.returncode}).\n"
            f"--- stderr tail ---\n{err[-1500:]}\n--- stdout tail ---\n{proc.stdout[-500:]}"
        )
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
