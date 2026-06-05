"""Run the same DiLoCo workload under baseline then straggler, return both runs' metrics."""
from __future__ import annotations

import json

import torch.multiprocessing as mp

from diloco import run_rank


def default_cfg(world_size=4, outer_steps=8, slow_rank=3, slow_sleep=0.05, port=29500):
    return {
        "world_size": world_size,
        "outer_steps": outer_steps,
        "slow_rank": slow_rank,
        "slow_sleep": slow_sleep,   # seconds of extra sleep per inner step on the slow rank
        "H": 5,
        "lr": 0.05,
        "in_dim": 16,
        "hidden": 32,
        "out_dim": 4,
        "batch": 64,
        "seed": 42,
        "hard_cap": 30.0,           # seconds; guards every wait
        "port": port,
        # quorum 0.6 == 0.75 at world_size=4 (both need 3 of 4, matching the sim's
        # StragglerConfig default); 0.6 also gives the world_size=3 self-test a real
        # 2-of-3 partial-participation path (0.75 would require all 3 there).
        "straggler": {"k": 3.0, "quorum": 0.6, "max_sidelines": 3, "history": 8, "min_deadline": 0.0},
    }


def run_one(cfg):
    """Spawn `world_size` processes for one policy; return the coordinator's metrics dict."""
    with mp.Manager() as mgr:
        results = mgr.list()
        mp.spawn(run_rank, args=(cfg, results), nprocs=cfg["world_size"], join=True)
        assert len(results) == 1, f"expected one coordinator result, got {len(results)}"
        return dict(results[0])


def run_ab(base_cfg=None):
    base_cfg = base_cfg or default_cfg()
    baseline_cfg = {**base_cfg, "policy": "baseline", "port": base_cfg["port"]}
    straggler_cfg = {**base_cfg, "policy": "straggler", "port": base_cfg["port"] + 1}
    baseline = run_one(baseline_cfg)
    straggler = run_one(straggler_cfg)
    return {"baseline": baseline, "straggler": straggler, "cfg": base_cfg}


if __name__ == "__main__":
    out = run_ab()
    b, s = out["baseline"], out["straggler"]
    print(json.dumps(out, indent=2, default=str))
    speedup = b["wall_clock"] / s["wall_clock"] if s["wall_clock"] else float("nan")
    print(f"\nwall_clock: baseline={b['wall_clock']:.2f}s straggler={s['wall_clock']:.2f}s "
          f"speedup={speedup:.2f}x  straggler_evictions={s['evictions']}")
