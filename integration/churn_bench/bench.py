from __future__ import annotations
from .backends import get_backend
from .engine import make_entry

def _time_to_target(res, target):
    if not target:
        return res["wall_clock"], True
    for wall, _s, loss in res["curve"]:
        if loss <= target:
            return wall, True
    return res["wall_clock"], False     # DNF

def run_ab(cfg):
    def run(policy_name):
        kw = {"world_size": cfg.world_size}
        if cfg.backend.name == "gloo_single_node":
            kw["port"] = cfg.backend.port
        backend = get_backend(cfg.backend.name, **kw)
        return backend.launch(make_entry(cfg, policy_name), cfg)
    # NOTE: baseline runs first and absorbs PyTorch's one-time kernel cold-start (~seconds).
    # On short local_inproc/MLP runs this dominates and inflates the smoke speedup; on the
    # real headline run (nanoGPT, many outer steps) it is negligible. Cite only the headline run.
    base = run("baseline")
    strag = run("straggler")
    t_base, base_ok = _time_to_target(base, cfg.target_loss)
    t_strag, strag_ok = _time_to_target(strag, cfg.target_loss)
    base["wall_to_target"] = t_base
    strag["wall_to_target"] = t_strag
    return {
        "baseline": base, "straggler": strag,
        "baseline_reached": base_ok, "straggler_reached": strag_ok,
        "speedup": (t_base / t_strag) if t_strag > 0 else 0.0,
        "config": cfg.to_dict(),
    }
