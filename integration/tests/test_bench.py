from churn_bench.config import RunConfig, ModelConfig, BackendConfig
from churn_bench.bench import run_ab

def test_ab_returns_headline_on_inproc_mlp():
    cfg = RunConfig(world_size=3, outer_steps=4, model=ModelConfig(kind="mlp"),
                    backend=BackendConfig(name="local_inproc"))
    out = run_ab(cfg)
    assert set(out["baseline"]) >= {"wall_clock", "curve"}
    assert set(out["straggler"]) >= {"wall_clock", "curve"}
    assert "speedup" in out and out["speedup"] > 0
    assert out["config"]["seed"] == cfg.seed     # inputs recorded for reproducibility
