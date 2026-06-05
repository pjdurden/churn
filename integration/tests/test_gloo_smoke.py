import pytest
from churn_bench.config import RunConfig, ModelConfig, BackendConfig
from churn_bench.backends.gloo_single_node import GlooSingleNode
from churn_bench.engine import make_entry

@pytest.mark.timeout(90)
def test_mlp_straggler_evicts_slow_rank():
    cfg = RunConfig(world_size=4, outer_steps=6, slow_factor=20.0,
                    model=ModelConfig(kind="mlp"),
                    backend=BackendConfig(name="gloo_single_node", port=29611))
    res = GlooSingleNode(world_size=cfg.world_size, port=cfg.backend.port).launch(
        make_entry(cfg, "straggler"), cfg)
    assert res["evictions"] >= 1            # the 20x-slow rank gets evicted
    assert len(res["curve"]) == 6
