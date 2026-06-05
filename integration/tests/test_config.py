# integration/tests/test_config.py
from churn_bench.config import RunConfig, ModelConfig, StragglerConfig, BackendConfig

def test_defaults_and_validation():
    cfg = RunConfig()
    assert cfg.world_size == 4
    assert cfg.slow_rank == cfg.world_size - 1
    assert cfg.model.kind == "mlp"
    assert cfg.straggler.quorum == 0.6
    assert cfg.backend.name == "gloo_single_node"

def test_from_dict_roundtrip():
    d = RunConfig().to_dict()
    cfg2 = RunConfig.from_dict(d)
    assert cfg2.to_dict() == d

def test_rejects_bad_quorum():
    import pytest
    with pytest.raises(ValueError):
        StragglerConfig(quorum=1.5)

def test_rejects_bad_model_kind():
    import pytest
    with pytest.raises(ValueError):
        ModelConfig(kind="unknown")
