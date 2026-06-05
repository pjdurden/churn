import json

from churn.policy import Baseline, Straggler, StragglerConfig


def test_baseline_policy_json():
    assert json.loads(Baseline().to_json()) == {"kind": "baseline"}


def test_straggler_defaults_match_rust():
    cfg = StragglerConfig()
    assert (cfg.k, cfg.quorum, cfg.max_sidelines, cfg.history, cfg.min_deadline) == (3.0, 0.75, 3, 8, 1)


def test_straggler_policy_json():
    p = Straggler(StragglerConfig(quorum=0.8))
    d = json.loads(p.to_json())
    assert d["kind"] == "straggler"
    assert d["config"]["quorum"] == 0.8
    assert d["config"]["k"] == 3.0
