import torch
from churn_bench.config import RunConfig, ModelConfig
from churn_bench.models.mlp import MLPModel


def _cfg():
    return RunConfig(model=ModelConfig(kind="mlp"))


def test_pseudograd_shape_matches_numel():
    cfg = _cfg()
    m = MLPModel(cfg, rank=0)
    pg = m.inner_steps(m.train_batches(cfg.H), cfg.H, cfg.lr, inject=None)
    assert pg.shape == (m.numel(),)


def test_apply_then_eval_runs():
    cfg = _cfg()
    m = MLPModel(cfg, rank=0)
    pg = m.inner_steps(m.train_batches(cfg.H), cfg.H, cfg.lr, inject=None)
    m.apply_pseudo_grad(pg, outer_lr=0.7, momentum=0.0)
    loss = m.eval_loss(m.val_batches(2))
    assert loss >= 0.0
