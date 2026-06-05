import torch
from churn_bench.config import RunConfig, ModelConfig
from churn_bench.models.nanogpt import NanoGPTModel

def _cfg():
    return RunConfig(model=ModelConfig(kind="nanogpt", n_layer=2, n_head=2, n_embd=32,
                                       block_size=16, vocab_size=0),
                     batch=8, H=4, lr=1e-3, seed=1)

def test_overfits_one_batch():
    cfg = _cfg(); m = NanoGPTModel(cfg, rank=0)   # builds vocab from downloaded text
    before = m.eval_loss(m.val_batches(2))
    for _ in range(30):
        pg = m.inner_steps(m.train_batches(cfg.H), cfg.H, cfg.lr, inject=None)
        m.apply_pseudo_grad(pg, outer_lr=1.0, momentum=0.0)
    after = m.eval_loss(m.val_batches(2))
    assert after < before          # it actually learns

def test_pseudograd_numel():
    cfg = _cfg(); m = NanoGPTModel(cfg, rank=0)
    pg = m.inner_steps(m.train_batches(cfg.H), cfg.H, cfg.lr, inject=None)
    assert pg.shape == (m.numel(),)
