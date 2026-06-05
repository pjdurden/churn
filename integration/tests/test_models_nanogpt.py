import pathlib
import torch
from churn_bench.config import RunConfig, ModelConfig
from churn_bench.data import CharData
from churn_bench.models.nanogpt import NanoGPTModel

# Offline fixture (a slice of public-domain TinyShakespeare) so the test suite
# never hits the network — keeps CI deterministic and fast.
_FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "tiny_corpus.txt"


def _cfg():
    return RunConfig(model=ModelConfig(kind="nanogpt", n_layer=2, n_head=2, n_embd=32,
                                       block_size=16, vocab_size=0),
                     batch=8, H=4, lr=1e-3, seed=1)


def _model(cfg):
    data = CharData.from_text(_FIXTURE.read_text(encoding="utf-8"), cfg.model.block_size)
    return NanoGPTModel(cfg, rank=0, data=data)


def test_overfits_one_batch():
    cfg = _cfg(); m = _model(cfg)
    before = m.eval_loss(m.val_batches(2))
    for _ in range(30):
        pg = m.inner_steps(m.train_batches(cfg.H), cfg.H, cfg.lr, inject=None)
        m.apply_pseudo_grad(pg, outer_lr=1.0, momentum=0.0)
    after = m.eval_loss(m.val_batches(2))
    assert after < before          # it actually learns


def test_pseudograd_numel():
    cfg = _cfg(); m = _model(cfg)
    pg = m.inner_steps(m.train_batches(cfg.H), cfg.H, cfg.lr, inject=None)
    assert pg.shape == (m.numel(),)
