"""Run: .venv/bin/python test_model.py"""
import torch
from model import make_model, flat_params, set_flat_params, inner_steps, synthetic_batch


def test_make_model_is_seed_deterministic():
    a = flat_params(make_model(7, 8, 16, 4))
    b = flat_params(make_model(7, 8, 16, 4))
    assert torch.equal(a, b)
    c = flat_params(make_model(8, 8, 16, 4))
    assert not torch.equal(a, c)


def test_flat_roundtrip():
    m = make_model(1, 8, 16, 4)
    f = flat_params(m)
    f2 = f + 1.0
    set_flat_params(m, f2)
    assert torch.allclose(flat_params(m), f2)


def test_inner_steps_returns_pseudo_grad_of_param_size():
    m = make_model(3, 8, 16, 4)
    P = flat_params(m).numel()
    x, y = synthetic_batch(123, 8, 4, n=32)
    pg = inner_steps(m, (x, y), h=3, lr=0.05)
    assert pg.shape == (P,)
    # a non-trivial update moved the params
    assert pg.abs().sum() > 0


def test_inner_steps_deterministic_given_seed():
    m1 = make_model(3, 8, 16, 4); m2 = make_model(3, 8, 16, 4)
    x, y = synthetic_batch(123, 8, 4, n=32)
    pg1 = inner_steps(m1, (x, y), h=3, lr=0.05)
    pg2 = inner_steps(m2, (x, y), h=3, lr=0.05)
    assert torch.allclose(pg1, pg2)


if __name__ == "__main__":
    import sys
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn(); print("ok", fn.__name__)
    print(f"\n{len(fns)} passed"); sys.exit(0)
