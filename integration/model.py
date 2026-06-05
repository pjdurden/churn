"""Tiny MLP + DiLoCo inner step + pseudo-gradient. Pure torch, no distributed."""
from __future__ import annotations

import time

import torch
import torch.nn as nn


def make_model(seed: int, in_dim: int, hidden: int, out_dim: int) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))


def flat_params(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def set_flat_params(model: nn.Module, flat: torch.Tensor) -> None:
    i = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(flat[i:i + n].reshape(p.shape))
            i += n


def synthetic_batch(seed: int, in_dim: int, out_dim: int, n: int = 64):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, in_dim, generator=g)
    y = torch.randint(0, out_dim, (n,), generator=g)
    return x, y


def inner_steps(model, batch, h: int, lr: float, slow: bool = False, slow_sleep: float = 0.0):
    """Run `h` local SGD steps; return the pseudo-gradient = (params_before - params_after)
    as a 1D tensor. If `slow`, sleep `slow_sleep` seconds per step (models a slow rank)."""
    before = flat_params(model)
    x, y = batch
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(h):
        opt.zero_grad()
        loss_fn(model(x), y).backward()
        opt.step()
        if slow and slow_sleep > 0:
            time.sleep(slow_sleep)
    after = flat_params(model)
    return before - after  # the DiLoCo "outer gradient" (delta to apply via the outer step)


def apply_pseudo_grad(model, pseudo_grad, outer_lr: float = 1.0):
    """Outer step: params <- params - outer_lr * pseudo_grad (pseudo_grad = before - after)."""
    set_flat_params(model, flat_params(model) - outer_lr * pseudo_grad)
