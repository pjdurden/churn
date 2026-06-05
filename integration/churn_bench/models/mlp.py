from __future__ import annotations
import time
import torch
import torch.nn as nn
from .base import Model


class MLPModel(Model):
    def __init__(self, cfg, rank: int):
        torch.manual_seed(cfg.seed)             # identical init across ranks
        mc = cfg.model
        self.net = nn.Sequential(
            nn.Linear(mc.in_dim, mc.hidden),
            nn.ReLU(),
            nn.Linear(mc.hidden, mc.out_dim),
        )
        self.cfg, self.rank = cfg, rank
        self._vel = torch.zeros(self.numel())   # outer-optimizer velocity
        # per-rank data shard: different data stream per rank
        self._g = torch.Generator().manual_seed(cfg.seed + 1000 + rank)

    def numel(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def flat_params(self) -> torch.Tensor:
        return torch.cat([p.data.flatten() for p in self.net.parameters()])

    def _set_flat(self, flat: torch.Tensor) -> None:
        i = 0
        for p in self.net.parameters():
            n = p.numel()
            p.data.copy_(flat[i:i + n].view_as(p))
            i += n

    def train_batches(self, n):
        mc = self.cfg.model
        for _ in range(n):
            x = torch.randn(self.cfg.batch, mc.in_dim, generator=self._g)
            y = torch.randint(0, mc.out_dim, (self.cfg.batch,), generator=self._g)
            yield x, y

    def val_batches(self, n):
        g = torch.Generator().manual_seed(self.cfg.seed + 7)   # shared val set
        mc = self.cfg.model
        for _ in range(n):
            x = torch.randn(self.cfg.batch, mc.in_dim, generator=g)
            y = torch.randint(0, mc.out_dim, (self.cfg.batch,), generator=g)
            yield x, y

    def inner_steps(self, batches, H: int, lr: float, inject) -> torch.Tensor:
        before = self.flat_params().clone()
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr)
        lossf = nn.CrossEntropyLoss()
        for x, y in batches:
            opt.zero_grad()
            loss = lossf(self.net(x), y)
            loss.backward()
            opt.step()
            if inject and inject.get("slow"):
                time.sleep(inject["sleep"])     # deterministic straggler injection
        return self.flat_params() - before

    def apply_pseudo_grad(self, update: torch.Tensor, outer_lr: float, momentum: float) -> None:
        self._vel = momentum * self._vel + update
        # Nesterov lookahead when momentum > 0; plain SGD when momentum == 0
        step = momentum * self._vel + update if momentum > 0 else update
        self._set_flat(self.flat_params() + outer_lr * step)

    def eval_loss(self, val_batches) -> float:
        lossf = nn.CrossEntropyLoss()
        tot = n = 0.0
        with torch.no_grad():
            for x, y in val_batches:
                tot += lossf(self.net(x), y).item()
                n += 1
        return tot / max(n, 1)
