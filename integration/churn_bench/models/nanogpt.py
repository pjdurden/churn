from __future__ import annotations
import math, time, itertools, threading, pathlib
import torch, torch.nn as nn
from torch.nn import functional as F
from .base import Model
from ..data import CharData

_INIT_LOCK = threading.Lock()

class _CausalSelfAttention(nn.Module):
    def __init__(self, c):
        super().__init__(); assert c.n_embd % c.n_head == 0
        self.c_attn = nn.Linear(c.n_embd, 3 * c.n_embd)
        self.c_proj = nn.Linear(c.n_embd, c.n_embd)
        self.n_head, self.n_embd = c.n_head, c.n_embd
        self.register_buffer("mask", torch.tril(torch.ones(c.block_size, c.block_size))
                             .view(1, 1, c.block_size, c.block_size))
    def forward(self, x):
        B, T, C = x.size()
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        hs = C // self.n_head
        k = k.view(B, T, self.n_head, hs).transpose(1, 2)
        q = q.view(B, T, self.n_head, hs).transpose(1, 2)
        v = v.view(B, T, self.n_head, hs).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(hs)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        y = F.softmax(att, dim=-1) @ v
        return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))

class _Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.ln1 = nn.LayerNorm(c.n_embd); self.attn = _CausalSelfAttention(c)
        self.ln2 = nn.LayerNorm(c.n_embd)
        self.mlp = nn.Sequential(nn.Linear(c.n_embd, 4 * c.n_embd), nn.GELU(),
                                 nn.Linear(4 * c.n_embd, c.n_embd))
    def forward(self, x):
        x = x + self.attn(self.ln1(x)); return x + self.mlp(self.ln2(x))

class _GPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.block_size = c.block_size
        self.tok = nn.Embedding(c.vocab_size, c.n_embd)
        self.pos = nn.Parameter(torch.zeros(1, c.block_size, c.n_embd))
        self.blocks = nn.Sequential(*[_Block(c) for _ in range(c.n_layer)])
        self.ln_f = nn.LayerNorm(c.n_embd)
        self.head = nn.Linear(c.n_embd, c.vocab_size, bias=False)
    def forward(self, idx, targets=None):
        T = idx.size(1)
        x = self.tok(idx) + self.pos[:, :T, :]
        x = self.ln_f(self.blocks(x))
        logits = self.head(x)
        loss = None if targets is None else F.cross_entropy(
            logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

def _load_data(cfg):
    cache = pathlib.Path(__file__).resolve().parents[2] / ".data"
    return CharData.download(cache, cfg.model.block_size)

class NanoGPTModel(Model):
    def __init__(self, cfg, rank: int, data=None):
        self.cfg, self.rank = cfg, rank
        self.data = data if data is not None else _load_data(cfg)
        cfg.model.vocab_size = self.data.vocab_size      # fill vocab from data
        with _INIT_LOCK:
            torch.manual_seed(cfg.seed)                  # lock => identical init across ranks
            self.net = _GPT(cfg.model)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net.to(self.device)
        self._vel = torch.zeros(self.numel())             # velocity stays on CPU (gloo transport)
        self._g = torch.Generator().manual_seed(cfg.seed + 1000 + rank)
    def numel(self): return sum(p.numel() for p in self.net.parameters())
    def flat_params(self): return torch.cat([p.data.flatten() for p in self.net.parameters()])
    def _set_flat(self, flat):
        i = 0
        for p in self.net.parameters():
            n = p.numel(); p.data.copy_(flat[i:i+n].view_as(p)); i += n
    def train_batches(self, n):
        for _ in range(n):
            yield self.data.batch("train", self.rank, self.cfg.world_size,
                                  self.cfg.batch, self._g)
    def val_batches(self, n):
        g = torch.Generator().manual_seed(self.cfg.seed + 7)   # fresh each call => fixed val set
        for _ in range(n):
            yield self.data.batch("val", self.rank, self.cfg.world_size,
                                  self.cfg.batch, g)
    def inner_steps(self, batches, H, lr, inject):
        before = self.flat_params().detach().cpu().clone()
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr)
        factor = inject.get("factor", 1.0) if inject and inject.get("slow") else 1.0
        for x, y in itertools.islice(batches, H):
            x, y = x.to(self.device), y.to(self.device)
            t0 = time.perf_counter()
            opt.zero_grad(); _, loss = self.net(x, y); loss.backward(); opt.step()
            if factor > 1.0:
                time.sleep((factor - 1.0) * (time.perf_counter() - t0))
        return (self.flat_params().detach().cpu() - before)  # pseudo-grad on CPU for gloo
    def apply_pseudo_grad(self, update, outer_lr, momentum):
        update = update.cpu()                            # coerce to CPU (transport delivers CPU)
        self._vel = momentum * self._vel + update
        step = (momentum * self._vel + update) if momentum > 0 else update
        new_flat = self.flat_params().detach().cpu() + outer_lr * step
        self._set_flat(new_flat)                         # copy_ handles CPU->CUDA if needed
    def eval_loss(self, val_batches):
        tot = n = 0.0
        with torch.no_grad():
            for x, y in val_batches:
                x, y = x.to(self.device), y.to(self.device)
                _, loss = self.net(x, y); tot += loss.item(); n += 1
        return tot / max(n, 1)
