from __future__ import annotations
import urllib.request, pathlib, hashlib
import torch

_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
_SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"

class CharData:
    def __init__(self, ids: torch.Tensor, stoi: dict, block_size: int):
        self.ids, self.stoi, self.block_size = ids, stoi, block_size
        self.vocab_size = len(stoi)
        n = int(0.9 * len(ids))
        self._splits = {"train": (0, n), "val": (n, len(ids))}

    @classmethod
    def from_text(cls, text: str, block_size: int):
        chars = sorted(set(text))
        stoi = {c: i for i, c in enumerate(chars)}
        ids = torch.tensor([stoi[c] for c in text], dtype=torch.long)
        return cls(ids, stoi, block_size)

    @classmethod
    def download(cls, cache_dir, block_size: int):
        cache = pathlib.Path(cache_dir) / "tinyshakespeare.txt"
        cache.parent.mkdir(parents=True, exist_ok=True)
        if not cache.exists():
            urllib.request.urlretrieve(_URL, cache)
        data = cache.read_bytes()
        got = hashlib.sha256(data).hexdigest()
        if got != _SHA256:
            raise ValueError(
                f"tinyshakespeare.txt integrity check failed: "
                f"expected {_SHA256}, got {got} ({len(data)} bytes). "
                f"Delete {cache} and re-run to re-download."
            )
        text = data.decode("utf-8")
        return cls.from_text(text, block_size)

    def _shard_range(self, split, rank, world_size):
        lo, hi = self._splits[split]
        per = (hi - lo) // world_size
        a = lo + rank * per
        b = lo + (rank + 1) * per if rank < world_size - 1 else hi
        return a, b

    def batch(self, split, rank, world_size, batch, generator):
        a, b = self._shard_range(split, rank, world_size) if split == "train" else self._splits[split]
        hi = b - self.block_size
        ix = torch.randint(a, max(a + 1, hi), (batch,), generator=generator)
        x = torch.stack([self.ids[i:i + self.block_size] for i in ix])
        y = torch.stack([self.ids[i + 1:i + 1 + self.block_size] for i in ix])
        return x, y
