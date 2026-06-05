import torch
from churn_bench.data import CharData

def test_split_shard_batch_deterministic(tmp_path):
    text = "hello world " * 500
    d = CharData.from_text(text, block_size=16)
    assert d.vocab_size == len(set(text))
    xb, yb = d.batch("train", rank=0, world_size=4, batch=8, generator=torch.Generator().manual_seed(1))
    assert xb.shape == (8, 16) and yb.shape == (8, 16)
    # same seed -> same batch
    xb2, _ = d.batch("train", rank=0, world_size=4, batch=8, generator=torch.Generator().manual_seed(1))
    assert torch.equal(xb, xb2)

def test_rank_shards_are_disjoint_ranges():
    text = "abcd" * 1000
    d = CharData.from_text(text, block_size=8)
    a = d._shard_range("train", rank=0, world_size=4)
    b = d._shard_range("train", rank=1, world_size=4)
    assert a[1] <= b[0]   # rank 0's slice ends before rank 1's begins
