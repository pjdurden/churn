import torch
from churn_bench.transport import encode_response, decode_response, APPLY, SIDELINE, EVICT

def test_apply_roundtrip():
    update = torch.arange(5, dtype=torch.float32)
    payload = encode_response(APPLY, update)
    flag, got = decode_response(payload)
    assert flag == APPLY
    assert torch.equal(got, update)

def test_sideline_and_evict_have_zero_payload():
    for flag in (SIDELINE, EVICT):
        payload = encode_response(flag, torch.zeros(5))
        f, got = decode_response(payload)
        assert f == flag and torch.count_nonzero(got) == 0

def test_payload_numel_is_update_plus_one():
    assert encode_response(APPLY, torch.zeros(7)).numel() == 8
