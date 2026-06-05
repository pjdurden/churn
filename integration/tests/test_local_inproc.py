import torch
from churn_bench.backends.local_inproc import LocalInProc
from churn_bench.transport import encode_response, decode_response, APPLY

def test_echo_round(tmp_path):
    # workers send a 3-vector; coordinator sums all and echoes the sum back via APPLY.
    def entry(t):
        P = 3
        if t.is_coordinator():
            g = t.open_gather(0, list(range(t.world_size)), P)
            arrived = [t.rank()]
            own = torch.ones(P) * t.rank()
            while len(arrived) < t.world_size:
                for r, _off in g.poll():
                    arrived.append(r)
            acc = own.clone()
            for r in arrived:
                if r != t.rank():
                    acc += g.buffer(r)
            for r in range(1, t.world_size):
                t.send_response(0, r, encode_response(APPLY, acc))
            t.barrier(); return {"sum": acc.tolist()}
        else:
            t.send_pseudograd(0, torch.ones(P) * t.rank())
            resp = t.recv_response(0, P + 1)
            _flag, got = decode_response(resp)
            t.barrier(); return {"got": got.tolist()}

    res = LocalInProc(world_size=3).launch(entry, cfg=None)
    assert res["sum"] == [3.0, 3.0, 3.0]   # 0+1+2 per element
