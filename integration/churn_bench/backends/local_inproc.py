from __future__ import annotations
import threading, queue
import torch
from ..transport import Backend, Transport, Gather

class _InProcGather(Gather):
    def __init__(self, hub, step, members, me):
        self._hub, self._step, self._me = hub, step, me
        self._others = [r for r in members if r != me]
        self._seen, self._bufs, self._n = set(), {}, 0
    def poll(self):
        out = []
        for r in self._others:
            if r in self._seen: continue
            try:
                pg = self._hub.q("pg_q", (self._step, r)).get_nowait()
            except queue.Empty:
                continue
            self._seen.add(r); self._bufs[r] = pg
            self._n += 1; out.append((r, float(self._n)))   # synthetic arrival offset
        return out
    def buffer(self, rank): return self._bufs[rank]
    def drain(self, ranks, cap): pass   # in-process: nothing to wait out

class _Hub:
    def __init__(self, world):
        self.pg_q = {}      # (step, src) -> Queue
        self.resp_q = {}    # (step, dst) -> Queue
        self.world = world
        self._lock = threading.Lock()
        self._barrier = threading.Barrier(world)
    def q(self, table, key):
        d = getattr(self, table)
        with self._lock:
            if key not in d: d[key] = queue.Queue()
            return d[key]

class _InProcTransport(Transport):
    def __init__(self, hub, rank):
        self._hub, self._rank = hub, rank
        self.world_size = hub.world
    def rank(self): return self._rank
    def is_coordinator(self): return self._rank == 0
    def barrier(self): self._hub._barrier.wait()
    def shutdown(self): pass
    def send_pseudograd(self, step, pg): self._hub.q("pg_q", (step, self._rank)).put(pg.clone())
    def recv_response(self, step, numel): return self._hub.q("resp_q", (step, self._rank)).get()
    def open_gather(self, step, members, numel):
        for r in members:
            if r != self._rank: self._hub.q("pg_q", (step, r))
        return _InProcGather(self._hub, step, members, self._rank)
    def send_response(self, step, rank, payload): self._hub.q("resp_q", (step, rank)).put(payload.clone())

class LocalInProc(Backend):
    def __init__(self, world_size=4):
        self.world_size = world_size
    def launch(self, entry, cfg):
        hub = _Hub(self.world_size)
        results = {}
        def run(r):
            results[r] = entry(_InProcTransport(hub, r))
        threads = [threading.Thread(target=run, args=(r,)) for r in range(self.world_size)]
        for t in threads: t.start()
        for t in threads: t.join()
        return results[0]
