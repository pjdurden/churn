"""Gloo single-node backend for the churn_bench pluggable seam.

Ports the coordinator-gather mechanics from diloco.py (blocking recv threads +
threading.Event polling, _recv_with_timeout, hard-cap deadlock guards) into the
Transport/Gather/Backend interfaces defined in transport.py.

This file is TRANSPORT + LAUNCH only — no policy, averaging, or DiLoCo logic
lives here.  The engine (engine.py) owns all of that.

Tag scheme (mirrors diloco.py):
  pseudo-grad worker->0 : tag = 2*step
  response     0->worker: tag = 2*step + 1
"""
from __future__ import annotations

import multiprocessing as mp
import threading
import time
import traceback

import torch
import torch.distributed as dist

from ..transport import Backend, Transport, Gather


# ---------------------------------------------------------------------------
# Gather implementation
# ---------------------------------------------------------------------------

class GlooGather(Gather):
    """Ported from diloco.py:_coordinator_step gather section (lines 100-184)."""

    def __init__(self, step: int, members: list[int], numel: int):
        """Start one daemon recv-thread per non-coordinator member."""
        self._step = step
        self._others = [r for r in members if r != 0]
        self._bufs: dict[int, torch.Tensor] = {r: torch.empty(numel) for r in self._others}
        self._events: dict[int, threading.Event] = {r: threading.Event() for r in self._others}
        self._reported: set[int] = set()
        self._t_open = time.perf_counter()

        tag = 2 * step  # pg tag

        def make_recv_thread(r):
            def do_recv():
                dist.recv(self._bufs[r], src=r, tag=tag)
                self._events[r].set()
            return do_recv

        self._recv_threads: dict[int, threading.Thread] = {}
        for r in self._others:
            t = threading.Thread(target=make_recv_thread(r), daemon=True)
            self._recv_threads[r] = t
            t.start()

    def poll(self) -> list[tuple[int, float]]:
        """Return newly-arrived (rank, arrival_offset_s) pairs since last poll. Non-blocking."""
        out = []
        for r in self._others:
            if r in self._reported:
                continue
            if self._events[r].is_set():
                self._reported.add(r)
                out.append((r, time.perf_counter() - self._t_open))
        return out

    def buffer(self, rank: int) -> torch.Tensor:
        return self._bufs[rank]

    def drain(self, ranks: list[int], cap: float) -> None:
        """Join still-pending recv threads with a deadline (mirrors diloco.py:175-179)."""
        drain_deadline = time.perf_counter() + cap
        for r in ranks:
            if r not in self._others:
                continue
            if not self._events[r].is_set():
                remaining = max(0.0, drain_deadline - time.perf_counter())
                self._recv_threads[r].join(timeout=remaining)


# ---------------------------------------------------------------------------
# Transport implementation
# ---------------------------------------------------------------------------

class GlooTransport(Transport):
    """Wraps an already-initialised gloo process group."""

    def __init__(self, rank: int, world_size: int, port: int, hard_cap: float):
        self._rank = rank
        self._world_size = world_size
        self._port = port
        self._hard_cap = hard_cap

    def rank(self) -> int:
        return self._rank

    def is_coordinator(self) -> bool:
        return self._rank == 0

    def barrier(self) -> None:
        dist.barrier()

    def shutdown(self) -> None:
        dist.destroy_process_group()

    # --- worker side ---

    def send_pseudograd(self, step: int, pg: torch.Tensor) -> None:
        dist.send(pg.contiguous(), dst=0, tag=2 * step)

    def recv_response(self, step: int, numel: int) -> torch.Tensor:
        buf = torch.empty(numel)
        _recv_with_timeout(buf, src=0, tag=2 * step + 1, cap=self._hard_cap)
        return buf

    # --- coordinator side ---

    def open_gather(self, step: int, members: list[int], numel: int) -> GlooGather:
        return GlooGather(step, members, numel)

    def send_response(self, step: int, rank: int, payload: torch.Tensor) -> None:
        dist.send(payload.contiguous(), dst=rank, tag=2 * step + 1)


# ---------------------------------------------------------------------------
# _recv_with_timeout helper (ported verbatim from diloco.py:187-206)
# ---------------------------------------------------------------------------

def _recv_with_timeout(tensor: torch.Tensor, src: int, tag: int, cap: float) -> None:
    """Blocking recv in a background thread, waited on with a hard cap."""
    done = threading.Event()
    error: list[Exception | None] = [None]

    def do_recv():
        try:
            dist.recv(tensor, src=src, tag=tag)
        except Exception as e:
            error[0] = e
        finally:
            done.set()

    t = threading.Thread(target=do_recv, daemon=True)
    t.start()
    completed = done.wait(timeout=cap)
    if error[0] is not None:
        raise error[0]
    if not completed:
        raise TimeoutError(f"recv from {src} tag {tag} exceeded {cap}s")


# ---------------------------------------------------------------------------
# Module-level worker function (must be top-level for fork safety)
# ---------------------------------------------------------------------------

def _worker(r: int, world_size: int, port: int, entry, cfg, result_list):
    """Per-rank worker: init gloo, build transport, call entry."""
    try:
        dist.init_process_group(
            "gloo",
            rank=r,
            world_size=world_size,
            init_method=f"tcp://127.0.0.1:{port}",
        )
        transport = GlooTransport(r, world_size, port, cfg.backend.hard_cap)
        res = entry(transport)
        # engine's run_rank calls transport.barrier() + transport.shutdown() before returning
        if r == 0:
            result_list.append(dict(res))
    except Exception:
        print(f"[gloo_single_node] rank {r} crashed:")
        traceback.print_exc()
        raise


# ---------------------------------------------------------------------------
# Backend implementation
# ---------------------------------------------------------------------------

class GlooSingleNode(Backend):
    """Spawn world_size OS processes over torch.distributed gloo on localhost."""

    def __init__(self, world_size: int = 4, port: int = 29500):
        self.world_size = world_size
        self.port = port

    def launch(self, entry, cfg) -> dict:
        """Fork world_size processes; collect and return rank-0's result dict."""
        ctx = mp.get_context("fork")
        mgr = ctx.Manager()
        result_list = mgr.list()

        procs = [
            ctx.Process(
                target=_worker,
                args=(r, self.world_size, self.port, entry, cfg, result_list),
            )
            for r in range(self.world_size)
        ]
        for p in procs:
            p.start()
        for p in procs:
            p.join()

        failed = [(r, p.exitcode) for r, p in enumerate(procs) if p.exitcode not in (0, None)]
        if failed:
            raise RuntimeError(f"gloo workers failed (rank, exitcode): {failed}")
        if not result_list:
            raise RuntimeError("no result from coordinator (a worker likely crashed)")
        return result_list[0]
