"""Distributed DiLoCo worker + coordinator-gather over gloo.

Protocol per outer step `s` (tags: pg = 2*s [worker->0], resp = 2*s+1 [0->worker]):
  - every rank runs H inner steps -> pseudo-gradient `pg`
  - non-coordinator ranks isend `pg` to rank 0, then recv a response tensor
    [flag, update...] (size P+1): flag 1.0 = apply update, 0.0 = sidelined this step,
    -1.0 = evicted (stop).
  - rank 0 (also a worker) gathers others' `pg` with non-blocking irecv, polls against a
    soft deadline (policy), averages participants (incl. itself), and sends each active
    non-coordinator rank its response point-to-point (never a world broadcast).
A hard wall-clock cap guards every wait so a bug can't hang forever."""
from __future__ import annotations

import time

import torch
import torch.distributed as dist

from model import apply_pseudo_grad, flat_params, inner_steps, make_model, synthetic_batch
from policy import Baseline, Straggler


def _pg_tag(s):
    return 2 * s


def _resp_tag(s):
    return 2 * s + 1


def run_rank(rank: int, cfg: dict, result_list):
    dist.init_process_group(
        "gloo", rank=rank, world_size=cfg["world_size"],
        init_method=f"tcp://127.0.0.1:{cfg['port']}",
    )
    model = make_model(cfg["seed"], cfg["in_dim"], cfg["hidden"], cfg["out_dim"])
    P = flat_params(model).numel()
    batch = synthetic_batch(cfg["seed"] + rank, cfg["in_dim"], cfg["out_dim"], n=cfg["batch"])
    is_slow = rank == cfg["slow_rank"]
    is_coord = rank == 0
    hard_cap = cfg["hard_cap"]

    policy = None
    if is_coord:
        policy = Baseline() if cfg["policy"] == "baseline" else Straggler(**cfg["straggler"])
    members = list(range(cfg["world_size"]))  # coordinator's live-member view

    inner_times, gather_times = [], []
    sidelines = evictions = 0
    active = True
    start = time.perf_counter()

    for s in range(cfg["outer_steps"]):
        if not active:
            break
        t0 = time.perf_counter()
        pg = inner_steps(model, batch, cfg["H"], cfg["lr"],
                         slow=is_slow, slow_sleep=cfg["slow_sleep"]).contiguous()
        inner_times.append(time.perf_counter() - t0)

        if is_coord:
            update, sl, ev = _coordinator_step(s, P, pg, policy, members, gather_times, hard_cap)
            sidelines += sl
            evictions += ev
            if update is not None:
                apply_pseudo_grad(model, update)
        else:
            if rank not in members:
                break
            dist.isend(pg, dst=0, tag=_pg_tag(s)).wait()
            resp = torch.empty(P + 1)
            _recv_capped(resp, src=0, tag=_resp_tag(s), cap=hard_cap)
            flag = resp[0].item()
            if flag == 1.0:
                apply_pseudo_grad(model, resp[1:])
            elif flag == -1.0:
                active = False  # evicted

    wall = time.perf_counter() - start
    dist.barrier()  # let everyone finish cleanly before teardown
    dist.destroy_process_group()
    if is_coord:
        result_list.append({
            "policy": cfg["policy"],
            "wall_clock": wall,
            "inner_step_median": float(_median(inner_times)) if inner_times else 0.0,
            "gather_median": float(_median(gather_times)) if gather_times else 0.0,
            "sidelines": sidelines,
            "evictions": evictions,
            "param_count": P,
            "outer_steps": cfg["outer_steps"],
        })


def _coordinator_step(s, P, own_pg, policy, members, gather_times, hard_cap):
    others = [r for r in members if r != 0]
    bufs = {r: torch.empty(P) for r in others}
    reqs = {r: dist.irecv(bufs[r], src=r, tag=_pg_tag(s)) for r in others}
    t_open = time.perf_counter()
    deadline = policy.step_open(members, now=t_open)
    arrived = [0]
    policy.record_arrival(0, 0.0)

    while len(arrived) < len(members):
        now = time.perf_counter()
        for r in others:
            if r not in arrived and reqs[r].is_completed():
                arrived.append(r)
                policy.record_arrival(r, now - t_open)
        if len(arrived) >= len(members):
            break
        if deadline is not None and now >= deadline:
            break
        if now - t_open >= hard_cap:
            break
        time.sleep(0.0005)
    gather_times.append(time.perf_counter() - t_open)

    participants, evict = policy.resolve(arrived, members)
    if not participants:
        participants = list(arrived)  # safety: never stall forever in the harness

    # average participants' pseudo-gradients (coordinator always participates)
    acc = own_pg.clone()
    n = 1
    for r in participants:
        if r != 0:
            acc += bufs[r]
            n += 1
    update = acc / n

    resp_apply = torch.cat([torch.tensor([1.0]), update])
    resp_side = torch.cat([torch.tensor([0.0]), torch.zeros(P)])
    resp_evict = torch.cat([torch.tensor([-1.0]), torch.zeros(P)])
    part_set = set(participants)
    sidelined = 0
    for r in others:
        if r in evict:
            resp = resp_evict
        elif r in part_set:
            resp = resp_apply
        else:
            resp = resp_side
            sidelined += 1
        dist.isend(resp.contiguous(), dst=r, tag=_resp_tag(s)).wait()

    # drain any late pseudo-grads from sidelined ranks so they don't linger
    cap = time.perf_counter() + hard_cap
    for r in others:
        if r in evict:
            continue
        while not reqs[r].is_completed() and time.perf_counter() < cap:
            time.sleep(0.0005)
    for r in evict:
        if r in members:
            members.remove(r)
    return update, sidelined, len(evict)


def _recv_capped(tensor, src, tag, cap):
    req = dist.irecv(tensor, src=src, tag=tag)
    deadline = time.perf_counter() + cap
    while not req.is_completed():
        if time.perf_counter() > deadline:
            raise TimeoutError(f"recv from {src} tag {tag} exceeded {cap}s")
        time.sleep(0.0005)


def _median(xs):
    v = sorted(xs)
    n = len(v)
    if n == 0:
        return 0.0
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2
