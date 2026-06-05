from __future__ import annotations
import time
from .transport import APPLY, SIDELINE, EVICT, encode_response, decode_response
from .policy import Baseline, Straggler
from .models import get_model

def _make_policy(name, cfg):
    if name == "baseline":
        return Baseline()
    return Straggler(quorum=cfg.straggler.quorum, k=cfg.straggler.k,
                     min_deadline=cfg.straggler.min_deadline,
                     sideline_evict_after=cfg.straggler.sideline_evict_after)

def make_entry(cfg, policy_name):
    def entry(transport):
        return run_rank(transport, cfg, policy_name)
    return entry

def run_rank(transport, cfg, policy_name):
    rank = transport.rank()
    model = get_model(cfg, rank)
    P = model.numel()
    is_coord = transport.is_coordinator()
    is_slow = rank == cfg.slow_rank
    inject = {"slow": True, "sleep": cfg.slow_factor * 0.001} if is_slow else None
    members = list(range(cfg.world_size))
    policy = _make_policy(policy_name, cfg) if is_coord else None
    curve, sidelines, evictions, active = [], 0, 0, True
    start = time.perf_counter()

    for s in range(cfg.outer_steps):
        if not active:
            break
        pg = model.inner_steps(model.train_batches(cfg.H), cfg.H, cfg.lr, inject)
        if is_coord:
            update, sl, ev = _coordinator_step(transport, s, P, pg, policy, members, cfg)
            sidelines += sl
            evictions += ev
            if update is not None:
                model.apply_pseudo_grad(update, cfg.outer_lr, cfg.outer_momentum)
            loss = model.eval_loss(model.val_batches(4))
            curve.append((time.perf_counter() - start, s, loss))
        else:
            transport.send_pseudograd(s, pg)
            resp = transport.recv_response(s, P + 1)
            flag, body = decode_response(resp)
            if flag == APPLY:
                model.apply_pseudo_grad(body, cfg.outer_lr, cfg.outer_momentum)
            elif flag == EVICT:
                active = False
    transport.barrier()
    transport.shutdown()
    if is_coord:
        return {"policy": policy_name, "wall_clock": time.perf_counter() - start,
                "curve": curve, "sidelines": sidelines, "evictions": evictions,
                "param_count": P, "outer_steps": len(curve)}
    return {"policy": policy_name, "rank": rank}

def _coordinator_step(transport, s, P, own_pg, policy, members, cfg):
    g = transport.open_gather(s, members, P)
    t_open = time.perf_counter()
    deadline = policy.step_open(members, now=t_open)
    arrived = [0]
    policy.record_arrival(0, 0.0)
    while True:
        for r, off in g.poll():
            if r not in arrived:
                arrived.append(r)
                policy.record_arrival(r, off)
        all_here = len(arrived) >= len(members)
        deadline_passed = deadline is not None and time.perf_counter() >= deadline
        if all_here or (deadline_passed and policy.quorum_met(arrived, members)):
            break
        if time.perf_counter() - t_open >= cfg.backend.hard_cap:
            raise TimeoutError(f"gather hard cap at step {s}: arrived {sorted(arrived)} of {members}")
        time.sleep(0.0005)
    participants, evict = policy.resolve(arrived, members)
    acc = own_pg.clone()
    n = 1
    for r in participants:
        if r != 0:
            acc += g.buffer(r)
            n += 1
    update = acc / n
    part, ev_set = set(participants), set(evict)
    sidelined = 0
    for r in [m for m in members if m != 0]:
        if r in ev_set:
            payload = encode_response(EVICT, update)
        elif r in part:
            payload = encode_response(APPLY, update)
        else:
            payload = encode_response(SIDELINE, update)
            sidelined += 1
        transport.send_response(s, r, payload)
    g.drain([m for m in members if m != 0], cfg.backend.hard_cap)
    for r in ev_set:
        if r in members:
            members.remove(r)
    return update, sidelined, len(evict)
