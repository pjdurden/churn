"""Membership policies for the gloo coordinator — a pure-Python port of the Rust
`BaselinePolicy` / `StragglerPolicy` decision logic. No torch; all time in seconds."""
from __future__ import annotations

import math
from collections import deque


def median(values):
    v = sorted(values)
    n = len(v)
    if n == 0:
        return 0.0
    if n % 2 == 1:
        return v[n // 2]
    return (v[n // 2 - 1] + v[n // 2]) / 2


def mad(values):
    if not values:
        return 0.0
    m = median(values)
    return median([abs(x - m) for x in values])


class Baseline:
    """Wait for every member; no deadline; never sideline or evict."""

    def step_open(self, members, now):
        return None

    def record_arrival(self, rank, offset):
        pass

    def quorum_met(self, arrived, members):
        """Pure predicate: would a resolve succeed now? Baseline needs everyone."""
        return bool(members) and len(arrived) >= len(members)

    def resolve(self, arrived, members):
        if members and len(arrived) >= len(members):
            return sorted(arrived), []
        return [], []


class Straggler:
    """Adaptive deadline (median + k*MAD over a rolling offset history), partial-
    participation quorum, and graduated sideline -> evict."""

    def __init__(self, k=3.0, quorum=0.75, sideline_evict_after=3, history=8, min_deadline=0.0):
        self.k = k
        self.quorum = quorum
        self.sideline_evict_after = sideline_evict_after
        self.history = history
        self.min_deadline = min_deadline
        self.round_offsets = []          # this step's arrival offsets (seconds)
        self.offset_history = deque()    # one list per recent step
        self.consecutive_sidelines = {}  # rank -> consecutive sideline count

    def deadline_offset(self):
        flat = [x for r in self.offset_history for x in r]
        if not flat:
            return None
        off = median(flat) + self.k * mad(flat)
        return max(off, self.min_deadline)

    def step_open(self, members, now):
        self.round_offsets = []
        off = self.deadline_offset()
        return None if off is None else now + off

    def record_arrival(self, rank, offset):
        self.round_offsets.append(offset)

    def quorum_met(self, arrived, members):
        """Pure predicate (no side effects): is the quorum fraction satisfied?"""
        return bool(members) and len(arrived) >= math.ceil(self.quorum * len(members))

    def resolve(self, arrived, members):
        need = math.ceil(self.quorum * len(members))
        if not members or len(arrived) < need:
            return [], []
        # fold this step's offsets into history (cap at `history` steps)
        self.offset_history.append(list(self.round_offsets))
        while len(self.offset_history) > self.history:
            self.offset_history.popleft()
        arrived_set = set(arrived)
        evict = []
        for r in sorted(members):
            if r in arrived_set:
                self.consecutive_sidelines.pop(r, None)
            else:
                c = self.consecutive_sidelines.get(r, 0) + 1
                if c >= self.sideline_evict_after:
                    evict.append(r)
                    self.consecutive_sidelines.pop(r, None)
                else:
                    self.consecutive_sidelines[r] = c
        return sorted(arrived), evict
