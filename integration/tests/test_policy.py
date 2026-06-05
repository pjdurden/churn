"""Unit tests for the pure-Python policy logic (no torch). Run: python3 test_policy.py"""
from churn_bench.policy import Baseline, Straggler, median, mad


def test_median_and_mad():
    assert median([5, 1, 3]) == 3
    assert median([1, 3, 5, 9]) == 4.0          # (3+5)/2
    assert mad([10, 12, 14, 100]) == 2.0        # median(|x-13|) = median([3,1,1,87]) = 2


def test_baseline_waits_for_everyone():
    p = Baseline()
    assert p.step_open([0, 1, 2], 100.0) is None          # no deadline
    parts, evict = p.resolve(arrived=[0, 1], members=[0, 1, 2])
    assert parts == [] and evict == []                    # not all arrived -> no resolution
    parts, evict = p.resolve(arrived=[0, 1, 2], members=[0, 1, 2])
    assert parts == [0, 1, 2] and evict == []


def test_straggler_cold_start_has_no_deadline():
    p = Straggler(k=3.0, quorum=0.75, sideline_evict_after=3)
    assert p.step_open([0, 1, 2, 3], 100.0) is None       # empty history


def test_straggler_deadline_from_history():
    p = Straggler(k=2.0, quorum=0.75, min_deadline=0.0)
    # seed one round of offsets, then the next step_open returns median + k*mad
    p.record_arrival(0, 0.0); p.record_arrival(1, 0.010); p.record_arrival(2, 0.012); p.record_arrival(3, 0.100)
    p.resolve(arrived=[0, 1, 2, 3], members=[0, 1, 2, 3])  # folds the offsets into history
    off = p.deadline_offset()
    # median([0,10,12,100]ms)=(10+12)/2=11ms; mad=median([11,1,1,89])=6ms; off=11+2*6=23ms
    assert abs(off - 0.023) < 1e-9


def test_straggler_quorum_and_graduated_evict():
    p = Straggler(k=3.0, quorum=0.75, sideline_evict_after=3)
    m = [0, 1, 2, 3]
    # 3 of 4 arrived (ceil(0.75*4)=3) -> resolve with those, sideline rank 3
    parts, evict = p.resolve(arrived=[0, 1, 2], members=m)
    assert parts == [0, 1, 2] and evict == []
    assert p.consecutive_sidelines.get(3) == 1
    parts, evict = p.resolve(arrived=[0, 1, 2], members=m)   # sideline 2
    parts, evict = p.resolve(arrived=[0, 1, 2], members=m)   # sideline 3 -> evict
    assert evict == [3]


def test_straggler_below_quorum_waits():
    p = Straggler(k=3.0, quorum=0.75, sideline_evict_after=3)
    parts, evict = p.resolve(arrived=[0, 1], members=[0, 1, 2, 3])  # 2 < ceil(3)
    assert parts == [] and evict == []


def test_quorum_met_predicate_is_pure():
    b = Baseline()
    assert b.quorum_met([0, 1, 2], [0, 1, 2]) is True
    assert b.quorum_met([0, 1], [0, 1, 2]) is False
    s = Straggler(quorum=0.75)
    assert s.quorum_met([0, 1, 2], [0, 1, 2, 3]) is True   # ceil(0.75*4)=3
    assert s.quorum_met([0, 1], [0, 1, 2, 3]) is False
    # pure: querying must not mutate history or sideline counters
    assert list(s.offset_history) == [] and s.consecutive_sidelines == {}


def test_timely_arrival_resets_counter():
    p = Straggler(k=3.0, quorum=0.75, sideline_evict_after=3)
    m = [0, 1, 2, 3]
    p.resolve(arrived=[0, 1, 2], members=m)            # rank 3 sidelined -> 1
    assert p.consecutive_sidelines.get(3) == 1
    p.resolve(arrived=[0, 1, 2, 3], members=m)         # rank 3 timely -> cleared
    assert 3 not in p.consecutive_sidelines


if __name__ == "__main__":
    import sys
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"\n{len(fns)} passed")
    sys.exit(0)
