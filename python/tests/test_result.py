from churn.result import Metrics, Event, parse_trace, AbResult


def test_metrics_from_dict_and_utilization():
    m = Metrics.from_dict({
        "wall_clock": 2110, "outer_steps_completed": 1, "compute_busy_time": 750,
        "straggler_stall_time": 250, "joiner_stall_time": 0, "evictions": 0, "sidelines": 0,
    })
    assert m.wall_clock == 2110
    assert m.utilization() == 0.75


def test_metrics_utilization_is_one_when_no_time():
    m = Metrics.from_dict({
        "wall_clock": 0, "outer_steps_completed": 0, "compute_busy_time": 0,
        "straggler_stall_time": 0, "joiner_stall_time": 0, "evictions": 0, "sidelines": 0,
    })
    assert m.utilization() == 1.0


def test_parse_trace_into_typed_events():
    jsonl = (
        '{"kind":"BarrierOpened","at":100,"round":0,"deadline":null}\n'
        '{"kind":"WorkerSidelined","at":110,"id":3,"round":0}\n'
    )
    events = parse_trace(jsonl)
    assert [e.kind for e in events] == ["BarrierOpened", "WorkerSidelined"]
    assert events[1].data["id"] == 3
    assert events[0].at == 100


def test_ab_result_deltas():
    base = Metrics.from_dict({"wall_clock": 100, "outer_steps_completed": 1, "compute_busy_time": 50,
                              "straggler_stall_time": 50, "joiner_stall_time": 0, "evictions": 0, "sidelines": 0})
    strag = Metrics.from_dict({"wall_clock": 50, "outer_steps_completed": 1, "compute_busy_time": 50,
                               "straggler_stall_time": 0, "joiner_stall_time": 0, "evictions": 1, "sidelines": 2})
    ab = AbResult(baseline=base, straggler=strag)
    assert ab.wall_clock_speedup == 2.0
    assert ab.utilization_gain == 0.5  # 1.0 - 0.5
    assert ab.stall_reduction == 50
