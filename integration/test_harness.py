"""End-to-end self-test. Small world, one badly-slowed rank, few steps. Asserts the
DIRECTION (straggler faster) with margin and that the slow rank is evicted. Run:
    .venv/bin/python test_harness.py
"""
from run_ab import default_cfg, run_ab


def main():
    cfg = default_cfg(world_size=3, outer_steps=6, slow_rank=2, slow_sleep=0.08, port=29700)
    out = run_ab(cfg)
    b, s = out["baseline"], out["straggler"]
    print(f"baseline wall={b['wall_clock']:.2f}s  straggler wall={s['wall_clock']:.2f}s  "
          f"evictions={s['evictions']} sidelines={s['sidelines']}")

    assert s["wall_clock"] < b["wall_clock"] * 0.9, (
        f"expected straggler clearly faster: baseline={b['wall_clock']:.2f} straggler={s['wall_clock']:.2f}")
    assert s["evictions"] >= 1, "the persistently-slow rank should be evicted"
    assert s["sidelines"] >= 1, "expected at least one sideline before eviction"
    print("\nSELF-TEST PASSED")


if __name__ == "__main__":
    main()
