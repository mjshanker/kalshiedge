#!/usr/bin/env python3
"""Sprint 27 tests: edge persistence tracker.

Repo uses lightweight script-style tests (no pytest dependency).
Run:
  python3 test_edge_persistence.py
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from edge_persistence import EdgePersistenceTracker, EdgeStatus, PersistenceConfig


def _t0() -> datetime:
    return datetime(2026, 2, 1, 12, 0, 0, tzinfo=timezone.utc)


def _assert(name: str, cond: bool) -> bool:
    if cond:
        print(f"✅ {name}")
        return True
    print(f"❌ {name}")
    return False


def test_new_edge_starts_tracking() -> bool:
    tr = EdgePersistenceTracker(PersistenceConfig())
    status = tr.record_edge(game_id="g1", sport="nba", edge_pct=10.0, price=0.60, now=_t0())
    rec = tr.get_record(game_id="g1", sport="nba")
    return _assert("New edge starts tracking", status == EdgeStatus.TRACKING and rec is not None and rec.check_count == 1)


def test_recheck_updates_count() -> bool:
    tr = EdgePersistenceTracker(PersistenceConfig())
    t0 = _t0()
    tr.record_edge(game_id="g1", sport="nba", edge_pct=10.0, price=0.60, now=t0)
    status = tr.record_edge(game_id="g1", sport="nba", edge_pct=10.5, price=0.605, now=t0 + timedelta(seconds=30))
    rec = tr.get_record(game_id="g1", sport="nba")
    return _assert("Re-check updates count", status == EdgeStatus.TRACKING and rec is not None and rec.check_count == 2)


def test_edge_approved_after_persistence() -> bool:
    cfg = PersistenceConfig(min_persistence_seconds=120, min_checks=3)
    tr = EdgePersistenceTracker(cfg)
    t0 = _t0()

    tr.record_edge(game_id="g1", sport="nba", edge_pct=10.0, price=0.60, now=t0)
    tr.record_edge(game_id="g1", sport="nba", edge_pct=10.1, price=0.601, now=t0 + timedelta(seconds=30))
    status = tr.record_edge(game_id="g1", sport="nba", edge_pct=10.2, price=0.602, now=t0 + timedelta(seconds=120))

    return _assert("Edge approved after persistence", status == EdgeStatus.APPROVED)


def test_large_edge_fast_tracked() -> bool:
    tr = EdgePersistenceTracker(PersistenceConfig(fast_track_edge_pct=15.0))
    status = tr.record_edge(game_id="g1", sport="nba", edge_pct=16.0, price=0.60, now=_t0())
    return _assert("Large edge fast-tracked", status == EdgeStatus.APPROVED)


def test_price_instability_discards_edge() -> bool:
    tr = EdgePersistenceTracker(PersistenceConfig(price_stability_threshold=0.02))
    t0 = _t0()

    tr.record_edge(game_id="g1", sport="nba", edge_pct=10.0, price=0.60, now=t0)
    status = tr.record_edge(game_id="g1", sport="nba", edge_pct=10.0, price=0.63, now=t0 + timedelta(seconds=30))

    return _assert(
        "Price instability discards edge",
        status == EdgeStatus.DISCARDED and tr.get_record(game_id="g1", sport="nba") is None,
    )


def main() -> bool:
    print("=" * 60)
    print("SPRINT 27: Edge Persistence Tests")
    print("=" * 60)

    tests = [
        test_new_edge_starts_tracking,
        test_recheck_updates_count,
        test_edge_approved_after_persistence,
        test_large_edge_fast_tracked,
        test_price_instability_discards_edge,
    ]

    results = [t() for t in tests]
    passed = sum(1 for r in results if r)
    total = len(results)

    print("=" * 60)
    print(f"EdgePersistence: {passed}/{total} passed")
    if passed == total:
        print("All edge persistence tests passed!")
        return True
    print(f"{total - passed} test(s) failed")
    return False


if __name__ == "__main__":
    ok = main()
    raise SystemExit(0 if ok else 1)
