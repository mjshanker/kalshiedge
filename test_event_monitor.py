import asyncio
from datetime import timedelta

import pytest

from event_monitor import EventMonitor, EventMonitorConfig
from event_signals import (
    EventSignal,
    EventSignalStore,
    EventType,
    ImpactLevel,
    get_player_importance,
    score_event_impact,
)
from event_sources.odds_movement import OddsMovementDetector


class TestEventSignals:
    def test_player_importance_maps(self):
        assert get_player_importance(sport="nba", player_name="LeBron James") > 1.0
        assert get_player_importance(sport="nfl", player_name="Patrick Mahomes") > 1.0
        assert get_player_importance(sport="nba", player_name="Some Bench Guy") == 1.0

    def test_impact_scoring_levels(self):
        s1, lvl1 = score_event_impact(sport="nba", event_type=EventType.INJURY_OUT, player_name="LeBron James")
        assert s1 > 0
        assert lvl1 in (ImpactLevel.MEDIUM, ImpactLevel.HIGH, ImpactLevel.CRITICAL)

        s2, lvl2 = score_event_impact(sport="nba", event_type=EventType.INJURY_OUT, player_name="Some Bench Guy")
        assert s2 > 0
        # star should be >= bench
        assert s1 >= s2

    def test_store_dedup_and_persistence(self, tmp_path):
        p = tmp_path / "signals.json"
        store = EventSignalStore(path=p, dedup_ttl=timedelta(minutes=60))

        sig = EventSignal(sport="nba", event_type=EventType.INJURY_OUT, team="LAL", player_name="LeBron James")
        assert store.add(sig) is True
        assert store.add(sig) is False  # dedup

        # reload from disk
        store2 = EventSignalStore(path=p, dedup_ttl=timedelta(minutes=60))
        assert len(store2.list_signals()) == 1


class TestOddsMovementDetector:
    def test_detects_sharp_move(self):
        det = OddsMovementDetector(move_threshold=0.05, window_seconds=600)
        out1 = det.ingest_tick(market_id="M1", price_yes=0.50, volume=10, ts=1000, sport="nba")
        assert out1 == []
        out2 = det.ingest_tick(market_id="M1", price_yes=0.53, volume=10, ts=1100, sport="nba")
        assert out2
        assert any(s.event_type == EventType.ODDS_MOVEMENT for s in out2)

    def test_ignores_small_moves(self):
        det = OddsMovementDetector(move_threshold=0.05, window_seconds=600)
        det.ingest_tick(market_id="M1", price_yes=0.50, volume=10, ts=1000, sport="nba")
        out = det.ingest_tick(market_id="M1", price_yes=0.51, volume=10, ts=1100, sport="nba")
        assert out == []


@pytest.mark.asyncio
class TestEventMonitorIntegration:
    async def test_callback_fires_and_team_adjustments(self, tmp_path):
        cfg = EventMonitorConfig(enabled=True, enable_injuries=False)
        mon = EventMonitor(cfg)
        mon.store = EventSignalStore(path=tmp_path / "signals.json")

        seen = []

        async def cb(sig):
            seen.append(sig)

        mon.register_callback(cb)

        sig = EventSignal(
            sport="nba",
            event_type=EventType.INJURY_OUT,
            impact_level=ImpactLevel.HIGH,
            team="LAL",
            player_name="LeBron James",
            headline="LeBron James (LAL) ruled OUT",
            impact_score=1.1,
        )

        await mon.process_signal(sig)
        assert len(seen) == 1
        assert mon.get_adjustment_for_team(sport="nba", team="LAL") < 0
        assert mon.should_bypass_persistence(sport="nba", team="LAL") is True
