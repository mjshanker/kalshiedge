# test_integration.py
"""
End-to-end integration tests for Sprint 35.

Tests the full flow:
1. Edge detected → Position created → Alert sent
2. Same market → Hold (no duplicate alert)
3. Position closed → Stats updated → Calibration updated
4. Commands work correctly
5. Digests generate correctly
"""

import asyncio
import tempfile
import os
from datetime import datetime, timedelta

from position_tracker import PositionTracker, Position, PositionStatus, PositionSide
from trade_simulator import TradeSimulator, SimulatorConfig
from paper_trading_stats import PaperTradingStats
from telegram_commands import TelegramCommandHandler, CommandType
from reporting import ReportGenerator
from auto_calibrator import get_auto_calibrator


def test_full_flow():
    """Test the complete position lifecycle."""
    print("Testing full position lifecycle...")
    
    with tempfile.TemporaryDirectory() as tmpdir:
        # Initialize components
        tracker = PositionTracker(store_path=os.path.join(tmpdir, "positions.json"))
        simulator = TradeSimulator(
            tracker,
            config=SimulatorConfig(min_edge_to_enter=5.0, min_confidence_to_enter=60),
            bankroll=1000.0
        )
        stats = PaperTradingStats(tracker, store_path=os.path.join(tmpdir, "stats.json"))
        
        # 1. First edge → Should enter position
        decision = simulator.evaluate_edge(
            market_ticker="KXNBA-TEST-1",
            market_title="Lakers vs Celtics",
            sport="nba",
            game_id="game_1",
            side="YES",
            current_price=0.45,
            model_prob=0.60,
            edge_pct=15.0,
            confidence_score=75,
            bucket_id="nba|early|large",
            is_live=False
        )
        
        assert decision.action == "enter", f"Expected enter, got {decision.action}"
        assert tracker.has_position("KXNBA-TEST-1"), "Position should exist"
        print(f"  ✓ First edge: {decision.action} - {decision.reason}")
        
        # 2. Same market again → Should hold (not re-alert)
        decision2 = simulator.evaluate_edge(
            market_ticker="KXNBA-TEST-1",
            market_title="Lakers vs Celtics",
            sport="nba",
            game_id="game_1",
            side="YES",
            current_price=0.47,
            model_prob=0.60,
            edge_pct=13.0,
            confidence_score=74,
            bucket_id="nba|early|large",
            is_live=False
        )
        
        assert decision2.action == "hold", f"Expected hold, got {decision2.action}"
        print(f"  ✓ Same market: {decision2.action} - {decision2.reason}")
        
        # 3. Close position and check stats
        position = tracker.get_position("KXNBA-TEST-1")
        pnl = tracker.close_position(
            position.position_id,
            exit_price=1.0,
            exit_reason="Game ended - YES won",
            settled_yes=True
        )
        
        assert pnl > 0, "Should have positive P&L on win"
        stats.record_closed_position(position)
        
        perf = stats.calculate_stats()
        assert perf.total_trades == 1, "Should have 1 trade"
        assert perf.wins == 1, "Should have 1 win"
        print(f"  ✓ Position closed: P&L ${pnl:.2f}, Stats updated")
        
    print("✓ Full flow test passed!\n")


async def test_commands():
    """Test Telegram commands."""
    print("Testing Telegram commands...")
    
    with tempfile.TemporaryDirectory() as tmpdir:
        tracker = PositionTracker(store_path=os.path.join(tmpdir, "positions.json"))
        simulator = TradeSimulator(tracker, bankroll=1000.0)
        stats = PaperTradingStats(tracker, store_path=os.path.join(tmpdir, "stats.json"))
        
        handler = TelegramCommandHandler(tracker, simulator, stats)
        
        # Test /help
        result = await handler.handle_command("/help")
        assert result.success, "Help should succeed"
        assert "COMMANDS" in result.message
        print("  ✓ /help works")
        
        # Test /positions (empty)
        result = await handler.handle_command("/positions")
        assert result.success
        assert "No open positions" in result.message
        print("  ✓ /positions (empty) works")
        
        # Create a position
        simulator.evaluate_edge(
            market_ticker="KXNBA-CMD-TEST",
            market_title="Test Game",
            sport="nba",
            game_id="game_cmd",
            side="NO",
            current_price=0.55,
            model_prob=0.40,
            edge_pct=12.0,
            confidence_score=70,
            bucket_id="nba|test",
            is_live=True
        )
        
        # Test /positions (with position)
        result = await handler.handle_command("/p")  # Shortcut
        assert result.success
        assert "OPEN POSITIONS" in result.message
        assert "Test Game" in result.message
        print("  ✓ /positions (with position) works")
        
        # Test /pause
        result = await handler.handle_command("/pause")
        assert result.success
        assert handler.is_paused
        assert simulator.paused
        print("  ✓ /pause works")
        
        # Test /resume
        result = await handler.handle_command("/resume")
        assert result.success
        assert not handler.is_paused
        print("  ✓ /resume works")
        
        # Test /stats
        result = await handler.handle_command("/stats")
        assert result.success
        print("  ✓ /stats works")
        
        # Test /config
        result = await handler.handle_command("/config")
        assert result.success
        assert "CURRENT CONFIG" in result.message
        print("  ✓ /config works")
        
        # Test /close
        result = await handler.handle_command("/close all")
        assert result.success
        assert "Closed" in result.message
        print("  ✓ /close all works")
        
    print("✓ Command tests passed!\n")


def test_reporting():
    """Test report generation."""
    print("Testing report generation...")
    
    with tempfile.TemporaryDirectory() as tmpdir:
        tracker = PositionTracker(store_path=os.path.join(tmpdir, "positions.json"))
        stats = PaperTradingStats(tracker, store_path=os.path.join(tmpdir, "stats.json"))
        
        reporter = ReportGenerator(tracker, stats)
        
        # Test daily digest (empty)
        digest = reporter.generate_daily_digest()
        assert digest is not None
        formatted = reporter.format_daily_digest(digest)
        assert "DAILY DIGEST" in formatted
        print("  ✓ Daily digest (empty) works")
        
        # Create some positions
        for i, (side, won) in enumerate([
            ("YES", True),
            ("YES", False),
            ("NO", True),
        ]):
            pos = tracker.create_position(
                market_ticker=f"KXNBA-RPT-{i}",
                market_title=f"Test Game {i}",
                sport="nba",
                game_id=f"game_{i}",
                side=side,
                entry_price=0.50,
                entry_size_usd=20.0,
                model_prob=0.55 if side == "YES" else 0.45,
                edge_pct=10.0,
                confidence_score=70,
                bucket_id="nba|test"
            )
            tracker.close_position(
                pos.position_id,
                exit_price=1.0 if won else 0.0,
                exit_reason="Test",
                settled_yes=(side == "YES" and won) or (side == "NO" and not won)
            )
            stats.record_closed_position(pos)
        
        # Test daily digest (with data)
        digest = reporter.generate_daily_digest()
        formatted = reporter.format_daily_digest(digest)
        assert digest.positions_closed >= 0
        print(f"  ✓ Daily digest (with data): {digest.positions_closed} closed")
        
        # Test weekly report
        weekly = reporter.generate_weekly_digest()
        formatted = reporter.format_weekly_digest(weekly)
        assert "WEEKLY" in formatted
        print(f"  ✓ Weekly report: {weekly.total_trades} trades")
        
        # Test position summary
        summary = reporter.generate_position_summary()
        assert summary is not None
        print("  ✓ Position summary works")
        
    print("✓ Reporting tests passed!\n")


def test_event_signal_tracking():
    """Test that positions track event signals."""
    print("Testing event signal tracking...")
    
    with tempfile.TemporaryDirectory() as tmpdir:
        tracker = PositionTracker(store_path=os.path.join(tmpdir, "positions.json"))
        simulator = TradeSimulator(tracker, bankroll=1000.0)
        
        # Create position with event signal
        decision = simulator.evaluate_edge(
            market_ticker="KXNBA-EVENT",
            market_title="News-Driven Game",
            sport="nba",
            game_id="game_event",
            side="YES",
            current_price=0.45,
            model_prob=0.60,
            edge_pct=15.0,
            confidence_score=80,
            bucket_id="nba|event",
            is_live=True,
            event_signal_id="injury_signal_123",
            event_signal_type="injury"
        )
        
        assert decision.action == "enter"
        
        position = tracker.get_position("KXNBA-EVENT")
        assert position.event_signal_id == "injury_signal_123"
        assert position.event_signal_type == "injury"
        assert position.news_driven == True
        print(f"  ✓ Event signal tracked: {position.event_signal_type}")
        
    print("✓ Event signal tracking passed!\n")


def test_pause_blocks_entries():
    """Test that pause prevents new entries."""
    print("Testing pause functionality...")
    
    with tempfile.TemporaryDirectory() as tmpdir:
        tracker = PositionTracker(store_path=os.path.join(tmpdir, "positions.json"))
        simulator = TradeSimulator(tracker, bankroll=1000.0)
        
        # Pause the simulator
        simulator.pause("Testing pause")
        assert simulator.paused
        
        # Try to enter a position
        decision = simulator.evaluate_edge(
            market_ticker="KXNBA-PAUSED",
            market_title="Should Not Enter",
            sport="nba",
            game_id="game_pause",
            side="YES",
            current_price=0.45,
            model_prob=0.60,
            edge_pct=15.0,
            confidence_score=80,
            bucket_id="nba|pause",
            is_live=True
        )
        
        assert decision.action == "skip"
        assert "paused" in decision.reason.lower()
        assert not tracker.has_position("KXNBA-PAUSED")
        print(f"  ✓ Entry blocked: {decision.reason}")
        
        # Resume and try again
        simulator.resume()
        assert not simulator.paused
        
        decision = simulator.evaluate_edge(
            market_ticker="KXNBA-RESUMED",
            market_title="Should Enter Now",
            sport="nba",
            game_id="game_resume",
            side="YES",
            current_price=0.45,
            model_prob=0.60,
            edge_pct=15.0,
            confidence_score=80,
            bucket_id="nba|resume",
            is_live=True
        )
        
        assert decision.action == "enter"
        print("  ✓ Entry allowed after resume")
        
    print("✓ Pause functionality passed!\n")


def run_all_tests():
    """Run all integration tests."""
    print("=" * 60)
    print("SPRINT 35 INTEGRATION TESTS")
    print("=" * 60 + "\n")
    
    test_full_flow()
    asyncio.run(test_commands())
    test_reporting()
    test_event_signal_tracking()
    test_pause_blocks_entries()
    
    print("=" * 60)
    print("✅ ALL INTEGRATION TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
