# test_paper_trading.py
"""Tests for paper trading system."""

import pytest
from datetime import datetime, timedelta
import tempfile
import os
import json

from position_tracker import PositionTracker, Position, PositionStatus, PositionSide
from trade_simulator import TradeSimulator, SimulatorConfig
from paper_trading_stats import PaperTradingStats


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def position_tracker(temp_dir):
    """Create a position tracker with temp storage."""
    return PositionTracker(store_path=os.path.join(temp_dir, "positions.json"))


@pytest.fixture
def trade_simulator(position_tracker):
    """Create a trade simulator."""
    return TradeSimulator(
        position_tracker=position_tracker,
        config=SimulatorConfig(
            min_edge_to_enter=5.0,
            min_confidence_to_enter=60
        ),
        bankroll=1000.0
    )


@pytest.fixture
def paper_stats(position_tracker, temp_dir):
    """Create paper trading stats."""
    return PaperTradingStats(
        position_tracker=position_tracker,
        store_path=os.path.join(temp_dir, "stats.json")
    )


class TestPositionTracker:
    """Tests for PositionTracker."""

    def test_create_position(self, position_tracker):
        """Test creating a new position."""
        pos = position_tracker.create_position(
            market_ticker="KXNBA-123",
            market_title="Lakers vs Celtics",
            sport="nba",
            game_id="game_123",
            side="YES",
            entry_price=0.45,
            entry_size_usd=20.0,
            model_prob=0.55,
            edge_pct=10.0,
            confidence_score=75,
            bucket_id="bucket_1"
        )

        assert pos is not None
        assert pos.market_ticker == "KXNBA-123"
        assert pos.side == PositionSide.YES
        assert pos.entry_price == 0.45
        assert pos.contracts == 44  # 20 / 0.45
        assert pos.is_open

    def test_has_position(self, position_tracker):
        """Test checking for existing position."""
        assert not position_tracker.has_position("KXNBA-123")

        position_tracker.create_position(
            market_ticker="KXNBA-123",
            market_title="Test",
            sport="nba",
            game_id=None,
            side="YES",
            entry_price=0.50,
            entry_size_usd=10.0,
            model_prob=0.60,
            edge_pct=10.0,
            confidence_score=70,
            bucket_id="test"
        )

        assert position_tracker.has_position("KXNBA-123")

    def test_update_price(self, position_tracker):
        """Test updating position price."""
        pos = position_tracker.create_position(
            market_ticker="KXNBA-123",
            market_title="Test",
            sport="nba",
            game_id=None,
            side="YES",
            entry_price=0.50,
            entry_size_usd=10.0,
            model_prob=0.60,
            edge_pct=10.0,
            confidence_score=70,
            bucket_id="test"
        )

        position_tracker.update_price("KXNBA-123", 0.60)
        
        updated = position_tracker.get_position("KXNBA-123")
        assert updated.current_price == 0.60
        assert updated.unrealized_pnl > 0  # Price went up, YES position profits

    def test_close_position_win(self, position_tracker):
        """Test closing a winning position."""
        pos = position_tracker.create_position(
            market_ticker="KXNBA-123",
            market_title="Test",
            sport="nba",
            game_id=None,
            side="YES",
            entry_price=0.40,
            entry_size_usd=20.0,
            model_prob=0.60,
            edge_pct=20.0,
            confidence_score=80,
            bucket_id="test"
        )

        # YES wins (settled_yes=True)
        pnl = position_tracker.close_position(
            pos.position_id,
            exit_price=1.0,
            exit_reason="Game ended",
            settled_yes=True
        )

        # Paid 40 cents, received $1 per contract
        # Contracts = 20 / 0.40 = 50
        # P&L = (1.0 - 0.40) * 50 = 30
        assert pnl == pytest.approx(30.0, rel=0.01)

        closed = position_tracker.get_position_by_id(pos.position_id)
        assert closed.status == PositionStatus.CLOSED_WIN

    def test_close_position_loss(self, position_tracker):
        """Test closing a losing position."""
        pos = position_tracker.create_position(
            market_ticker="KXNBA-123",
            market_title="Test",
            sport="nba",
            game_id=None,
            side="YES",
            entry_price=0.60,
            entry_size_usd=30.0,
            model_prob=0.70,
            edge_pct=10.0,
            confidence_score=75,
            bucket_id="test"
        )

        # YES loses (settled_yes=False)
        pnl = position_tracker.close_position(
            pos.position_id,
            exit_price=0.0,
            exit_reason="Game ended",
            settled_yes=False
        )

        # Paid 60 cents, received $0 per contract
        # Contracts = 30 / 0.60 = 50
        # P&L = -0.60 * 50 = -30
        assert pnl == pytest.approx(-30.0, rel=0.01)

        closed = position_tracker.get_position_by_id(pos.position_id)
        assert closed.status == PositionStatus.CLOSED_LOSS

    def test_add_to_position(self, position_tracker):
        """Test adding to an existing position."""
        pos = position_tracker.create_position(
            market_ticker="KXNBA-123",
            market_title="Test",
            sport="nba",
            game_id=None,
            side="YES",
            entry_price=0.50,
            entry_size_usd=20.0,
            model_prob=0.65,
            edge_pct=15.0,
            confidence_score=80,
            bucket_id="test"
        )

        initial_size = pos.total_size_usd

        success = position_tracker.add_to_position(
            pos.position_id,
            additional_price=0.45,
            additional_size_usd=10.0,
            reason="Edge increased"
        )

        assert success
        assert pos.total_size_usd == initial_size + 10.0
        assert pos.status == PositionStatus.DOUBLED_DOWN
        assert len(pos.additional_entries) == 1

    def test_persistence(self, temp_dir):
        """Test that positions persist across instances."""
        store_path = os.path.join(temp_dir, "positions.json")
        
        # Create position with first tracker
        tracker1 = PositionTracker(store_path=store_path)
        tracker1.create_position(
            market_ticker="KXNBA-123",
            market_title="Test",
            sport="nba",
            game_id=None,
            side="YES",
            entry_price=0.50,
            entry_size_usd=20.0,
            model_prob=0.60,
            edge_pct=10.0,
            confidence_score=70,
            bucket_id="test"
        )

        # Create new tracker and verify position loaded
        tracker2 = PositionTracker(store_path=store_path)
        assert tracker2.has_position("KXNBA-123")
        pos = tracker2.get_position("KXNBA-123")
        assert pos.entry_price == 0.50


class TestTradeSimulator:
    """Tests for TradeSimulator."""

    def test_skip_low_edge(self, trade_simulator):
        """Test that low edge is skipped."""
        decision = trade_simulator.evaluate_edge(
            market_ticker="KXNBA-123",
            market_title="Test",
            sport="nba",
            game_id=None,
            side="YES",
            current_price=0.50,
            model_prob=0.52,
            edge_pct=2.0,  # Below 5% threshold
            confidence_score=70,
            bucket_id="test"
        )

        assert decision.action == "skip"
        assert "below threshold" in decision.reason.lower()

    def test_skip_low_confidence(self, trade_simulator):
        """Test that low confidence is skipped."""
        decision = trade_simulator.evaluate_edge(
            market_ticker="KXNBA-123",
            market_title="Test",
            sport="nba",
            game_id=None,
            side="YES",
            current_price=0.50,
            model_prob=0.60,
            edge_pct=10.0,
            confidence_score=50,  # Below 60 threshold
            bucket_id="test"
        )

        assert decision.action == "skip"
        assert "confidence" in decision.reason.lower()

    def test_enter_new_position(self, trade_simulator):
        """Test entering a new position."""
        decision = trade_simulator.evaluate_edge(
            market_ticker="KXNBA-123",
            market_title="Test",
            sport="nba",
            game_id=None,
            side="YES",
            current_price=0.50,
            model_prob=0.65,
            edge_pct=15.0,
            confidence_score=75,
            bucket_id="test"
        )

        assert decision.action == "enter"
        assert decision.size_usd > 0
        assert decision.price == 0.50

    def test_hold_existing_position(self, trade_simulator, position_tracker):
        """Test holding when position exists and no signals."""
        # Create existing position
        position_tracker.create_position(
            market_ticker="KXNBA-123",
            market_title="Test",
            sport="nba",
            game_id=None,
            side="YES",
            entry_price=0.50,
            entry_size_usd=20.0,
            model_prob=0.60,
            edge_pct=10.0,
            confidence_score=70,
            bucket_id="test"
        )

        # Evaluate same edge — should hold
        decision = trade_simulator.evaluate_edge(
            market_ticker="KXNBA-123",
            market_title="Test",
            sport="nba",
            game_id=None,
            side="YES",
            current_price=0.52,
            model_prob=0.62,
            edge_pct=10.0,  # Same edge
            confidence_score=70,  # Same confidence
            bucket_id="test"
        )

        assert decision.action == "hold"

    def test_bail_on_edge_flip(self, trade_simulator, position_tracker):
        """Test bailing out when edge flips."""
        # Create existing position
        position_tracker.create_position(
            market_ticker="KXNBA-123",
            market_title="Test",
            sport="nba",
            game_id=None,
            side="YES",
            entry_price=0.50,
            entry_size_usd=20.0,
            model_prob=0.60,
            edge_pct=10.0,
            confidence_score=70,
            bucket_id="test"
        )

        # Edge flips negative
        decision = trade_simulator.evaluate_edge(
            market_ticker="KXNBA-123",
            market_title="Test",
            sport="nba",
            game_id=None,
            side="YES",
            current_price=0.65,
            model_prob=0.55,
            edge_pct=-10.0,  # Flipped negative
            confidence_score=70,
            bucket_id="test"
        )

        assert decision.action == "bail"

    def test_position_size_calculation(self, trade_simulator):
        """Test position sizing logic."""
        # Higher edge and confidence should give larger size
        decision1 = trade_simulator.evaluate_edge(
            market_ticker="KXNBA-1",
            market_title="Test",
            sport="nba",
            game_id=None,
            side="YES",
            current_price=0.50,
            model_prob=0.60,
            edge_pct=5.0,  # Low edge
            confidence_score=60,  # Low confidence
            bucket_id="test"
        )

        decision2 = trade_simulator.evaluate_edge(
            market_ticker="KXNBA-2",
            market_title="Test",
            sport="nba",
            game_id=None,
            side="YES",
            current_price=0.50,
            model_prob=0.70,
            edge_pct=15.0,  # High edge
            confidence_score=90,  # High confidence
            bucket_id="test"
        )

        assert decision2.size_usd > decision1.size_usd


class TestPaperTradingStats:
    """Tests for PaperTradingStats."""

    def test_record_winning_position(self, paper_stats, position_tracker):
        """Test recording a winning position."""
        pos = position_tracker.create_position(
            market_ticker="KXNBA-123",
            market_title="Test",
            sport="nba",
            game_id=None,
            side="YES",
            entry_price=0.40,
            entry_size_usd=20.0,
            model_prob=0.60,
            edge_pct=20.0,
            confidence_score=80,
            bucket_id="test"
        )

        position_tracker.close_position(
            pos.position_id,
            exit_price=1.0,
            exit_reason="Game ended",
            settled_yes=True
        )

        initial_bankroll = paper_stats.current_bankroll
        paper_stats.record_closed_position(pos)

        assert paper_stats.current_bankroll > initial_bankroll

    def test_calculate_stats(self, paper_stats, position_tracker):
        """Test calculating performance stats."""
        # Create and close some positions
        for i, (edge, won) in enumerate([
            (10.0, True),
            (15.0, True),
            (8.0, False),
            (12.0, True),
        ]):
            pos = position_tracker.create_position(
                market_ticker=f"KXNBA-{i}",
                market_title="Test",
                sport="nba",
                game_id=None,
                side="YES",
                entry_price=0.50,
                entry_size_usd=20.0,
                model_prob=0.60,
                edge_pct=edge,
                confidence_score=70,
                bucket_id="test"
            )
            position_tracker.close_position(
                pos.position_id,
                exit_price=1.0 if won else 0.0,
                exit_reason="Game ended",
                settled_yes=won
            )

        stats = paper_stats.calculate_stats()

        assert stats.total_trades == 4
        assert stats.wins == 3
        assert stats.losses == 1
        assert stats.win_rate == pytest.approx(0.75, rel=0.01)

    def test_format_stats_message(self, paper_stats, position_tracker):
        """Test formatting stats for Telegram."""
        pos = position_tracker.create_position(
            market_ticker="KXNBA-123",
            market_title="Test",
            sport="nba",
            game_id=None,
            side="YES",
            entry_price=0.50,
            entry_size_usd=20.0,
            model_prob=0.60,
            edge_pct=10.0,
            confidence_score=70,
            bucket_id="test"
        )
        position_tracker.close_position(
            pos.position_id,
            exit_price=1.0,
            exit_reason="Game ended",
            settled_yes=True
        )

        stats = paper_stats.calculate_stats()
        message = paper_stats.format_stats_message(stats)

        assert "PAPER TRADING STATS" in message
        assert "Bankroll" in message
        assert "Win" in message


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
