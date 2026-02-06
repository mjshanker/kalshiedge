# trade_simulator.py
"""
Simulate trade execution.
Handles the logic of when to enter, add to, or exit positions.
"""

import logging
from datetime import datetime
from typing import Optional, Tuple
from dataclasses import dataclass

from position_tracker import PositionTracker, Position, PositionSide

# Optional import for type hints
try:
    from telegram_commands import CommandHandler
except ImportError:
    CommandHandler = None

logger = logging.getLogger(__name__)


@dataclass
class TradeDecision:
    """Result of trade decision logic."""
    action: str  # "enter", "add", "bail", "hold", "skip"
    reason: str
    size_usd: Optional[float] = None
    price: Optional[float] = None


@dataclass
class SimulatorConfig:
    """Configuration for trade simulator."""
    # Entry thresholds
    min_edge_to_enter: float = 5.0  # 5% minimum edge
    min_confidence_to_enter: int = 60

    # Position management
    add_threshold_edge_increase: float = 5.0  # Add if edge increases by 5%+
    bail_threshold_edge_flip: float = -3.0  # Bail if edge flips negative by 3%+
    bail_threshold_confidence_drop: int = 20  # Bail if confidence drops 20+ points

    # Sizing
    base_position_pct: float = 0.02  # 2% of bankroll per position
    max_position_pct: float = 0.05  # 5% max per position

    # Limits
    max_open_positions: int = 10
    max_positions_per_sport: int = 3


class TradeSimulator:
    """
    Simulate trade execution decisions.

    Decides:
    1. Should we enter a new position?
    2. Should we add to existing position?
    3. Should we bail out?
    """

    def __init__(
        self,
        position_tracker: PositionTracker,
        config: SimulatorConfig = None,
        bankroll: float = 1000.0
    ):
        self.positions = position_tracker
        self.config = config or SimulatorConfig()
        self.bankroll = bankroll
        
        # Sprint 35: Pause/resume support
        self.paused = False
        self.paused_at: Optional[datetime] = None

    def evaluate_edge(
        self,
        market_ticker: str,
        market_title: str,
        sport: str,
        game_id: Optional[str],
        side: str,
        current_price: float,
        model_prob: float,
        edge_pct: float,
        confidence_score: int,
        bucket_id: str,
        is_live: bool = False,
        event_signal_id: Optional[str] = None,
        event_signal_type: Optional[str] = None
    ) -> TradeDecision:
        """
        Evaluate an edge and decide what to do.

        This is the main entry point called by the pipeline
        when an edge is detected.
        """
        # Check if we already have a position
        existing = self.positions.get_position(market_ticker)

        if existing:
            # We have a position — check for management signals
            return self._evaluate_position_management(
                existing, current_price, model_prob, edge_pct, confidence_score
            )
        else:
            # Check if paused
            if self.paused:
                return TradeDecision(
                    action="skip",
                    reason="Trading is paused"
                )
            
            # No position — check if we should enter
            return self._evaluate_new_entry(
                market_ticker, market_title, sport, game_id,
                side, current_price, model_prob, edge_pct,
                confidence_score, bucket_id, is_live,
                event_signal_id, event_signal_type
            )

    def _evaluate_new_entry(
        self,
        market_ticker: str,
        market_title: str,
        sport: str,
        game_id: Optional[str],
        side: str,
        current_price: float,
        model_prob: float,
        edge_pct: float,
        confidence_score: int,
        bucket_id: str,
        is_live: bool,
        event_signal_id: Optional[str] = None,
        event_signal_type: Optional[str] = None
    ) -> TradeDecision:
        """Decide if we should enter a new position."""

        # Check edge threshold
        if abs(edge_pct) < self.config.min_edge_to_enter:
            return TradeDecision(
                action="skip",
                reason=f"Edge {edge_pct:.1f}% below threshold {self.config.min_edge_to_enter}%"
            )

        # Check confidence threshold
        if confidence_score < self.config.min_confidence_to_enter:
            return TradeDecision(
                action="skip",
                reason=f"Confidence {confidence_score} below threshold {self.config.min_confidence_to_enter}"
            )

        # Check position limits
        open_positions = self.positions.get_open_positions()
        if len(open_positions) >= self.config.max_open_positions:
            return TradeDecision(
                action="skip",
                reason=f"Max open positions ({self.config.max_open_positions}) reached"
            )

        sport_positions = self.positions.get_positions_for_sport(sport)
        if len(sport_positions) >= self.config.max_positions_per_sport:
            return TradeDecision(
                action="skip",
                reason=f"Max positions for {sport} ({self.config.max_positions_per_sport}) reached"
            )

        # Calculate position size
        size_usd = self._calculate_entry_size(edge_pct, confidence_score)

        # Enter the position
        position = self.positions.create_position(
            market_ticker=market_ticker,
            market_title=market_title,
            sport=sport,
            game_id=game_id,
            side=side,
            entry_price=current_price,
            entry_size_usd=size_usd,
            model_prob=model_prob,
            edge_pct=edge_pct,
            confidence_score=confidence_score,
            bucket_id=bucket_id,
            event_signal_id=event_signal_id,
            event_signal_type=event_signal_type
        )

        return TradeDecision(
            action="enter",
            reason=f"New position: {edge_pct:.1f}% edge, {confidence_score} confidence",
            size_usd=size_usd,
            price=current_price
        )

    def _evaluate_position_management(
        self,
        position: Position,
        current_price: float,
        model_prob: float,
        edge_pct: float,
        confidence_score: int
    ) -> TradeDecision:
        """Decide if we should add to or exit existing position."""

        # Update current price
        self.positions.update_price(position.market_ticker, current_price)

        # Calculate changes since entry
        edge_change = edge_pct - position.edge_pct
        confidence_change = confidence_score - position.confidence_score

        # Check for bail-out signals
        if edge_pct < self.config.bail_threshold_edge_flip:
            # Edge has flipped against us
            self.positions.close_position(
                position.position_id,
                exit_price=current_price,
                exit_reason=f"Edge flipped: {position.edge_pct:.1f}% → {edge_pct:.1f}%"
            )
            return TradeDecision(
                action="bail",
                reason=f"Edge flipped negative ({edge_pct:.1f}%), bailing out",
                price=current_price
            )

        if confidence_change < -self.config.bail_threshold_confidence_drop:
            # Confidence dropped significantly
            self.positions.close_position(
                position.position_id,
                exit_price=current_price,
                exit_reason=f"Confidence dropped: {position.confidence_score} → {confidence_score}"
            )
            return TradeDecision(
                action="bail",
                reason=f"Confidence dropped {abs(confidence_change)} points, bailing out",
                price=current_price
            )

        # Check for add signals
        if edge_change >= self.config.add_threshold_edge_increase:
            # Edge has increased — consider adding
            if position.total_size_usd < self.bankroll * self.config.max_position_pct:
                add_size = self._calculate_add_size(position, edge_pct, confidence_score)
                self.positions.add_to_position(
                    position.position_id,
                    additional_price=current_price,
                    additional_size_usd=add_size,
                    reason=f"Edge increased: {position.edge_pct:.1f}% → {edge_pct:.1f}%"
                )
                return TradeDecision(
                    action="add",
                    reason=f"Edge increased by {edge_change:.1f}%, adding ${add_size:.0f}",
                    size_usd=add_size,
                    price=current_price
                )

        # No action needed — hold
        return TradeDecision(
            action="hold",
            reason=f"Holding: edge {edge_pct:.1f}%, confidence {confidence_score}"
        )

    def _calculate_entry_size(self, edge_pct: float, confidence_score: int) -> float:
        """Calculate position size for new entry."""
        # Base size
        base_size = self.bankroll * self.config.base_position_pct

        # Scale by confidence (60 = 1x, 100 = 1.67x)
        confidence_mult = confidence_score / 60.0

        # Scale by edge (5% = 1x, 15% = 1.5x)
        edge_mult = 1.0 + (abs(edge_pct) - 5) / 20.0

        size = base_size * confidence_mult * edge_mult

        # Cap at max
        max_size = self.bankroll * self.config.max_position_pct
        return min(size, max_size)

    def _calculate_add_size(
        self,
        position: Position,
        edge_pct: float,
        confidence_score: int
    ) -> float:
        """Calculate size for position addition."""
        # Add half of original size
        add_size = position.entry_size_usd * 0.5

        # Cap to not exceed max position size
        max_total = self.bankroll * self.config.max_position_pct
        max_add = max_total - position.total_size_usd

        return min(add_size, max_add)

    def pause(self, reason: str = "Manual pause") -> None:
        """Pause new position entries."""
        self.paused = True
        self.paused_at = datetime.utcnow()
        logger.info(f"Trading paused: {reason}")
    
    def resume(self) -> None:
        """Resume position entries."""
        self.paused = False
        self.paused_at = None
        logger.info("Trading resumed")
    
    def resolve_game_end(
        self,
        game_id: str,
        winner_side: str  # "YES" or "NO" based on market
    ) -> Optional[float]:
        """
        Resolve all positions for a completed game.
        Called by outcome_tracker when game ends.
        """
        settled_yes = (winner_side == "YES")
        total_pnl = 0.0

        for position in self.positions.get_open_positions():
            if position.game_id == game_id:
                pnl = self.positions.close_position(
                    position.position_id,
                    exit_price=1.0 if settled_yes else 0.0,
                    exit_reason="Game ended",
                    settled_yes=settled_yes
                )
                if pnl:
                    total_pnl += pnl

        return total_pnl if total_pnl != 0 else None
