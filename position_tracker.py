# position_tracker.py
"""
Track simulated positions.

A position represents a simulated bet on a market.
Once a position exists, we don't alert again unless there's a position management signal.
"""

import os
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from enum import Enum

logger = logging.getLogger(__name__)


class PositionStatus(Enum):
    """Position lifecycle states."""
    OPEN = "open"
    CLOSED_WIN = "closed_win"
    CLOSED_LOSS = "closed_loss"
    CLOSED_PUSH = "closed_push"  # Break-even
    BAILED_OUT = "bailed_out"  # Exited early at loss
    DOUBLED_DOWN = "doubled_down"  # Added to position


class PositionSide(Enum):
    """Which side of the market."""
    YES = "YES"
    NO = "NO"


@dataclass
class Position:
    """A simulated position."""
    position_id: str
    market_ticker: str
    market_title: str
    sport: str
    game_id: Optional[str]

    # Entry
    side: PositionSide
    entry_price: float
    entry_size_usd: float
    contracts: int
    entry_time: datetime

    # Context at entry
    model_prob: float
    edge_pct: float
    confidence_score: int
    bucket_id: str

    # Current state
    status: PositionStatus = PositionStatus.OPEN
    current_price: Optional[float] = None
    last_updated: Optional[datetime] = None

    # Additions (if doubled down)
    additional_entries: List[Dict] = field(default_factory=list)
    total_size_usd: float = 0.0
    avg_entry_price: float = 0.0

    # Exit
    exit_price: Optional[float] = None
    exit_time: Optional[datetime] = None
    exit_reason: Optional[str] = None

    # P&L
    realized_pnl: float = 0.0
    unrealized_pnl: float = 0.0

    # Sprint 35: Event signal tracking
    event_signal_id: Optional[str] = None
    event_signal_type: Optional[str] = None  # "injury", "sharp_move", etc.
    news_driven: bool = False

    def __post_init__(self):
        if self.total_size_usd == 0:
            self.total_size_usd = self.entry_size_usd
        if self.avg_entry_price == 0:
            self.avg_entry_price = self.entry_price

    @property
    def is_open(self) -> bool:
        return self.status == PositionStatus.OPEN

    @property
    def total_contracts(self) -> int:
        base = self.contracts
        for add in self.additional_entries:
            base += add.get("contracts", 0)
        return base

    def calculate_unrealized_pnl(self, current_price: float) -> float:
        """Calculate unrealized P&L at current price."""
        if self.side == PositionSide.YES:
            # Bought YES: profit if price goes up or settles YES
            price_change = current_price - self.avg_entry_price
        else:
            # Bought NO: profit if price goes down or settles NO
            price_change = self.avg_entry_price - current_price
        return price_change * self.total_contracts

    def calculate_settlement_pnl(self, settled_yes: bool) -> float:
        """Calculate P&L at settlement."""
        if self.side == PositionSide.YES:
            if settled_yes:
                # YES won: receive $1 per contract, paid avg_entry_price
                return (1.0 - self.avg_entry_price) * self.total_contracts
            else:
                # YES lost: lose entire stake
                return -self.avg_entry_price * self.total_contracts
        else:
            # Bought NO
            if not settled_yes:
                # NO won
                return (1.0 - self.avg_entry_price) * self.total_contracts
            else:
                # NO lost
                return -self.avg_entry_price * self.total_contracts


class PositionTracker:
    """
    Track all simulated positions.

    Key responsibilities:
    1. Create positions when edges are taken
    2. Check if position exists (for alert deduplication)
    3. Update positions with current prices
    4. Close positions and calculate P&L
    """

    def __init__(self, store_path: str = "data/positions.json"):
        self.store_path = store_path
        self.positions: Dict[str, Position] = {}
        self._load()

    def _load(self):
        """Load persisted positions."""
        if os.path.exists(self.store_path):
            try:
                with open(self.store_path, 'r') as f:
                    data = json.load(f)
                for pos_id, pos_data in data.get("positions", {}).items():
                    pos_data["side"] = PositionSide(pos_data["side"])
                    pos_data["status"] = PositionStatus(pos_data["status"])
                    pos_data["entry_time"] = datetime.fromisoformat(pos_data["entry_time"])
                    if pos_data.get("last_updated"):
                        pos_data["last_updated"] = datetime.fromisoformat(pos_data["last_updated"])
                    if pos_data.get("exit_time"):
                        pos_data["exit_time"] = datetime.fromisoformat(pos_data["exit_time"])
                    self.positions[pos_id] = Position(**pos_data)
                logger.info(f"Loaded {len(self.positions)} positions")
            except Exception as e:
                logger.error(f"Error loading positions: {e}")

    def _save(self):
        """Persist positions."""
        os.makedirs(os.path.dirname(self.store_path), exist_ok=True)
        data = {"positions": {}, "last_updated": datetime.utcnow().isoformat()}

        for pos_id, pos in self.positions.items():
            data["positions"][pos_id] = {
                "position_id": pos.position_id,
                "market_ticker": pos.market_ticker,
                "market_title": pos.market_title,
                "sport": pos.sport,
                "game_id": pos.game_id,
                "side": pos.side.value,
                "entry_price": pos.entry_price,
                "entry_size_usd": pos.entry_size_usd,
                "contracts": pos.contracts,
                "entry_time": pos.entry_time.isoformat(),
                "model_prob": pos.model_prob,
                "edge_pct": pos.edge_pct,
                "confidence_score": pos.confidence_score,
                "bucket_id": pos.bucket_id,
                "status": pos.status.value,
                "current_price": pos.current_price,
                "last_updated": pos.last_updated.isoformat() if pos.last_updated else None,
                "additional_entries": pos.additional_entries,
                "total_size_usd": pos.total_size_usd,
                "avg_entry_price": pos.avg_entry_price,
                "exit_price": pos.exit_price,
                "exit_time": pos.exit_time.isoformat() if pos.exit_time else None,
                "exit_reason": pos.exit_reason,
                "realized_pnl": pos.realized_pnl,
                "unrealized_pnl": pos.unrealized_pnl,
                "event_signal_id": pos.event_signal_id,
                "event_signal_type": pos.event_signal_type,
                "news_driven": pos.news_driven
            }

        with open(self.store_path, 'w') as f:
            json.dump(data, f, indent=2)

    def has_position(self, market_ticker: str) -> bool:
        """Check if we have an open position in this market."""
        for pos in self.positions.values():
            if pos.market_ticker == market_ticker and pos.is_open:
                return True
        return False

    def get_position(self, market_ticker: str) -> Optional[Position]:
        """Get open position for a market."""
        for pos in self.positions.values():
            if pos.market_ticker == market_ticker and pos.is_open:
                return pos
        return None

    def get_position_by_id(self, position_id: str) -> Optional[Position]:
        """Get position by ID."""
        return self.positions.get(position_id)

    def get_open_positions(self) -> List[Position]:
        """Get all open positions."""
        return [p for p in self.positions.values() if p.is_open]

    def get_positions_for_sport(self, sport: str) -> List[Position]:
        """Get open positions for a sport."""
        return [p for p in self.positions.values() if p.sport == sport and p.is_open]

    def create_position(
        self,
        market_ticker: str,
        market_title: str,
        sport: str,
        game_id: Optional[str],
        side: str,
        entry_price: float,
        entry_size_usd: float,
        model_prob: float,
        edge_pct: float,
        confidence_score: int,
        bucket_id: str,
        event_signal_id: Optional[str] = None,
        event_signal_type: Optional[str] = None
    ) -> Position:
        """
        Create a new simulated position.
        Called when edge is first detected and we "take" it.
        """
        # Generate position ID
        pos_id = f"pos_{market_ticker}_{datetime.utcnow().strftime('%Y%m%d%H%M%S')}"

        # Calculate contracts
        contracts = int(entry_size_usd / entry_price)

        position = Position(
            position_id=pos_id,
            market_ticker=market_ticker,
            market_title=market_title,
            sport=sport,
            game_id=game_id,
            side=PositionSide(side),
            entry_price=entry_price,
            entry_size_usd=entry_size_usd,
            contracts=contracts,
            entry_time=datetime.utcnow(),
            model_prob=model_prob,
            edge_pct=edge_pct,
            confidence_score=confidence_score,
            bucket_id=bucket_id,
            current_price=entry_price,
            last_updated=datetime.utcnow(),
            event_signal_id=event_signal_id,
            event_signal_type=event_signal_type,
            news_driven=bool(event_signal_id)
        )

        self.positions[pos_id] = position
        self._save()

        logger.info(
            f"Created position: {pos_id} | {side} {market_ticker} @ {entry_price:.2f} | "
            f"${entry_size_usd:.2f} ({contracts} contracts)"
        )

        return position

    def update_price(self, market_ticker: str, current_price: float):
        """Update current price for a position."""
        pos = self.get_position(market_ticker)
        if pos:
            pos.current_price = current_price
            pos.last_updated = datetime.utcnow()
            pos.unrealized_pnl = pos.calculate_unrealized_pnl(current_price)
            self._save()

    def add_to_position(
        self,
        position_id: str,
        additional_price: float,
        additional_size_usd: float,
        reason: str
    ) -> bool:
        """
        Add to an existing position (double down).
        """
        pos = self.get_position_by_id(position_id)
        if not pos or not pos.is_open:
            return False

        additional_contracts = int(additional_size_usd / additional_price)

        # Record the addition
        pos.additional_entries.append({
            "price": additional_price,
            "size_usd": additional_size_usd,
            "contracts": additional_contracts,
            "time": datetime.utcnow().isoformat(),
            "reason": reason
        })

        # Update totals
        old_total = pos.total_size_usd
        pos.total_size_usd += additional_size_usd

        # Recalculate average entry
        pos.avg_entry_price = (
            (pos.avg_entry_price * old_total + additional_price * additional_size_usd)
            / pos.total_size_usd
        )

        pos.status = PositionStatus.DOUBLED_DOWN
        self._save()

        logger.info(
            f"Added to position {position_id}: +${additional_size_usd:.2f} @ {additional_price:.2f} | "
            f"Total now ${pos.total_size_usd:.2f}"
        )

        return True

    def close_position(
        self,
        position_id: str,
        exit_price: float,
        exit_reason: str,
        settled_yes: Optional[bool] = None
    ) -> Optional[float]:
        """
        Close a position and calculate P&L.

        Args:
            position_id: Position to close
            exit_price: Price at exit (or settlement)
            exit_reason: Why we're closing
            settled_yes: If settled, did YES win? (for settlement P&L)

        Returns:
            Realized P&L in dollars
        """
        pos = self.get_position_by_id(position_id)
        if not pos:
            return None

        pos.exit_price = exit_price
        pos.exit_time = datetime.utcnow()
        pos.exit_reason = exit_reason

        # Calculate P&L
        if settled_yes is not None:
            # Game ended, calculate settlement P&L
            pos.realized_pnl = pos.calculate_settlement_pnl(settled_yes)
            pos.status = PositionStatus.CLOSED_WIN if pos.realized_pnl > 0 else PositionStatus.CLOSED_LOSS
        else:
            # Early exit (bailed out)
            pos.realized_pnl = pos.calculate_unrealized_pnl(exit_price)
            pos.status = PositionStatus.BAILED_OUT

        # Handle near-zero P&L as push
        if abs(pos.realized_pnl) < 0.50:
            pos.status = PositionStatus.CLOSED_PUSH

        self._save()

        logger.info(
            f"Closed position {position_id}: {exit_reason} | "
            f"P&L: ${pos.realized_pnl:+.2f} | Status: {pos.status.value}"
        )

        return pos.realized_pnl

    def get_closed_positions(
        self,
        since: Optional[datetime] = None
    ) -> List[Position]:
        """Get closed positions, optionally since a date."""
        closed = [p for p in self.positions.values() if not p.is_open]
        if since:
            closed = [p for p in closed if p.exit_time and p.exit_time >= since]
        return sorted(closed, key=lambda p: p.exit_time or datetime.min, reverse=True)
