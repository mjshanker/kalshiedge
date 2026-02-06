"""bankroll_tracker.py

Simple JSON-persisted bankroll + position tracker.

This module is intentionally dependency-light so it can be imported
by sizing / trading code without pulling the whole stack.

Data model notes
----------------
- `bankroll` is the current liquid bankroll (cash + realized PnL).
- `open_positions` holds Position objects. Each position records
  `stake` as dollars committed at entry (contracts * entry_price).
- `realized_pnl_today` is tracked separately for fast daily limit checks.

Persistence
-----------
State is persisted to `path` (default: data/bankroll.json). We write atomically
(tmp file + replace) to reduce corruption risk.

"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _utc_today_date() -> str:
    return datetime.now(timezone.utc).date().isoformat()


@dataclass
class Position:
    market_id: str
    game_id: str
    sport: str
    side: str  # "YES" or "NO"
    contracts: int
    entry_price: float
    entry_time: str
    stake: float


@dataclass
class BankrollState:
    bankroll: float
    peak_bankroll: float
    day_start_bankroll: float
    day_start_date: str
    realized_pnl_today: float
    open_positions: List[Position]

    @property
    def drawdown(self) -> float:
        if self.peak_bankroll <= 0:
            return 0.0
        return 1.0 - (self.bankroll / self.peak_bankroll)

    @property
    def daily_pnl(self) -> float:
        if self.day_start_bankroll <= 0:
            return 0.0
        return (self.bankroll - self.day_start_bankroll) / self.day_start_bankroll


class BankrollTracker:
    def __init__(self, path: str = "data/bankroll.json", initial_bankroll: float = 1000.0):
        self.path = path
        self._ensure_parent_dir()
        self.state = self._load_or_init(initial_bankroll=initial_bankroll)
        self._roll_day_if_needed()

    # -------------------------
    # Persistence
    # -------------------------

    def _ensure_parent_dir(self) -> None:
        parent = os.path.dirname(self.path)
        if parent:
            os.makedirs(parent, exist_ok=True)

    def _load_or_init(self, initial_bankroll: float) -> BankrollState:
        if not os.path.exists(self.path):
            today = _utc_today_date()
            return BankrollState(
                bankroll=float(initial_bankroll),
                peak_bankroll=float(initial_bankroll),
                day_start_bankroll=float(initial_bankroll),
                day_start_date=today,
                realized_pnl_today=0.0,
                open_positions=[],
            )

        with open(self.path, "r", encoding="utf-8") as f:
            raw = json.load(f)

        open_positions = [Position(**p) for p in raw.get("open_positions", [])]
        return BankrollState(
            bankroll=float(raw.get("bankroll", initial_bankroll)),
            peak_bankroll=float(raw.get("peak_bankroll", raw.get("bankroll", initial_bankroll))),
            day_start_bankroll=float(raw.get("day_start_bankroll", raw.get("bankroll", initial_bankroll))),
            day_start_date=str(raw.get("day_start_date", _utc_today_date())),
            realized_pnl_today=float(raw.get("realized_pnl_today", 0.0)),
            open_positions=open_positions,
        )

    def save(self) -> None:
        payload = asdict(self.state)
        # dataclasses -> dict keeps Position objects as dicts but we ensure that.
        payload["open_positions"] = [asdict(p) for p in self.state.open_positions]

        tmp_path = self.path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
        os.replace(tmp_path, self.path)

    # -------------------------
    # Day rollover
    # -------------------------

    def _roll_day_if_needed(self) -> None:
        today = _utc_today_date()
        if self.state.day_start_date != today:
            # New UTC day
            self.state.day_start_date = today
            self.state.day_start_bankroll = float(self.state.bankroll)
            self.state.realized_pnl_today = 0.0
            self.save()

    def maybe_roll_day(self) -> None:
        """Public helper to roll day start when called from long-running loops."""
        self._roll_day_if_needed()

    # -------------------------
    # Derived stats / exposure
    # -------------------------

    def open_stake_total(self) -> float:
        return float(sum(p.stake for p in self.state.open_positions))

    def exposure_by_game(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for p in self.state.open_positions:
            out[p.game_id] = out.get(p.game_id, 0.0) + float(p.stake)
        return out

    def exposure_by_market(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for p in self.state.open_positions:
            out[p.market_id] = out.get(p.market_id, 0.0) + float(p.stake)
        return out

    # -------------------------
    # Mutations
    # -------------------------

    def update_bankroll(self, new_bankroll: float) -> None:
        self._roll_day_if_needed()
        self.state.bankroll = float(new_bankroll)
        if self.state.bankroll > self.state.peak_bankroll:
            self.state.peak_bankroll = float(self.state.bankroll)
        self.save()

    def add_position(
        self,
        market_id: str,
        game_id: str,
        sport: str,
        side: str,
        contracts: int,
        entry_price: float,
        entry_time: Optional[str] = None,
    ) -> Position:
        """Record a new open position.

        Note: We do NOT automatically decrement bankroll here, because strategies
        may treat bankroll as cash-only vs equity. We track stake/exposure separately.
        """
        self._roll_day_if_needed()

        side = side.upper()
        if side not in ("YES", "NO"):
            raise ValueError("side must be 'YES' or 'NO'")
        if contracts <= 0:
            raise ValueError("contracts must be positive")
        if not (0.0 < entry_price < 1.0):
            raise ValueError("entry_price must be in (0, 1)")

        stake = float(contracts) * float(entry_price)
        pos = Position(
            market_id=str(market_id),
            game_id=str(game_id),
            sport=str(sport),
            side=side,
            contracts=int(contracts),
            entry_price=float(entry_price),
            entry_time=entry_time or _utc_now_iso(),
            stake=stake,
        )
        self.state.open_positions.append(pos)
        self.save()
        return pos

    def close_position(
        self,
        market_id: str,
        exit_price: float,
        contracts: Optional[int] = None,
        close_time: Optional[str] = None,
        realized_pnl: Optional[float] = None,
    ) -> float:
        """Close some/all contracts for the first matching market_id.

        Args:
            exit_price: executed price for same side.
            contracts: number of contracts to close (defaults to full position).
            realized_pnl: override pnl calculation if provided.

        Returns:
            realized_pnl for this close.

        PnL convention:
            Buying a contract at entry_price costs entry_price.
            Selling at exit_price returns exit_price.
            So per-contract PnL = exit_price - entry_price.

        (Settlement PnL should be handled by passing the appropriate exit_price
        at settlement time.)
        """
        self._roll_day_if_needed()

        if not (0.0 <= exit_price <= 1.0):
            raise ValueError("exit_price must be in [0, 1]")

        idx = None
        for i, p in enumerate(self.state.open_positions):
            if p.market_id == market_id:
                idx = i
                break
        if idx is None:
            raise KeyError(f"No open position for market_id={market_id}")

        pos = self.state.open_positions[idx]
        n_close = int(contracts) if contracts is not None else int(pos.contracts)
        if n_close <= 0 or n_close > pos.contracts:
            raise ValueError("contracts to close must be between 1 and position.contracts")

        if realized_pnl is None:
            realized_pnl = float(n_close) * (float(exit_price) - float(pos.entry_price))

        # Update open position
        remaining = pos.contracts - n_close
        if remaining == 0:
            self.state.open_positions.pop(idx)
        else:
            pos.contracts = remaining
            pos.stake = float(pos.contracts) * float(pos.entry_price)
            self.state.open_positions[idx] = pos

        # Bookkeeping
        self.state.realized_pnl_today += float(realized_pnl)

        # Optionally attach close time (currently not persisted separately)
        _ = close_time

        self.save()
        return float(realized_pnl)
