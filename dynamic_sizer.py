"""dynamic_sizer.py

Sprint 25: Dynamic Kelly Sizing (Enhanced)

Implements a confidence-weighted Kelly sizing engine with:
- Rolling performance window (win rate + streaks)
- Bankroll + exposure tracking
- Drawdown protection state machine
- Sport multipliers
- Position/exposure limits
- JSON persistence to data/sizer_state.json

This module is intentionally self-contained so UnifiedPipeline can use it
without pulling in the older RiskManager/BetSizer stack.

Notes on pricing/PnL model
-------------------------
Kalshi-style binary contract priced in (0,1). For a YES position entered at
price p with N contracts:
- if outcome resolves TRUE: pnl = N * (1 - p)
- else: pnl = -N * p

For a NO position, treat it as a separate contract priced at q where q is the
cost to buy NO (typically 1 - p_yes). For tests/integration, UnifiedPipeline
passes the appropriate entry_price for the chosen side.

"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Deque, Dict, List, Optional

from collections import deque


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))


class SizingState(str, Enum):
    AGGRESSIVE = "AGGRESSIVE"
    NORMAL = "NORMAL"
    DEFENSIVE = "DEFENSIVE"
    PAUSED = "PAUSED"


@dataclass
class SizingConfig:
    # Kelly/confidence
    confidence_exponent: float = 1.3
    min_confidence: float = 40.0  # score in [0,100]

    # Drawdown protection
    drawdown_defensive: float = 0.10
    drawdown_pause: float = 0.25
    defensive_multiplier: float = 0.5

    # Optional performance -> AGGRESSIVE
    aggressive_win_rate: float = 0.60
    aggressive_min_bets: int = 12
    aggressive_min_win_streak: int = 3
    aggressive_multiplier: float = 1.20

    # Streak sizing
    win_streak_boost_per_win: float = 0.05  # after min_win_streak
    win_streak_min: int = 3
    win_streak_cap: float = 1.25

    loss_streak_penalty_per_loss: float = 0.10  # after first loss
    loss_streak_min: int = 2
    loss_streak_floor: float = 0.50

    # Sport multipliers
    sport_multipliers: Dict[str, float] = field(
        default_factory=lambda: {
            "ufc": 0.80,
            "cbb": 0.85,
            "nba": 1.00,
            "nfl": 1.00,
            "soccer": 0.90,
            "tennis": 0.90,
            "econ": 0.75,
        }
    )

    # Position limits (fractions of bankroll)
    max_single_bet_frac: float = 0.03
    max_game_exposure_frac: float = 0.06
    max_total_exposure_frac: float = 0.20

    # Implementation details
    min_contracts: int = 10
    performance_window_size: int = 50

    # Persistence
    state_path: str = "data/sizer_state.json"


@dataclass
class PerformanceWindow:
    size: int = 50
    # store 1 for win, 0 for loss
    results: List[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        # keep only tail if loaded oversized
        if len(self.results) > int(self.size):
            self.results = list(self.results[-int(self.size) :])

    def record(self, won: bool) -> None:
        self.results.append(1 if won else 0)
        if len(self.results) > int(self.size):
            self.results = self.results[-int(self.size) :]

    @property
    def n(self) -> int:
        return len(self.results)

    @property
    def win_rate(self) -> float:
        if not self.results:
            return 0.0
        return float(sum(self.results)) / float(len(self.results))

    @property
    def streak(self) -> int:
        """Signed streak: positive for win streak, negative for loss streak."""
        if not self.results:
            return 0
        last = self.results[-1]
        s = 0
        for r in reversed(self.results):
            if r != last:
                break
            s += 1
        return s if last == 1 else -s


@dataclass
class BetRecord:
    bet_id: str
    market_id: str
    game_id: str
    sport: str
    side: str  # YES or NO
    contracts: int
    entry_price: float
    stake: float
    opened_at: str
    closed: bool = False
    closed_at: Optional[str] = None
    pnl: Optional[float] = None
    won: Optional[bool] = None


@dataclass
class BankrollState:
    bankroll: float = 1000.0
    peak_bankroll: float = 1000.0
    open_bets: Dict[str, BetRecord] = field(default_factory=dict)

    @property
    def drawdown(self) -> float:
        if self.peak_bankroll <= 0:
            return 0.0
        return 1.0 - (float(self.bankroll) / float(self.peak_bankroll))

    def open_stake_total(self) -> float:
        return float(sum(b.stake for b in self.open_bets.values() if not b.closed))

    def open_stake_by_game(self) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for b in self.open_bets.values():
            if b.closed:
                continue
            out[str(b.game_id)] = out.get(str(b.game_id), 0.0) + float(b.stake)
        return out


@dataclass
class SizeResult:
    contracts: int
    stake: float
    fraction: float
    state: SizingState
    limited_reason: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    # Sprint 30: multiplier breakdown (for alert formatting)
    raw_kelly: Optional[float] = None
    base_kelly_fraction: Optional[float] = None
    confidence_multiplier: Optional[float] = None
    state_multiplier: Optional[float] = None
    sport_multiplier: Optional[float] = None
    drawdown_multiplier: Optional[float] = None
    final_fraction: Optional[float] = None


class DynamicSizer:
    def __init__(self, config: Optional[SizingConfig] = None):
        self.config = config or SizingConfig()
        self._ensure_parent_dir(self.config.state_path)
        self.performance = PerformanceWindow(size=int(self.config.performance_window_size))
        self.bankroll_state = BankrollState(bankroll=1000.0, peak_bankroll=1000.0)
        self._load()

    # -------------------------
    # Persistence
    # -------------------------

    def _ensure_parent_dir(self, path: str) -> None:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)

    def _load(self) -> None:
        path = self.config.state_path
        if not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            perf = raw.get("performance", {}) or {}
            self.performance = PerformanceWindow(
                size=int(perf.get("size", self.config.performance_window_size)),
                results=list(perf.get("results", []) or []),
            )
            br = raw.get("bankroll_state", {}) or {}
            open_bets_raw = br.get("open_bets", {}) or {}
            open_bets: Dict[str, BetRecord] = {}
            for bid, braw in open_bets_raw.items():
                try:
                    open_bets[str(bid)] = BetRecord(**braw)
                except Exception:
                    continue
            bankroll = float(br.get("bankroll", 1000.0))
            peak = float(br.get("peak_bankroll", bankroll))
            self.bankroll_state = BankrollState(bankroll=bankroll, peak_bankroll=peak, open_bets=open_bets)
        except Exception:
            # Corrupt file shouldn't break runtime; start fresh.
            self.performance = PerformanceWindow(size=int(self.config.performance_window_size))
            self.bankroll_state = BankrollState(bankroll=1000.0, peak_bankroll=1000.0)

    def save(self) -> None:
        payload = {
            "updated_at": _utc_now_iso(),
            "performance": asdict(self.performance),
            "bankroll_state": {
                "bankroll": float(self.bankroll_state.bankroll),
                "peak_bankroll": float(self.bankroll_state.peak_bankroll),
                "open_bets": {bid: asdict(b) for bid, b in self.bankroll_state.open_bets.items()},
            },
        }
        tmp = self.config.state_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
        os.replace(tmp, self.config.state_path)

    # -------------------------
    # Bankroll/exposure
    # -------------------------

    def set_bankroll(self, bankroll: float) -> None:
        bankroll = float(bankroll)
        self.bankroll_state.bankroll = bankroll
        if bankroll > float(self.bankroll_state.peak_bankroll):
            self.bankroll_state.peak_bankroll = bankroll
        self.save()

    # -------------------------
    # State machine
    # -------------------------

    def current_state(self) -> SizingState:
        dd = float(self.bankroll_state.drawdown)
        eps = 1e-12
        if dd + eps >= float(self.config.drawdown_pause):
            return SizingState.PAUSED
        if dd + eps >= float(self.config.drawdown_defensive):
            return SizingState.DEFENSIVE

        # Performance-driven aggressive mode (only when we have enough samples)
        if (
            self.performance.n >= int(self.config.aggressive_min_bets)
            and self.performance.win_rate >= float(self.config.aggressive_win_rate)
            and self.performance.streak >= int(self.config.aggressive_min_win_streak)
        ):
            return SizingState.AGGRESSIVE

        return SizingState.NORMAL

    def _state_multiplier(self, state: SizingState) -> float:
        if state == SizingState.PAUSED:
            return 0.0
        if state == SizingState.DEFENSIVE:
            return float(self.config.defensive_multiplier)
        if state == SizingState.AGGRESSIVE:
            return float(self.config.aggressive_multiplier)
        return 1.0

    def _streak_multiplier(self) -> float:
        s = int(self.performance.streak)
        if s >= int(self.config.win_streak_min):
            extra = s - int(self.config.win_streak_min) + 1
            m = 1.0 + float(self.config.win_streak_boost_per_win) * float(extra)
            return float(_clamp(m, 1.0, float(self.config.win_streak_cap)))
        if s <= -int(self.config.loss_streak_min):
            extra = abs(s) - int(self.config.loss_streak_min) + 1
            m = 1.0 - float(self.config.loss_streak_penalty_per_loss) * float(extra)
            return float(_clamp(m, float(self.config.loss_streak_floor), 1.0))
        return 1.0

    def _sport_multiplier(self, sport: str) -> float:
        s = (sport or "").lower().strip()
        return float(self.config.sport_multipliers.get(s, 1.0))

    # -------------------------
    # Sizing
    # -------------------------

    def size_bet(
        self,
        *,
        p_model: float,
        p_market: float,
        confidence: float,
        bankroll: Optional[float] = None,
        sport: str = "",
        game_id: str = "",
    ) -> SizeResult:
        """Compute recommended size.

        Args:
          p_model: model probability for the chosen side.
          p_market: entry price (net) for the chosen side.
          confidence: 0..100
          bankroll: optional bankroll override; if provided, sync state.
        """

        if bankroll is not None:
            self.set_bankroll(float(bankroll))

        p_model = _clamp(float(p_model), 0.0, 1.0)
        p_market = _clamp(float(p_market), 1e-6, 1.0 - 1e-6)
        c = _clamp(float(confidence), 0.0, 100.0)

        state = self.current_state()
        dd = float(self.bankroll_state.drawdown)

        confidence_mult = (c / 100.0) ** float(self.config.confidence_exponent)

        # Sprint 30: split state into drawdown-driven and performance-driven components
        if state == SizingState.PAUSED:
            drawdown_mult = 0.0
            perf_state_mult = 1.0
        elif state == SizingState.DEFENSIVE:
            drawdown_mult = float(self.config.defensive_multiplier)
            perf_state_mult = 1.0
        elif state == SizingState.AGGRESSIVE:
            drawdown_mult = 1.0
            perf_state_mult = float(self.config.aggressive_multiplier)
        else:
            drawdown_mult = 1.0
            perf_state_mult = 1.0

        combined_state_mult = float(drawdown_mult) * float(perf_state_mult)

        details: Dict[str, Any] = {
            "p_model": p_model,
            "p_market": p_market,
            "confidence": c,
            "confidence_weight": float(confidence_mult),
            "drawdown": dd,
            "win_rate": float(self.performance.win_rate),
            "streak": int(self.performance.streak),
            "sport_multiplier": self._sport_multiplier(sport),
            "streak_multiplier": self._streak_multiplier(),
            # kept for backward compat (legacy combines all state effects)
            "state_multiplier": float(combined_state_mult),
            "state": state.value,
            # explicit Sprint 30 breakdown
            "drawdown_multiplier": float(drawdown_mult),
            "performance_state_multiplier": float(perf_state_mult),
        }

        if state == SizingState.PAUSED:
            return SizeResult(contracts=0, stake=0.0, fraction=0.0, state=state, limited_reason="PAUSED_DRAWDOWN", details=details)

        if c < float(self.config.min_confidence):
            return SizeResult(contracts=0, stake=0.0, fraction=0.0, state=state, limited_reason="MIN_CONFIDENCE", details=details)

        # Basic Kelly for binary contract: f* = (p - price)/(1-price)
        if p_model <= p_market:
            return SizeResult(contracts=0, stake=0.0, fraction=0.0, state=state, limited_reason="NO_EDGE", details=details)

        f_kelly = (p_model - p_market) / (1.0 - p_market)
        f_kelly = max(0.0, float(f_kelly))

        f_raw = (
            f_kelly
            * float(details["confidence_weight"])
            * float(details["state_multiplier"])
            * float(details["streak_multiplier"])
            * float(details["sport_multiplier"])
        )

        details["f_kelly"] = float(f_kelly)
        details["f_raw"] = float(f_raw)

        # Sprint 30: normalized breakdown
        details["raw_kelly"] = float(f_kelly)
        details["confidence_multiplier"] = float(details.get("confidence_weight", 1.0))
        details["state_multiplier_breakdown"] = float(details.get("performance_state_multiplier", 1.0))
        details["drawdown_multiplier"] = float(details.get("drawdown_multiplier", 1.0))
        details["sport_multiplier"] = float(details.get("sport_multiplier", 1.0))
        details["base_kelly_fraction"] = float(f_kelly) * float(details["confidence_multiplier"])

        if f_raw <= 0.0:
            return SizeResult(contracts=0, stake=0.0, fraction=0.0, state=state, limited_reason="NON_POSITIVE", details=details)

        br = float(self.bankroll_state.bankroll)
        if br <= 0:
            return SizeResult(contracts=0, stake=0.0, fraction=0.0, state=state, limited_reason="NO_BANKROLL", details=details)

        open_total = float(self.bankroll_state.open_stake_total())
        open_by_game = self.bankroll_state.open_stake_by_game().get(str(game_id), 0.0)

        open_frac_total = open_total / br
        open_frac_game = open_by_game / br

        f_cap_trade = float(self.config.max_single_bet_frac)
        f_cap_game = max(0.0, float(self.config.max_game_exposure_frac) - float(open_frac_game))
        f_cap_total = max(0.0, float(self.config.max_total_exposure_frac) - float(open_frac_total))

        f_final = min(float(f_raw), float(f_cap_trade), float(f_cap_game), float(f_cap_total))

        limited_reason = None
        if f_final <= 0.0:
            return SizeResult(contracts=0, stake=0.0, fraction=0.0, state=state, limited_reason="CAPPED_OUT", details=details)

        if f_final < f_raw:
            if f_final == f_cap_trade:
                limited_reason = "CAP_SINGLE_BET"
            elif f_final == f_cap_game:
                limited_reason = "CAP_GAME"
            elif f_final == f_cap_total:
                limited_reason = "CAP_TOTAL"
            else:
                limited_reason = "CAPPED"

        stake = float(f_final) * br
        contracts = int(stake / p_market)

        if contracts < int(self.config.min_contracts):
            return SizeResult(contracts=0, stake=0.0, fraction=0.0, state=state, limited_reason="MIN_CONTRACTS", details=details)

        # Round stake to whole contracts
        stake = float(contracts) * float(p_market)
        fraction = stake / br

        details.update(
            {
                "f_final": float(f_final),
                "f_cap_trade": float(f_cap_trade),
                "f_cap_game": float(f_cap_game),
                "f_cap_total": float(f_cap_total),
                "open_frac_total": float(open_frac_total),
                "open_frac_game": float(open_frac_game),
            }
        )

        return SizeResult(
            contracts=int(contracts),
            stake=float(stake),
            fraction=float(fraction),
            state=state,
            limited_reason=limited_reason,
            details=details,
            raw_kelly=float(details.get("raw_kelly")) if details.get("raw_kelly") is not None else None,
            base_kelly_fraction=float(details.get("base_kelly_fraction")) if details.get("base_kelly_fraction") is not None else None,
            confidence_multiplier=float(details.get("confidence_multiplier")) if details.get("confidence_multiplier") is not None else None,
            state_multiplier=float(details.get("performance_state_multiplier")) if details.get("performance_state_multiplier") is not None else None,
            sport_multiplier=float(details.get("sport_multiplier")) if details.get("sport_multiplier") is not None else None,
            drawdown_multiplier=float(details.get("drawdown_multiplier")) if details.get("drawdown_multiplier") is not None else None,
            final_fraction=float(details.get("f_final")) if details.get("f_final") is not None else None,
        )

    # -------------------------
    # Bet lifecycle
    # -------------------------

    def open_bet(
        self,
        *,
        bet_id: str,
        market_id: str,
        game_id: str,
        sport: str,
        side: str,
        contracts: int,
        entry_price: float,
        opened_at: Optional[str] = None,
    ) -> BetRecord:
        side_u = (side or "").upper()
        if side_u not in ("YES", "NO"):
            raise ValueError("side must be YES or NO")
        if contracts <= 0:
            raise ValueError("contracts must be positive")
        if not (0.0 < float(entry_price) < 1.0):
            raise ValueError("entry_price must be in (0,1)")

        stake = float(contracts) * float(entry_price)
        rec = BetRecord(
            bet_id=str(bet_id),
            market_id=str(market_id),
            game_id=str(game_id),
            sport=str(sport),
            side=side_u,
            contracts=int(contracts),
            entry_price=float(entry_price),
            stake=float(stake),
            opened_at=opened_at or _utc_now_iso(),
        )
        self.bankroll_state.open_bets[str(bet_id)] = rec
        self.save()
        return rec

    def close_bet(
        self,
        bet_id: str,
        *,
        resolved_true: bool,
        closed_at: Optional[str] = None,
    ) -> Optional[BetRecord]:
        rec = self.bankroll_state.open_bets.get(str(bet_id))
        if rec is None or rec.closed:
            return rec

        # Determine win based on side and resolved_true
        won = bool(resolved_true) if rec.side == "YES" else (not bool(resolved_true))
        if won:
            pnl = float(rec.contracts) * (1.0 - float(rec.entry_price))
        else:
            pnl = -float(rec.contracts) * float(rec.entry_price)

        rec.closed = True
        rec.closed_at = closed_at or _utc_now_iso()
        rec.pnl = float(pnl)
        rec.won = bool(won)

        # Update bankroll/peak + performance
        self.bankroll_state.bankroll = float(self.bankroll_state.bankroll) + float(pnl)
        if self.bankroll_state.bankroll > float(self.bankroll_state.peak_bankroll):
            self.bankroll_state.peak_bankroll = float(self.bankroll_state.bankroll)
        self.performance.record(won=won)

        self.save()
        return rec
