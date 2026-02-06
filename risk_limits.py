"""risk_limits.py

Sprint 18: Dynamic Bet Sizer — risk parameters + stateful risk manager.

Implements RiskParams (given spec) and RiskManager (Parts 2b-5).

Key ideas
---------
- RiskManager maintains a discrete state: Normal/Aggressive/Defensive/Paused.
- State is recomputed from bankroll_state + model count + optional LLR.
- Per-state Kelly fraction and exposure caps are provided.
- Cooldown + recent high-confidence losses are tracked.

"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import List, Optional, Tuple


@dataclass
class RiskParams:
    # Fractional Kelly
    k_frac: float = 0.25  # Quarter Kelly (Normal)
    k_frac_defensive: float = 0.12
    k_frac_aggressive: float = 0.30

    # Lower bound quantile
    zq: float = 0.674  # 25th percentile

    # Confidence multiplier
    gamma_conf: float = 1.3

    # Drawdown thresholds
    dd_soft: float = 0.20  # Start reducing
    dd_pause: float = 0.30  # Stop trading

    # Count multiplier
    alpha_count: float = 0.08
    count_min_mult: float = 0.5
    count_max_mult: float = 1.4

    # Exposure caps
    f_max_trade: float = 0.03  # 3% per trade
    f_max_game: float = 0.06  # 6% per game
    f_max_open: float = 0.20  # 20% total open

    # Daily limits
    daily_loss_limit: float = 0.03  # 3% triggers pause

    # Cooldowns
    single_loss_cooldown_threshold: float = 0.015
    single_loss_cooldown_minutes: int = 30
    high_conf_loss_streak: int = 2
    high_conf_threshold: int = 70

    # Win cap
    daily_win_cap: float = 0.05
    win_cap_k_multiplier: float = 0.5


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class RiskManager:
    def __init__(self, params: RiskParams | None = None):
        self.params = params or RiskParams()
        self.state: str = "Normal"  # Normal, Aggressive, Defensive, Paused
        self.cooldown_until: Optional[datetime] = None
        self.recent_high_conf_losses: List[datetime] = []

    # -------------------------
    # Outcomes -> cooldown/streak
    # -------------------------

    def register_trade_outcome(self, pnl_fraction_of_bankroll: float, confidence: float) -> None:
        """Track outcomes for cooldown + high-confidence loss streak."""
        p = self.params
        now = _utc_now()

        # prune to last 24h (simple)
        cutoff = now - timedelta(hours=24)
        self.recent_high_conf_losses = [t for t in self.recent_high_conf_losses if t >= cutoff]

        # Single-loss cooldown
        if pnl_fraction_of_bankroll <= -abs(p.single_loss_cooldown_threshold):
            self.cooldown_until = now + timedelta(minutes=int(p.single_loss_cooldown_minutes))

        # High-confidence loss streak
        if pnl_fraction_of_bankroll < 0 and confidence >= p.high_conf_threshold:
            self.recent_high_conf_losses.append(now)
            if len(self.recent_high_conf_losses) >= p.high_conf_loss_streak:
                self.cooldown_until = now + timedelta(minutes=int(p.single_loss_cooldown_minutes))

        # On wins, clear loss streak (optional but reduces stickiness)
        if pnl_fraction_of_bankroll > 0:
            self.recent_high_conf_losses = []

    def in_cooldown(self, now: Optional[datetime] = None) -> bool:
        now = now or _utc_now()
        return self.cooldown_until is not None and now < self.cooldown_until

    # -------------------------
    # State machine
    # -------------------------

    def update_state(self, bankroll_state, count: float, llr: float = 0.0) -> str:
        """Update risk state based on spec.

        Rules (priority order):
        - Paused: daily loss >= 3%, drawdown >= 30%, LLR < -3, or cooldown active
        - Defensive: count <= -2, drawdown >= 10%, 2+ high-conf losses, LLR < -1.5
        - Aggressive: count >= 3, drawdown < 5%, LLR > 1
        - Default: Normal

        Args:
            bankroll_state: object with .drawdown and .daily_pnl
            count: model count (can be float)
            llr: log-likelihood ratio signal
        """
        dd = float(getattr(bankroll_state, "drawdown", 0.0))
        daily_pnl = float(getattr(bankroll_state, "daily_pnl", 0.0))

        if self.in_cooldown():
            self.state = "Paused"
            return self.state

        if daily_pnl <= -abs(self.params.daily_loss_limit) or dd >= 0.30 or llr < -3.0:
            self.state = "Paused"
        elif count <= -2.0 or dd >= 0.10 or len(self.recent_high_conf_losses) >= 2 or llr < -1.5:
            self.state = "Defensive"
        elif count >= 3.0 and dd < 0.05 and llr > 1.0:
            self.state = "Aggressive"
        else:
            self.state = "Normal"

        return self.state

    def get_k_frac(self) -> float:
        if self.state == "Paused":
            return 0.0
        if self.state == "Defensive":
            return float(self.params.k_frac_defensive)
        if self.state == "Aggressive":
            return float(self.params.k_frac_aggressive)
        return float(self.params.k_frac)

    def get_caps(self) -> Tuple[float, float, float]:
        """Return (f_max_trade, f_max_game, f_max_open) after state scaling."""
        p = self.params
        if self.state == "Paused":
            return 0.0, 0.0, 0.0

        mult = 1.0
        if self.state == "Defensive":
            mult = 0.5
        elif self.state == "Aggressive":
            mult = 1.33

        return float(p.f_max_trade * mult), float(p.f_max_game * mult), float(p.f_max_open * mult)

    def pause_reason(self, bankroll_state, llr: float = 0.0) -> str:
        dd = float(getattr(bankroll_state, "drawdown", 0.0))
        daily_pnl = float(getattr(bankroll_state, "daily_pnl", 0.0))
        if self.in_cooldown():
            return "COOLDOWN"
        if daily_pnl <= -abs(self.params.daily_loss_limit):
            return "DAILY_LOSS_LIMIT"
        if dd >= 0.30:
            return "DRAWDOWN_PAUSE"
        if llr < -3.0:
            return "LLR_PAUSE"
        return "PAUSED"
