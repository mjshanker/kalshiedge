"""bet_sizer.py

Sprint 18: Dynamic Bet Sizer

Implements the full sizing spec (Parts 3-5):
- Lower-bound probability using z-quantile and sigma_eff
- Kelly sizing on the lower bound
- Fractional Kelly determined by RiskManager state
- Multipliers: confidence, drawdown, count, win-cap
- Exposure caps: per-trade, per-game, total-open (state-adjusted)
- Minimum 10 contracts

Also provides helpers for alert formatting.

"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from bankroll_tracker import BankrollTracker
from risk_limits import RiskManager, RiskParams


@dataclass
class BetSizeResult:
    contracts: int
    stake: float
    fraction: float
    state: str
    limited_reason: Optional[str] = None


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))


def drawdown_multiplier(drawdown: float) -> float:
    """Spec drawdown multiplier with table constraints.

    Required behavior:
    - dd <= 5% -> 1.0
    - dd = 10% -> 0.75
    - dd >= 20% -> 0.0

    The Part 3 text mentions (1 - dd/0.20)^2, but that does not match
    the provided table. We therefore implement a smooth quadratic in
    t=(dd-0.05)/0.15 that exactly matches the table points.
    """
    dd = max(0.0, float(drawdown))
    if dd <= 0.05:
        return 1.0
    if dd >= 0.20:
        return 0.0

    t = (dd - 0.05) / 0.15  # maps 0.05->0, 0.20->1
    # Quadratic fit through: (t=0,y=1), (t=1/3,y=0.75), (t=1,y=0)
    y = 1.0 - 0.625 * t - 0.375 * (t**2)
    return float(_clamp(y, 0.0, 1.0))


def calculate_bet_size(
    p_adj: float,
    p_net: float,
    sigma_eff: float,
    confidence: float,
    bankroll_tracker: BankrollTracker,
    risk_manager: RiskManager,
    game_id: str,
    count: float = 0.0,
    llr: float = 0.0,
    params: Optional[RiskParams] = None,
    regime_multiplier: float = 1.0,
) -> BetSizeResult:
    """Return BetSizeResult with contracts/stake/fraction and limiting reason.

    Notes:
    - p_net is the *entry price* (probability implied by market after fees).
    - stake is dollars committed: contracts * p_net.
    """
    p = params or risk_manager.params

    bankroll_tracker.maybe_roll_day()
    st = bankroll_tracker.state

    # Update risk state for this decision
    state = risk_manager.update_state(st, count=count, llr=llr)

    if state == "Paused":
        return BetSizeResult(contracts=0, stake=0.0, fraction=0.0, state=state, limited_reason=risk_manager.pause_reason(st, llr=llr))

    p_adj = _clamp(p_adj, 0.0, 1.0)
    p_net = _clamp(p_net, 1e-6, 1.0 - 1e-6)
    sigma_eff = max(0.0, float(sigma_eff))

    # 1) Lower bound
    p_low = p_adj - float(p.zq) * sigma_eff

    # 2) Edge check
    if p_low <= p_net:
        return BetSizeResult(contracts=0, stake=0.0, fraction=0.0, state=state, limited_reason="NO_EDGE")

    # 3) Kelly
    f_kelly = (p_low - p_net) / (1.0 - p_net)

    # 4) Fractional
    k_frac = risk_manager.get_k_frac()
    f_base = k_frac * f_kelly

    # 5) Confidence mult
    c = _clamp(confidence, 0.0, 100.0) / 100.0
    m_conf = c ** float(p.gamma_conf)

    # 6) Drawdown mult
    dd = float(st.drawdown)
    if dd >= 0.30:
        return BetSizeResult(contracts=0, stake=0.0, fraction=0.0, state="Paused", limited_reason="DRAWDOWN_PAUSE")
    m_dd = drawdown_multiplier(dd)

    # 7) Count mult
    m_count = 1.0 + float(p.alpha_count) * float(count)
    m_count = _clamp(m_count, float(p.count_min_mult), float(p.count_max_mult))

    # 8) Win cap
    m_win = 1.0
    if float(st.daily_pnl) >= float(p.daily_win_cap):
        m_win *= float(p.win_cap_k_multiplier)

    # 9) Raw
    # Regime multiplier (Sprint 19): adjust sizing, not probability.
    regime_multiplier = float(regime_multiplier)
    f_raw = f_base * m_conf * m_dd * m_count * m_win * regime_multiplier

    if f_raw <= 0:
        return BetSizeResult(contracts=0, stake=0.0, fraction=0.0, state=state, limited_reason="NON_POSITIVE")

    # 10) Apply caps (state-adjusted)
    f_max_trade, f_max_game, f_max_open = risk_manager.get_caps()

    open_total = bankroll_tracker.open_stake_total()
    open_by_game = bankroll_tracker.exposure_by_game().get(str(game_id), 0.0)

    open_frac_total = open_total / st.bankroll if st.bankroll > 0 else 1.0
    open_frac_game = open_by_game / st.bankroll if st.bankroll > 0 else 1.0

    f_cap_trade = f_max_trade
    f_cap_game = max(0.0, f_max_game - open_frac_game)
    f_cap_open = max(0.0, f_max_open - open_frac_total)

    f_final = min(float(f_raw), float(f_cap_trade), float(f_cap_game), float(f_cap_open))

    limited_reason = None
    if f_final <= 0:
        return BetSizeResult(contracts=0, stake=0.0, fraction=0.0, state=state, limited_reason="CAPPED_OUT")

    if f_final < f_raw:
        if f_final == f_cap_trade:
            limited_reason = f"CAP_TRADE_{state.upper()}"
        elif f_final == f_cap_game:
            limited_reason = f"CAP_GAME_{state.upper()}"
        elif f_final == f_cap_open:
            limited_reason = f"CAP_OPEN_{state.upper()}"
        else:
            limited_reason = f"CAPPED_{state.upper()}"

    # 11) stake + contracts
    stake = f_final * st.bankroll
    contracts = int(stake / p_net)

    # 12) Minimum 10 contracts
    if contracts < 10:
        return BetSizeResult(contracts=0, stake=0.0, fraction=0.0, state=state, limited_reason="MIN_CONTRACTS")

    # Keep stake consistent with int contracts
    stake = float(contracts) * float(p_net)
    fraction = stake / st.bankroll if st.bankroll > 0 else 0.0

    return BetSizeResult(contracts=contracts, stake=stake, fraction=fraction, state=state, limited_reason=limited_reason)


def format_edge_alert(
    *,
    sport_emoji: str,
    title: str,
    state: str,
    period: str,
    clock: str,
    line_desc: str,
    p_model: float,
    p_market: float,
    edge: float,
    confidence: float,
    action: str,
    result: BetSizeResult,
    bankroll: float,
    drawdown: float,
) -> str:
    """Format per Part 5 example (string only)."""

    state_tag = state.upper()
    limited_line = ""
    if result.limited_reason:
        limited_line = f"\n⚠️ Size limited: {result.limited_reason}"

    return (
        f"{sport_emoji} EDGE DETECTED 🟡 {state_tag}\n"
        f"{title}\n"
        f"{period} | {clock} | {line_desc}\n"
        f"Model: {p_model*100:.1f}% | Market: {int(round(p_market*100))}¢\n"
        f"Edge: {edge*100:.1f}% | Confidence: {int(round(confidence))}/100\n"
        f"Action: {action}\n"
        f"Size: {result.contracts} contracts (${result.stake:.2f})\n"
        f"Fraction: {result.fraction*100:.2f}% of bankroll\n"
        f"Bankroll: ${bankroll:.2f}\n"
        f"Drawdown: {drawdown*100:.1f}%"
        f"{limited_line}"
    )
