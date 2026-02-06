"""alert_formatter.py

Sprint 30 — Enhanced Alert Formatting

Presentation-only formatting for Telegram (HTML).

Key ideas:
- All alert inputs are normalized into an AlertData dataclass
- Formatter supports multiple modes (standard/compact/explain/paused/tracking)
- Kalshi links are built from (event_ticker, market_ticker) when available

CLI examples:
  python alert_formatter.py standard
  python alert_formatter.py compact
  python alert_formatter.py explain
  python alert_formatter.py paused
  python alert_formatter.py tracking

"""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from html import escape
from typing import Any, Dict, Optional


# -------------------------
# Data model
# -------------------------


@dataclass
class AlertData:
    # Identity
    ts: str
    sport: str
    matchup: str
    game_state: str

    # Kalshi identifiers (for URL)
    market_ticker: str  # Kalshi market ticker (aka market_id in this codebase)
    event_ticker: Optional[str] = None

    # Decision
    side: str = "YES"  # YES/NO (the side we buy)
    action: str = "BUY_YES"  # BUY_YES/BUY_NO/NO_TRADE

    # Prices / probabilities
    p_model: float = 0.0
    p_market: float = 0.0
    entry_net: Optional[float] = None

    # Edge/EV
    edge_pct: float = 0.0  # percentage points (e.g. 12.3 means +12.3%)
    ev_pct: Optional[float] = None

    # Regime / bucketing
    bucket: Optional[str] = None
    regime_state: Optional[str] = None
    regime_score: Optional[float] = None
    sigma_eff: Optional[float] = None

    # Confidence
    confidence: Optional[int] = None  # 0..100
    confidence_tier: Optional[str] = None  # TIER_1/TIER_2/TIER_3/SKIP
    confidence_factors: Optional[Dict[str, Any]] = None
    confidence_reasoning: Optional[str] = None

    # Calibration (Sprint 23)
    calibration_score: Optional[float] = None
    calibration_multiplier: Optional[float] = None
    calibration_reliable: Optional[bool] = None
    calibration_context: Optional[str] = None

    # Polymarket validation (Sprint 26)
    poly_price: Optional[float] = None
    poly_agreement: Optional[str] = None
    poly_adjustment: Optional[float] = None

    # Persistence (Sprint 27)
    persistence_status: Optional[str] = None  # TRACKING/APPROVED/DISCARDED
    persistence_age_seconds: Optional[float] = None

    # Modelability / market quality (Sprint 28)
    modelability_score: Optional[int] = None
    modelability_tier: Optional[str] = None

    # Sizing
    contracts: Optional[int] = None
    stake: Optional[float] = None
    fraction: Optional[float] = None
    bankroll: Optional[float] = None
    drawdown: Optional[float] = None
    sizing_state: Optional[str] = None
    limited_reason: Optional[str] = None

    # Sizer multiplier breakdown (Sprint 30)
    raw_kelly: Optional[float] = None
    base_kelly_fraction: Optional[float] = None
    confidence_multiplier: Optional[float] = None
    state_multiplier: Optional[float] = None
    sport_multiplier: Optional[float] = None
    drawdown_multiplier: Optional[float] = None
    final_fraction: Optional[float] = None

    # Misc
    extra: Optional[Dict[str, Any]] = None


# -------------------------
# Helpers
# -------------------------


SPORT_EMOJI = {
    "nba": "🏀",
    "nfl": "🏈",
    "ufc": "🥊",
    "tennis": "🎾",
    "soccer": "⚽",
    "cbb": "🏀🏆",
    "econ": "📈",
}


TIER_EMOJI = {
    "TIER_1": "🟢",
    "TIER_2": "🟡",
    "TIER_3": "🟠",
    "SKIP": "⚫",
    "": "",
    None: "",
}


STATE_EMOJI = {
    "AGGRESSIVE": "🟣",
    "NORMAL": "🟦",
    "DEFENSIVE": "🟠",
    "PAUSED": "⏸️",
}


AGREEMENT_EMOJI = {
    "STRONG_AGREE": "✅✅",
    "AGREE": "✅",
    "WEAK_AGREE": "🟨",
    "MIXED": "🟨",
    "DISAGREE": "⚠️",
    "STRONG_DISAGREE": "❌",
    "NO_DATA": "—",
    "N/A": "—",
    None: "—",
    "": "—",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _safe(x: Any) -> str:
    return escape(str(x))


def _fmt_pct(p: Optional[float], nd: int = 1) -> str:
    if p is None:
        return "—"
    return f"{100.0 * float(p):.{nd}f}%"


def _fmt_pp(pp: Optional[float], nd: int = 1) -> str:
    """Format percentage points (already in % units)."""
    if pp is None:
        return "—"
    return f"{float(pp):+.{nd}f}%"


def _fmt_cents(p: Optional[float]) -> str:
    if p is None:
        return "—"
    return f"{int(round(100 * float(p)))}¢"


def _fmt_money(x: Optional[float], nd: int = 2) -> str:
    if x is None:
        return "—"
    return f"${float(x):.{nd}f}"


def _fmt_float(x: Optional[float], nd: int = 3) -> str:
    if x is None:
        return "—"
    return f"{float(x):.{nd}f}"


def build_kalshi_url(*, event_ticker: Optional[str], market_ticker: Optional[str]) -> Optional[str]:
    """Build a Kalshi web URL.

    Kalshi direct market URL format:
      https://kalshi.com/markets/<MARKET_TICKER>

    Returns None if market_ticker is empty.
    """

    mt = (market_ticker or "").strip()
    if not mt:
        return None

    return f"https://kalshi.com/markets/{mt}"


def get_tier_emoji(tier: Optional[str]) -> str:
    return TIER_EMOJI.get(str(tier or ""), "")


def get_sport_emoji(sport: Optional[str]) -> str:
    return SPORT_EMOJI.get(str(sport or "").lower(), "🎯")


def get_agreement_display(agreement: Optional[str]) -> str:
    a = str(agreement or "").upper().strip()
    # keep raw values used by PolyValidator; map best-effort
    if a in {"AGREE", "DISAGREE", "NO_DATA", "STRONG_AGREE", "STRONG_DISAGREE", "WEAK_AGREE", "MIXED"}:
        return f"{AGREEMENT_EMOJI.get(a, '—')} {_safe(a)}"
    if not a:
        return "—"
    return f"{AGREEMENT_EMOJI.get(a, '—')} {_safe(a)}"


def get_state_display(state: Optional[str]) -> str:
    s = str(state or "").upper().strip()
    if not s:
        return "—"
    return f"{STATE_EMOJI.get(s, '')} {_safe(s)}".strip()


def format_calibration(
    *,
    score: Optional[float],
    reliable: Optional[bool],
    multiplier: Optional[float],
    context: Optional[str],
) -> str:
    if score is None and multiplier is None and reliable is None and not context:
        return "—"

    rel = ""
    if reliable is True:
        rel = "reliable"
    elif reliable is False:
        rel = "unreliable"

    parts = [
        f"score <code>{_fmt_float(score, 3)}</code>",
        f"mult <code>{_fmt_float(multiplier, 3)}</code>",
    ]
    if rel:
        parts.append(_safe(rel))
    if context:
        parts.append(f"ctx <code>{_safe(context)}</code>")
    return " | ".join(parts)


# -------------------------
# Formatter
# -------------------------


class AlertFormatter:
    def __init__(self, *, disable_preview: bool = True):
        self.disable_preview = bool(disable_preview)

    def _infer_take(self, a: AlertData) -> str:
        """Infer who to take from matchup + side (best-effort).

        Matchup is typically formatted as: "Away vs Home".
        For head-to-head winner markets in this repo:
          - side=YES => buy YES on HOME team
          - side=NO  => buy NO on HOME team (i.e., away team wins)
        """
        m = str(a.matchup or "")
        side = str(a.side or "").upper().strip()
        if " vs " in m:
            away, home = [p.strip() for p in m.split(" vs ", 1)]
            if side == "YES":
                return f"TAKE: {home} to win (buy YES)"
            if side == "NO":
                return f"TAKE: {away} to win (buy NO on {home})"
        if side in {"YES", "NO"}:
            return f"TAKE: BUY_{side}"
        return "TAKE: —"

    def format_standard_alert_text(self, a: AlertData) -> str:
        """Plain-text formatter optimized for readability.

        Clawdbot relay delivery does not apply Telegram parse modes, so we keep
        this intentionally short and scannable.

        To reduce giant link previews, we display the Kalshi URL without the
        scheme ("https://").
        """
        sport_emoji = get_sport_emoji(a.sport)
        tier_emoji = get_tier_emoji(a.confidence_tier)

        sport = str(a.sport or "").upper()
        action = str(a.action or "").upper()

        url = build_kalshi_url(event_ticker=a.event_ticker, market_ticker=a.market_ticker)
        url_disp = url.replace("https://", "") if url else None

        # Header line: keep the 3 things Michael cares about first.
        line1 = (
            f"{sport_emoji} {sport} | {action} | Edge {_fmt_pp(a.edge_pct, 1)}"
            + (f" | Conf {int(a.confidence)}/100{tier_emoji}" if a.confidence is not None else "")
        )

        # Second line: matchup + state.
        line2 = str(a.matchup or "")
        if a.game_state:
            line2 = f"{line2} — {str(a.game_state)}"

        lines = [
            line1,
            line2,
            self._infer_take(a),
            (
                f"Model {100.0*float(a.p_model or 0.0):.1f}% | Mkt {_fmt_cents(a.p_market)}"
                + (f" | Net {_fmt_cents(a.entry_net)}" if a.entry_net is not None else "")
            ),
        ]

        # Size line (always show, but keep compact)
        if a.contracts is not None or a.stake is not None:
            size = f"Size {int(a.contracts or 0)}"
            if a.limited_reason:
                size += f" ({a.limited_reason})"
            if a.stake is not None:
                size += f" | Stake {_fmt_money(a.stake)}"
            lines.append(size)
        elif a.limited_reason:
            lines.append(f"Size (blocked): {a.limited_reason}")

        if url_disp:
            lines.append(f"Kalshi {url_disp}")

        return "\n".join([ln for ln in lines if ln is not None and str(ln).strip()]).strip()

    def format_standard_alert(self, a: AlertData) -> str:
        # When delivering via Clawdbot relay, parse modes aren't applied; emit plain text.
        use_relay = str(os.environ.get("USE_CLAWDBOT_RELAY", "")).strip().lower() in {"1", "true", "yes"}
        if use_relay:
            return self.format_standard_alert_text(a)

        sport_emoji = get_sport_emoji(a.sport)
        tier_emoji = get_tier_emoji(a.confidence_tier)

        header_bits = [
            f"{sport_emoji} <b>EDGE DETECTED</b>",
            f"<b>{_safe(str(a.sport).upper())}</b>",
        ]
        if a.regime_state:
            header_bits.append(f"<b>{_safe(a.regime_state)}</b>")
        header = " | ".join(header_bits)

        lines = [
            header,
            f"<b>{_safe(a.matchup)}</b>",
            _safe(a.game_state or ""),
            "",
            f"<b>{_safe(self._infer_take(a))}</b>",
            f"Side: <b>{_safe(a.side)}</b> | Action: <b>{_safe(a.action)}</b>",
            f"Model: <b>{_fmt_pct(a.p_model)}</b> | Market: <b>{_fmt_cents(a.p_market)}</b>"
            + (f" | Net entry: <b>{_fmt_cents(a.entry_net)}</b>" if a.entry_net is not None else ""),
            f"Edge: <b>{_fmt_pp(a.edge_pct, 1)}</b>"
            + (f" | EV: <b>{_fmt_pp(a.ev_pct, 1)}</b>" if a.ev_pct is not None else "")
            + (
                f" | Conf: <b>{int(a.confidence)}/100</b> {tier_emoji}" if a.confidence is not None else ""
            ),
            "",
        ]

        if a.contracts is not None or a.stake is not None or a.fraction is not None:
            lines.append(
                "Size: "
                f"<b>{int(a.contracts or 0)}</b> contracts | "
                f"Stake: <b>{_fmt_money(a.stake)}</b> | "
                f"Frac: <b>{_fmt_pct(a.fraction, 2)}</b>"
            )

        if a.bankroll is not None or a.drawdown is not None:
            lines.append(
                "Bankroll: "
                f"<b>{_fmt_money(a.bankroll)}</b> | "
                f"Drawdown: <b>{_fmt_pct(a.drawdown, 1)}</b>"
            )

        if a.bucket:
            lines.append(f"Bucket: <code>{_safe(a.bucket)}</code>")
        if a.sigma_eff is not None or a.regime_score is not None:
            lines.append(
                f"Sigma_eff: <code>{_fmt_float(a.sigma_eff, 3)}</code> | "
                f"Regime score: <code>{_fmt_float(a.regime_score, 2)}</code>"
            )

        if a.modelability_score is not None or a.modelability_tier is not None:
            lines.append(
                "Modelability: "
                f"<b>{_safe(str(a.modelability_tier or ''))}</b> "
                f"(<code>{int(a.modelability_score) if a.modelability_score is not None else '—'}</code>/100)"
            )

        if a.poly_price is not None or a.poly_agreement is not None:
            lines.append(
                "Poly: "
                f"prob <b>{_fmt_pct(a.poly_price)}</b> | "
                f"{get_agreement_display(a.poly_agreement)} | "
                f"adj <code>{_fmt_float(a.poly_adjustment, 3)}</code>"
            )

        if any(
            x is not None
            for x in (a.calibration_score, a.calibration_multiplier, a.calibration_reliable)
        ) or a.calibration_context:
            lines.append(
                "Calibration: " + format_calibration(
                    score=a.calibration_score,
                    reliable=a.calibration_reliable,
                    multiplier=a.calibration_multiplier,
                    context=a.calibration_context,
                )
            )

        if a.persistence_status is not None:
            age_s = _fmt_float(a.persistence_age_seconds, 0)
            lines.append(
                f"Persistence: <b>{_safe(str(a.persistence_status))}</b> | age <code>{age_s}s</code>"
            )

        # Sprint 30 sizing breakdown
        if a.final_fraction is not None or a.raw_kelly is not None:
            lines.append(
                "Sizer: "
                f"raw_kelly <code>{_fmt_float(a.raw_kelly, 3)}</code> | "
                f"base <code>{_fmt_float(a.base_kelly_fraction, 3)}</code> | "
                f"conf× <code>{_fmt_float(a.confidence_multiplier, 3)}</code> | "
                f"state× <code>{_fmt_float(a.state_multiplier, 3)}</code> | "
                f"dd× <code>{_fmt_float(a.drawdown_multiplier, 3)}</code> | "
                f"sport× <code>{_fmt_float(a.sport_multiplier, 3)}</code> | "
                f"final <code>{_fmt_float(a.final_fraction, 3)}</code>"
            )

        url = build_kalshi_url(event_ticker=a.event_ticker, market_ticker=a.market_ticker)
        if url:
            lines.append(f"Market: <a href=\"{_safe(url)}\">{_safe(a.market_ticker)}</a>")
            # Make the CTA obvious on mobile clients.
            lines.append(f"🔗 <a href=\"{_safe(url)}\">TRADE ON KALSHI</a>")

        if a.limited_reason:
            lines.append(f"⚠️ <i>Size limited:</i> <code>{_safe(a.limited_reason)}</code>")

        if a.extra:
            # Keep extra compact.
            lines.append(f"<i>Extra:</i> <code>{_safe(a.extra)}</code>")

        lines.append("")
        lines.append(f"<i>{_safe(a.ts)}</i>")
        return "\n".join([ln for ln in lines if ln is not None])

    def format_compact_alert(self, a: AlertData) -> str:
        sport_emoji = get_sport_emoji(a.sport)
        tier_emoji = get_tier_emoji(a.confidence_tier)
        url = build_kalshi_url(event_ticker=a.event_ticker, market_ticker=a.market_ticker)
        link = f"<a href=\"{_safe(url)}\">Kalshi</a>" if url else "Kalshi"

        parts = [
            f"{sport_emoji} <b>{_safe(a.matchup)}</b>",
            _safe(a.game_state or ""),
            f"Edge <b>{_fmt_pp(a.edge_pct, 1)}</b> | Conf <b>{int(a.confidence or 0)}/100</b> {tier_emoji}",
            f"{_safe(a.action)} { _fmt_cents(a.p_market)} (model {_fmt_pct(a.p_model)})",
        ]
        if a.contracts is not None:
            parts.append(f"Size <b>{int(a.contracts)}</b> | {link}")
        else:
            parts.append(link)

        return "\n".join([p for p in parts if p])

    def format_explain_alert(self, a: AlertData) -> str:
        msg = self.format_standard_alert(a)
        # Append factor breakdown + reasoning.
        lines = [msg, "", "<b>Explain</b>"]

        if a.confidence_factors:
            cf = dict(a.confidence_factors)
            lines.append(
                "Conf breakdown: "
                f"edge {float(cf.get('edge_magnitude', 0.0)):.1f}/25, "
                f"cal {float(cf.get('calibration', 0.0)):.1f}/25, "
                f"poly {float(cf.get('poly_validation', 0.0)):.1f}/20, "
                f"mkt {float(cf.get('market_quality', 0.0)):.1f}/15, "
                f"time {float(cf.get('timing', 0.0)):.1f}/15"
            )

        if a.confidence_reasoning:
            lines.append(f"Reasoning: <code>{_safe(a.confidence_reasoning)}</code>")

        return "\n".join(lines)

    def format_paused_alert(self, a: AlertData) -> str:
        sport_emoji = get_sport_emoji(a.sport)
        lines = [
            f"{sport_emoji} <b>ALERTS PAUSED</b> | <b>{_safe(str(a.sport).upper())}</b>",
            f"Reason: <code>{_safe(a.limited_reason or 'PAUSED')}</code>",
        ]
        if a.bankroll is not None or a.drawdown is not None:
            lines.append(
                f"Bankroll: <b>{_fmt_money(a.bankroll)}</b> | Drawdown: <b>{_fmt_pct(a.drawdown, 1)}</b>"
            )
        lines.append(f"<i>{_safe(a.ts)}</i>")
        return "\n".join(lines)

    def format_tracking_alert(self, a: AlertData) -> str:
        sport_emoji = get_sport_emoji(a.sport)
        url = build_kalshi_url(event_ticker=a.event_ticker, market_ticker=a.market_ticker)
        link = f"<a href=\"{_safe(url)}\">{_safe(a.market_ticker)}</a>" if url else _safe(a.market_ticker)

        age_s = _fmt_float(a.persistence_age_seconds, 0)
        lines = [
            f"{sport_emoji} <b>EDGE TRACKING</b> | <b>{_safe(str(a.sport).upper())}</b>",
            f"<b>{_safe(a.matchup)}</b>",
            _safe(a.game_state or ""),
            "",
            f"Edge: <b>{_fmt_pp(a.edge_pct, 1)}</b> | Conf: <b>{int(a.confidence or 0)}/100</b>",
            f"Persistence: <b>{_safe(str(a.persistence_status or 'TRACKING'))}</b> | age <code>{age_s}s</code>",
            f"Market: {link}",
            f"<i>{_safe(a.ts)}</i>",
        ]
        return "\n".join([x for x in lines if x])


# -------------------------
# Builders
# -------------------------


def build_alert_data_from_processed_edge(pe: Any, *, bankroll: Optional[float] = None, drawdown: Optional[float] = None) -> AlertData:
    """Convert UnifiedPipelineV2.ProcessedEdge -> AlertData (best-effort)."""

    sport = str(getattr(pe, "sport", "") or "")
    matchup = str(getattr(pe, "matchup", "") or "")

    market_ticker = str(getattr(pe, "market_ticker", "") or getattr(pe, "market_id", "") or "")
    # legacy ProcessedEdge currently doesn't include event_ticker; caller can patch it
    event_ticker = getattr(pe, "event_ticker", None)

    return AlertData(
        ts=_utc_now_iso(),
        sport=sport,
        matchup=matchup,
        game_state=str(getattr(pe, "game_state", "") or ""),
        market_ticker=market_ticker,
        event_ticker=event_ticker,
        side="YES" if str(getattr(pe, "direction", "HOME")).upper() == "HOME" else "NO",
        action="BUY_YES" if str(getattr(pe, "direction", "HOME")).upper() == "HOME" else "BUY_NO",
        p_model=float(getattr(pe, "model_prob", 0.0) or 0.0),
        p_market=float(getattr(pe, "kalshi_price", 0.0) or 0.0),
        edge_pct=float(getattr(pe, "edge_pct", 0.0) or 0.0),
        confidence=int(getattr(pe, "confidence_score", 0) or 0),
        confidence_tier=str(getattr(pe, "confidence_tier", "") or ""),
        confidence_reasoning=str(getattr(pe, "confidence_reasoning", "") or "") or None,
        poly_price=getattr(pe, "poly_price", None),
        poly_agreement=str(getattr(pe, "poly_agreement", "") or "") or None,
        poly_adjustment=getattr(pe, "poly_adjustment", None),
        calibration_multiplier=float(getattr(pe, "calibration_score", 0.0) or 0.0) if hasattr(pe, "calibration_score") else None,
        calibration_reliable=bool(getattr(pe, "calibration_reliable", False)) if hasattr(pe, "calibration_reliable") else None,
        persistence_status=str(getattr(pe, "persistence_status", "") or "") or None,
        persistence_age_seconds=float(getattr(pe, "persistence_age_seconds", 0.0) or 0.0) if hasattr(pe, "persistence_age_seconds") else None,
        modelability_score=int(getattr(pe, "modelability_score", 0) or 0) if hasattr(pe, "modelability_score") else None,
        modelability_tier=str(getattr(pe, "modelability_tier", "") or "") or None,
        contracts=int(getattr(pe, "contracts", 0) or 0) if hasattr(pe, "contracts") else None,
        stake=float(getattr(pe, "bet_amount", 0.0) or 0.0) if hasattr(pe, "bet_amount") else None,
        bankroll=bankroll,
        drawdown=drawdown,
        sizing_state=str(getattr(pe, "sizing_state", "") or "") or None,
        limited_reason=str(getattr(pe, "block_reason", "") or "") or None,
        extra={"confidence_reasoning": str(getattr(pe, "confidence_reasoning", "") or "")},
    )


# -------------------------
# CLI
# -------------------------


def _sample_alert() -> AlertData:
    return AlertData(
        ts=_utc_now_iso(),
        sport="nba",
        matchup="Lakers vs Celtics",
        game_state="Q3 | 04:32 | LAL 78 - BOS 81",
        market_ticker="KXNBAGAME-26FEB01LALBOS-WIN",
        event_ticker="KXNBAGAME-26FEB01LALBOS",
        side="YES",
        action="BUY_YES",
        p_model=0.62,
        p_market=0.54,
        entry_net=0.545,
        edge_pct=8.0,
        ev_pct=3.1,
        bucket="nba_q3_close",
        regime_state="NORMAL",
        regime_score=0.15,
        sigma_eff=0.85,
        confidence=78,
        confidence_tier="TIER_1",
        confidence_factors={
            "edge_magnitude": 20.0,
            "calibration": 18.0,
            "poly_validation": 15.0,
            "market_quality": 12.0,
            "timing": 13.0,
        },
        confidence_reasoning="edge strong; spread tight; poly agrees",
        calibration_score=0.72,
        calibration_multiplier=1.05,
        calibration_reliable=True,
        calibration_context="nba:Q3_close",
        poly_price=0.60,
        poly_agreement="AGREE",
        poly_adjustment=1.02,
        persistence_status="APPROVED",
        persistence_age_seconds=180.0,
        modelability_score=82,
        modelability_tier="HIGH",
        contracts=120,
        stake=65.40,
        fraction=0.015,
        bankroll=4200.0,
        drawdown=0.06,
        sizing_state="NORMAL",
        limited_reason=None,
        raw_kelly=0.174,
        base_kelly_fraction=0.132,
        confidence_multiplier=0.76,
        state_multiplier=1.00,
        drawdown_multiplier=1.00,
        sport_multiplier=1.00,
        final_fraction=0.015,
        extra={"note": "sample"},
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["standard", "compact", "explain", "paused", "tracking"], nargs="?", default="standard")
    args = ap.parse_args()

    a = _sample_alert()
    fmt = AlertFormatter()

    if args.mode == "standard":
        print(fmt.format_standard_alert(a))
    elif args.mode == "compact":
        print(fmt.format_compact_alert(a))
    elif args.mode == "explain":
        print(fmt.format_explain_alert(a))
    elif args.mode == "paused":
        a.limited_reason = "PAUSED_DRAWDOWN"
        a.sizing_state = "PAUSED"
        print(fmt.format_paused_alert(a))
    elif args.mode == "tracking":
        a.persistence_status = "TRACKING"
        a.persistence_age_seconds = 45.0
        print(fmt.format_tracking_alert(a))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
