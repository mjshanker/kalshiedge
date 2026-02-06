"""arbitrage_detector.py

Sprint 32 — Cross-platform arbitrage detection (Kalshi ↔ Polymarket).

Design goals:
- Identify 2-leg, same-event arbitrage opportunities.
- Account for platform fees via FeeCalculator.
- Prevent alert spam via cooldown.
- Persist active opportunities in JSON so restarts don't resend.

This module is intentionally decoupled from the live polling/trading loop.
UnifiedPipeline calls scan_for_arbitrage() after fetching both platforms.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

from fee_calculator import FeeCalculator
from market_matcher import MarketMatcher, MatchedMarket


@dataclass(frozen=True)
class ArbitrageOpportunity:
    # Identity
    opportunity_id: str
    ts: float

    # Market identity
    sport: str
    title: str
    kalshi_market_id: str
    kalshi_event_ticker: str | None
    polymarket_condition_id: str
    polymarket_slug: str | None

    # Prices
    kalshi_yes: float
    kalshi_no: float
    poly_yes: float
    poly_no: float

    # Recommended execution
    kalshi_side: str  # YES/NO
    poly_side: str  # YES/NO

    # Economics
    divergence_pct: float
    gross_profit_pct: float
    fees_pct: float
    net_profit_pct: float

    # Sizing/liq
    max_size_usd: float
    expected_profit_usd: float
    kalshi_liquidity_usd: float
    poly_liquidity_usd: float

    # Links
    kalshi_url: str | None
    polymarket_url: str | None

    # State
    executed: bool = False
    last_alert_ts: float | None = None


@dataclass
class ArbitrageConfig:
    min_divergence_pct: float = 0.05
    min_net_profit_pct: float = 0.02
    min_volume_usd: float = 1000.0
    cooldown_minutes: int = 15
    persistence_path: str = "/home/claude/kalshi-edge/state/arbitrage_opportunities.json"


class ArbitrageDetector:
    def __init__(
        self,
        *,
        config: Optional[ArbitrageConfig] = None,
        fee_calculator: Optional[FeeCalculator] = None,
        matcher: Optional[MarketMatcher] = None,
    ):
        self.config = config or ArbitrageConfig()
        self.fees = fee_calculator or FeeCalculator()
        self.matcher = matcher or MarketMatcher()
        self.persistence_file = Path(self.config.persistence_path)
        self._state: Dict[str, dict] = self._load_state()

    # -----------------
    # Persistence
    # -----------------

    def _load_state(self) -> Dict[str, dict]:
        try:
            if self.persistence_file.exists():
                return json.loads(self.persistence_file.read_text())
        except Exception:
            return {}
        return {}

    def _save_state(self) -> None:
        try:
            self.persistence_file.parent.mkdir(parents=True, exist_ok=True)
            self.persistence_file.write_text(json.dumps(self._state, indent=2, sort_keys=True))
        except Exception:
            pass

    # -----------------
    # Cooldown / state
    # -----------------

    def _key(self, *, kalshi_market_id: str, poly_condition_id: str, kalshi_side: str, poly_side: str) -> str:
        return f"{kalshi_market_id}|{poly_condition_id}|K:{kalshi_side}|P:{poly_side}"

    def _is_in_cooldown(self, key: str) -> bool:
        rec = self._state.get(key) or {}
        last = rec.get("last_alert_ts")
        if not last:
            return False
        cooldown_s = int(self.config.cooldown_minutes) * 60
        return (time.time() - float(last)) < cooldown_s

    def get_active_opportunities(self) -> List[ArbitrageOpportunity]:
        out: List[ArbitrageOpportunity] = []
        for key, rec in (self._state or {}).items():
            try:
                out.append(ArbitrageOpportunity(**rec))
            except Exception:
                continue
        return out

    def mark_executed(self, opportunity_id: str) -> None:
        for key, rec in (self._state or {}).items():
            if str(rec.get("opportunity_id")) == str(opportunity_id):
                rec["executed"] = True
        self._save_state()

    # -----------------
    # Main API
    # -----------------

    def scan_for_arbitrage(self, *, kalshi_markets: List[dict], poly_markets: List[dict]) -> List[ArbitrageOpportunity]:
        """Main entry point.

        Args:
            kalshi_markets: list of Kalshi market dicts (from kalshi_client)
            poly_markets: list of Polymarket market dicts (from polymarket_client)

        Returns:
            List of newly-detected opportunities (not in cooldown).
        """
        matches: List[MatchedMarket] = self.matcher.match_markets(kalshi_markets or [], poly_markets or [])
        opportunities: List[ArbitrageOpportunity] = []

        for m in matches:
            opp = self._evaluate_opportunity(m)
            if opp is None:
                continue

            key = self._key(
                kalshi_market_id=opp.kalshi_market_id,
                poly_condition_id=opp.polymarket_condition_id,
                kalshi_side=opp.kalshi_side,
                poly_side=opp.poly_side,
            )

            if self._is_in_cooldown(key):
                continue

            # Persist + mark alert ts
            opp_dict = asdict(opp)
            opp_dict["last_alert_ts"] = time.time()
            self._state[key] = opp_dict
            self._save_state()

            opportunities.append(ArbitrageOpportunity(**opp_dict))

        return opportunities

    def _evaluate_opportunity(self, matched: MatchedMarket) -> Optional[ArbitrageOpportunity]:
        km = matched.kalshi_market
        pm = matched.poly_market

        # Prices
        kalshi_yes = float(km.get("yes_ask") or 0.0)
        kalshi_no = float(1.0 - float(km.get("yes_bid") or 0.0)) if km.get("yes_bid") is not None else float(1.0 - kalshi_yes)

        poly_prices = pm.get("outcome_prices") or []
        if not poly_prices or len(poly_prices) < 1:
            return None
        poly_yes = float(poly_prices[0])
        poly_no = float(poly_prices[1]) if len(poly_prices) > 1 else float(1.0 - poly_yes)

        # Divergence: use YES-YES gap (symmetric proxy)
        divergence = abs(poly_yes - kalshi_yes)
        if divergence < float(self.config.min_divergence_pct):
            return None

        # Liquidity/volume filters
        kalshi_vol = float(km.get("volume") or 0.0)
        poly_liq = float(pm.get("liquidity") or pm.get("volume") or 0.0)
        if max(kalshi_vol, poly_liq) < float(self.config.min_volume_usd):
            return None

        # Choose best direction
        net_profit_pct, kalshi_side, poly_side = self.fees.calculate_arb_profit(
            kalshi_yes=kalshi_yes,
            kalshi_no=kalshi_no,
            poly_yes=poly_yes,
            poly_no=poly_no,
            contracts=1,
        )

        if net_profit_pct < float(self.config.min_net_profit_pct):
            return None

        # Gross profit pct (no fees): based on chosen sides
        if kalshi_side == "YES" and poly_side == "NO":
            outlay = kalshi_yes + poly_no
            gross_profit = 1.0 - outlay
            fee_bd = self.fees.total_arb_fees(kalshi_price=kalshi_yes, poly_price=poly_no, contracts=1, outlay=outlay)
        else:
            outlay = kalshi_no + poly_yes
            gross_profit = 1.0 - outlay
            fee_bd = self.fees.total_arb_fees(kalshi_price=kalshi_no, poly_price=poly_yes, contracts=1, outlay=outlay)

        gross_profit_pct = (gross_profit / outlay) if outlay > 0 else 0.0

        # Sizing heuristic: use the smaller of platform liquidity proxies.
        # Kalshi volume is already USD-like in this codebase; Poly liquidity is USD in gamma.
        kalshi_liq_usd = kalshi_vol
        poly_liq_usd = poly_liq
        max_size = max(0.0, min(kalshi_liq_usd, poly_liq_usd))

        # Expected profit for max sizing (linear scaling)
        expected_profit = max_size * float(net_profit_pct)

        title = str(km.get("event_name") or km.get("title") or pm.get("question") or "")

        # Links (best-effort)
        kalshi_market_id = str(km.get("market_id") or "")
        kalshi_url = f"https://kalshi.com/markets/{kalshi_market_id}" if kalshi_market_id else None

        slug = pm.get("slug")
        poly_url = f"https://polymarket.com/event/{slug}" if slug else None

        opp_id = f"arb:{kalshi_market_id}:{pm.get('condition_id') or pm.get('id') or ''}:{kalshi_side}-{poly_side}"

        return ArbitrageOpportunity(
            opportunity_id=str(opp_id),
            ts=time.time(),
            sport=str(matched.sport or ""),
            title=title,
            kalshi_market_id=kalshi_market_id,
            kalshi_event_ticker=(km.get("event_ticker") or None),
            polymarket_condition_id=str(pm.get("condition_id") or pm.get("id") or ""),
            polymarket_slug=str(slug) if slug else None,
            kalshi_yes=float(kalshi_yes),
            kalshi_no=float(kalshi_no),
            poly_yes=float(poly_yes),
            poly_no=float(poly_no),
            kalshi_side=str(kalshi_side),
            poly_side=str(poly_side),
            divergence_pct=float(divergence),
            gross_profit_pct=float(gross_profit_pct),
            fees_pct=float(fee_bd.total_fee_pct_of_outlay),
            net_profit_pct=float(net_profit_pct),
            max_size_usd=float(max_size),
            expected_profit_usd=float(expected_profit),
            kalshi_liquidity_usd=float(kalshi_liq_usd),
            poly_liquidity_usd=float(poly_liq_usd),
            kalshi_url=kalshi_url,
            polymarket_url=poly_url,
            executed=False,
            last_alert_ts=None,
        )
