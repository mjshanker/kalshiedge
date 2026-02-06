"""fee_calculator.py

Sprint 32 — Cross-platform arbitrage fees (Kalshi + Polymarket).

This module intentionally keeps the fee model simple and explicit.
All prices are expressed in dollars on [0, 1].

Assumptions (per spec):
- Kalshi fee: 2% of potential profit (winnings), min $0.01 per contract
- Polymarket fee: 2% on winnings at settlement

For a $1 binary contract bought at price p:
- Gross profit if it wins: (1 - p)
- Fee is applied to that gross profit.

These functions are designed for arbitrage pairs that guarantee a $1 payout
across two platforms by buying opposite outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple

Side = Literal["YES", "NO"]


@dataclass(frozen=True)
class FeeBreakdown:
    kalshi_fee_usd: float
    poly_fee_usd: float
    total_fee_usd: float
    kalshi_fee_pct_of_outlay: float
    poly_fee_pct_of_outlay: float
    total_fee_pct_of_outlay: float


class FeeCalculator:
    """Fee model helper for arbitrage calculations."""

    # Spec constants
    KALSHI_FEE_RATE = 0.02
    KALSHI_MIN_FEE_PER_CONTRACT = 0.01
    POLY_FEE_RATE = 0.02

    @staticmethod
    def _clamp_price(p: float) -> float:
        p = float(p)
        if p < 0.0:
            return 0.0
        if p > 1.0:
            return 1.0
        return p

    # -----------------
    # Kalshi
    # -----------------

    def kalshi_fee(self, price: float, contracts: int = 1) -> float:
        """Kalshi fee in USD.

        Fee = 2% of (potential profit) with min $0.01 per contract.
        Potential profit for a $1 contract bought at price p is (1 - p).
        """
        p = self._clamp_price(price)
        c = max(0, int(contracts))
        fee_per = max(self.KALSHI_FEE_RATE * (1.0 - p), self.KALSHI_MIN_FEE_PER_CONTRACT)
        return float(fee_per) * float(c)

    def kalshi_fee_pct(self, price: float, *, outlay: float, contracts: int = 1) -> float:
        """Kalshi fee as a fraction of outlay."""
        outlay = float(outlay)
        if outlay <= 0:
            return 0.0
        return self.kalshi_fee(price, contracts=contracts) / outlay

    # -----------------
    # Polymarket
    # -----------------

    def poly_fee(self, price: float, contracts: int = 1) -> float:
        """Polymarket settlement fee in USD.

        Fee = 2% of (winnings). For our purposes this matches 2% of (1 - p).
        """
        p = self._clamp_price(price)
        c = max(0, int(contracts))
        fee_per = self.POLY_FEE_RATE * (1.0 - p)
        return float(fee_per) * float(c)

    def poly_fee_pct(self, price: float, *, outlay: float, contracts: int = 1) -> float:
        outlay = float(outlay)
        if outlay <= 0:
            return 0.0
        return self.poly_fee(price, contracts=contracts) / outlay

    # -----------------
    # Arbitrage helpers
    # -----------------

    def total_arb_fees(
        self,
        *,
        kalshi_price: float,
        poly_price: float,
        contracts: int = 1,
        outlay: float | None = None,
    ) -> FeeBreakdown:
        """Combined fee breakdown for a 2-leg arb."""
        c = max(0, int(contracts))
        kalshi_fee_usd = self.kalshi_fee(kalshi_price, contracts=c)
        poly_fee_usd = self.poly_fee(poly_price, contracts=c)
        total_fee_usd = float(kalshi_fee_usd) + float(poly_fee_usd)

        if outlay is None:
            outlay = (float(kalshi_price) + float(poly_price)) * float(c)

        outlay = float(outlay)
        if outlay <= 0:
            return FeeBreakdown(
                kalshi_fee_usd=float(kalshi_fee_usd),
                poly_fee_usd=float(poly_fee_usd),
                total_fee_usd=float(total_fee_usd),
                kalshi_fee_pct_of_outlay=0.0,
                poly_fee_pct_of_outlay=0.0,
                total_fee_pct_of_outlay=0.0,
            )

        return FeeBreakdown(
            kalshi_fee_usd=float(kalshi_fee_usd),
            poly_fee_usd=float(poly_fee_usd),
            total_fee_usd=float(total_fee_usd),
            kalshi_fee_pct_of_outlay=float(kalshi_fee_usd) / outlay,
            poly_fee_pct_of_outlay=float(poly_fee_usd) / outlay,
            total_fee_pct_of_outlay=float(total_fee_usd) / outlay,
        )

    def calculate_arb_profit(
        self,
        *,
        kalshi_yes: float,
        kalshi_no: float,
        poly_yes: float,
        poly_no: float,
        contracts: int = 1,
    ) -> Tuple[float, Side, Side]:
        """Pick the best 2-leg arb strategy.

        Returns:
            (net_profit_pct_of_outlay, kalshi_side, poly_side)

        Strategy A: Buy YES on Kalshi + Buy NO on Polymarket
        Strategy B: Buy NO on Kalshi  + Buy YES on Polymarket
        """
        c = max(1, int(contracts))

        # Strategy A
        outlay_a = (float(kalshi_yes) + float(poly_no)) * c
        gross_a = 1.0 * c - outlay_a
        fees_a = self.kalshi_fee(kalshi_yes, contracts=c) + self.poly_fee(poly_no, contracts=c)
        net_a = gross_a - fees_a
        net_pct_a = (net_a / outlay_a) if outlay_a > 0 else -1e9

        # Strategy B
        outlay_b = (float(kalshi_no) + float(poly_yes)) * c
        gross_b = 1.0 * c - outlay_b
        fees_b = self.kalshi_fee(kalshi_no, contracts=c) + self.poly_fee(poly_yes, contracts=c)
        net_b = gross_b - fees_b
        net_pct_b = (net_b / outlay_b) if outlay_b > 0 else -1e9

        if net_pct_a >= net_pct_b:
            return float(net_pct_a), "YES", "NO"
        return float(net_pct_b), "NO", "YES"

    def calculate_breakeven_divergence(self, *, kalshi_yes: float, poly_yes: float) -> float:
        """Compute the minimum (poly_yes - kalshi_yes) required to break even.

        Assumes you can buy NO on Polymarket at (1 - poly_yes) (i.e., no spread).

        Break-even condition (per contract):
            net = (poly_yes - kalshi_yes) - kalshi_fee(kalshi_yes) - poly_fee(1 - poly_yes) >= 0

        Returns:
            divergence as a fraction (e.g., 0.05 == 5%).
        """
        ky = self._clamp_price(kalshi_yes)
        py = self._clamp_price(poly_yes)
        pn = 1.0 - py

        fees = self.kalshi_fee(ky, contracts=1) + self.poly_fee(pn, contracts=1)
        # divergence needed so that (py - ky) >= fees
        return float(max(0.0, fees))
