"""unified_pipeline.py

Sprint 21 — Final Integration

Unified orchestration class per spec.

Flow:
1) Fetch game data (ESPN, UFC, Tennis)
2) Fetch market data (Kalshi, Polymarket)
3) Match games to markets
4) For each: coeffs → model prob → bucket → confidence → bet size → alert
5) Log everything, update regime tracker

The system is alert-first (no auto-execution).
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import aiohttp

from espn_client import ESPNClient
from kalshi_client import KalshiClient
from ufc_client import UFCClient
from tennis_client import TennisClient
from econ_scanner import EconScanner
from polymarket_client import PolymarketClient

from models.nba_model import nba_win_probability, parse_game_clock
from models.nfl_model import nfl_win_probability, parse_nfl_game_clock

from context_builder import ContextBuilder
from prior_fusion import PriorFusedModel
from models.ufc_model import ufc_win_probability
from models.tennis_model import live_tennis_probability
from models.soccer_model import soccer_match_probability
from models.cbb_model import cbb_live_win_probability

from edge_calculator import calculate_edge, calculate_three_way_edge
from confidence_engine import calculate_confidence
from confidence_grader import ConfidenceGrader
from calibration_tracker import CalibrationTracker
from stats_store import StatsStore
from scenario_bucketer import make_bucket
from dynamic_sizer import DynamicSizer
from bankroll_tracker import BankrollTracker
from risk_limits import RiskManager, RiskParams
from regime_tracker import RegimeTracker
from coeff_store import CoeffStore, NBA_COEFFICIENTS
from predictions_log import load_predictions, log_prediction, update_prediction
from matcher import GameMarketMatcher
from alert_formatter import AlertData, AlertFormatter, build_alert_data_from_processed_edge
from alerter import TelegramAlerter, should_send_alert
from arbitrage_detector import ArbitrageDetector, ArbitrageConfig
from outcome_tracker import OutcomeTracker
from edge_persistence import EdgePersistenceTracker, EdgeStatus
from market_filter import MarketFilter

# Sprint 34: Paper trading / simulated positions
from position_tracker import PositionTracker
from trade_simulator import TradeSimulator, SimulatorConfig
from paper_trading_stats import PaperTradingStats

# Sprint 35: Telegram commands
from telegram_commands import TelegramCommandHandler

# Sprint 31: Event monitoring
try:
    from event_monitor import init_event_monitor, get_event_monitor
    from event_signals import EventSignal
except Exception:  # pragma: no cover
    init_event_monitor = None
    get_event_monitor = None
    EventSignal = None

logger = logging.getLogger(__name__)

# Telegram routing config moved to alerter.TelegramAlerter


def _safe(s: Any) -> str:
    return str(s).replace("<", "&lt;").replace(">", "&gt;")


def _poly_agreement(p_model: float, p_poly: Optional[float], tol: float = 0.06) -> str:
    if p_poly is None:
        return "N/A"
    return "AGREE" if abs(float(p_model) - float(p_poly)) <= float(tol) else "DISAGREE"


class UnifiedPipeline:
    """UnifiedPipeline.

    Config keys (defaults per spec):
      - base_edge_threshold: 0.08
      - min_confidence: 40
      - poll_interval: 5
      - cooldown_seconds: 300

    Env:
      - TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
      - BANKROLL (optional)
    """

    def __init__(self, config: Optional[dict] = None):
        cfg = dict(config or {})

        self.config = cfg
        self.base_edge_threshold = float(cfg.get("base_edge_threshold", 0.08))
        self.min_confidence = int(cfg.get("min_confidence", 40))
        self.poll_interval = float(cfg.get("poll_interval", 5.0))
        self.cooldown_seconds = int(cfg.get("cooldown_seconds", 300))

        # Alerting behavior
        # If True, we will still send edge alerts even when the DynamicSizer returns 0 contracts
        # (e.g., due to caps, MIN_CONTRACTS, PAUSED_DRAWDOWN). The alert will show size=0 and
        # include the sizer limited_reason.
        az_env = str(os.environ.get("ALERT_WHEN_SIZER_ZERO", "")).strip().lower()
        az_cfg = cfg.get("alert_when_sizer_zero")
        if az_cfg is not None:
            self.alert_when_sizer_zero = bool(az_cfg)
        elif az_env:
            self.alert_when_sizer_zero = az_env in {"1", "true", "yes", "y", "on"}
        else:
            self.alert_when_sizer_zero = False

        # Data clients
        self.espn = ESPNClient()
        self.kalshi = KalshiClient()
        self.ufc_client = UFCClient()
        self.tennis_client = TennisClient()
        self.polymarket = PolymarketClient()
        self.econ_scanner = EconScanner()

        # Core
        self.stats_store = StatsStore()
        self.bankroll_tracker = BankrollTracker(initial_bankroll=float(os.environ.get("BANKROLL", 1000.0)))
        # Sprint 25: dynamic Kelly sizer (confidence-weighted + drawdown + streaks)
        self.sizer = DynamicSizer()
        self.sizer.set_bankroll(self.bankroll_tracker.state.bankroll)
        self.risk_manager = RiskManager(params=RiskParams())
        self.regime_tracker = RegimeTracker()
        self.coeff_store = CoeffStore()
        self.matcher = GameMarketMatcher()
        self.outcome_tracker = OutcomeTracker(sizer=self.sizer, bankroll_tracker=self.bankroll_tracker)

        # Sprint 27: edge persistence tracker (time-decay / stability gating)
        self.persistence_tracker = EdgePersistenceTracker()

        # Sprint 28: market selection filter (modelability gating)
        self.market_filter = MarketFilter()

        # Sprint 34: paper trading / simulated positions
        self.position_tracker = PositionTracker(store_path="data/positions.json")
        self.trade_simulator = TradeSimulator(
            position_tracker=self.position_tracker,
            config=SimulatorConfig(
                min_edge_to_enter=float(cfg.get("paper_min_edge", 5.0)),
                min_confidence_to_enter=int(cfg.get("paper_min_confidence", 60)),
            ),
            bankroll=float(os.environ.get("BANKROLL", 1000.0))
        )
        self.paper_stats = PaperTradingStats(
            position_tracker=self.position_tracker,
            store_path="data/paper_trading_stats.json"
        )

        # Sprint 23: calibration tracker
        self.calibration_tracker = CalibrationTracker()
        # Sprint 24: factor-based confidence grader (gracefully handles missing calibration stats)
        self.confidence_grader = ConfidenceGrader(calibration_tracker=self.calibration_tracker)

        # Sprint 22: carryover context builder (rest/injuries/travel)
        self.context_builder = ContextBuilder()

        # Ensure coeff version exists (NBA only in this repo today)
        self._ensure_coeff_versions()

        # Telegram (Sprint 30)
        self.alert_formatter = AlertFormatter()
        self.telegram_alerter = TelegramAlerter(
            bot_token=os.environ.get("TELEGRAM_BOT_TOKEN"),
            dm_chat_id=os.environ.get("TELEGRAM_CHAT_ID"),
            cooldown_seconds=self.cooldown_seconds,
            formatter=self.alert_formatter,
        )

        # Sprint 35: Command handler
        self.command_handler = TelegramCommandHandler(
            self.position_tracker,
            self.trade_simulator,
            self.paper_stats,
        )
        self.telegram_alerter.set_command_handler(self.command_handler)

        # Sprint 32: cross-platform arbitrage detector (Kalshi ↔ Polymarket)
        self.arb_detector = ArbitrageDetector(
            config=ArbitrageConfig(
                min_divergence_pct=float(cfg.get("arb_min_divergence_pct", 0.05)),
                min_net_profit_pct=float(cfg.get("arb_min_net_profit_pct", 0.02)),
                min_volume_usd=float(cfg.get("arb_min_volume_usd", 1000.0)),
                cooldown_minutes=int(cfg.get("arb_cooldown_minutes", 15)),
            )
        )

        # Sprint 31: event monitor (optional)
        self.event_monitor = None
        self._event_wake = asyncio.Event()
        self._last_event_signal = None
        if init_event_monitor is not None:
            try:
                # Register callback to trigger immediate scans + news-driven alerts
                self.event_monitor = init_event_monitor(on_signal=self._on_event_signal)
            except Exception:
                self.event_monitor = None

        # State
        self.running = False
        self.polls = 0
        self.alerts_sent = 0
        self.errors = 0

        # -------------------------
        # Truth instrumentation
        # -------------------------
        # The pipeline can otherwise run "silently" (no alerts) due to a mix of
        # no-live-games, no-matches, filters, cooldowns, and risk/health pauses.
        # We keep a lightweight, periodic heartbeat summary with reason codes.
        hb_env = os.environ.get("PIPELINE_HEARTBEAT_SECONDS")
        hb_cfg = cfg.get("heartbeat_seconds")
        try:
            self._heartbeat_seconds = int(hb_cfg if hb_cfg is not None else (hb_env if hb_env is not None else 300))
        except Exception:
            self._heartbeat_seconds = 300

        self._heartbeat_last = datetime.now(timezone.utc)
        self._heartbeat = {
            "cycles": 0,
            "alerts": 0,
            "errors": 0,
            "games": {},      # sport -> count
            "markets": {},    # sport -> count
            "matched": {},    # sport -> count
            "suppressed": {}, # reason -> count
            # Best (highest) edge_pct seen in this heartbeat window, plus why it didn't alert.
            "best": {
                "edge_pct": None,
                "block": None,
                "sport": None,
                "market_id": None,
                "matchup": None,
                "action": None,
                "confidence": None,
                "threshold": None,
            },
        }

    def _hb_incr(self, key: str, n: int = 1) -> None:
        try:
            self._heartbeat[key] = int(self._heartbeat.get(key, 0) or 0) + int(n)
        except Exception:
            pass

    def _hb_incr_map(self, bucket: str, key: str, n: int = 1) -> None:
        try:
            d = self._heartbeat.get(bucket)
            if not isinstance(d, dict):
                d = {}
                self._heartbeat[bucket] = d
            d[key] = int(d.get(key, 0) or 0) + int(n)
        except Exception:
            pass

    def _hb_suppress(self, reason: str, n: int = 1) -> None:
        self._hb_incr_map("suppressed", str(reason or "unknown"), n=n)

    def _hb_best(
        self,
        *,
        edge_pct: float,
        block: str,
        sport: Optional[str] = None,
        market_id: Optional[str] = None,
        matchup: Optional[str] = None,
        action: Optional[str] = None,
        confidence: Optional[int] = None,
        threshold: Optional[float] = None,
    ) -> None:
        """Track the highest edge_pct seen in the current heartbeat window.

        This is debugging telemetry: it tells us whether the system is *seeing* edges
        and which gate is blocking the best one.
        """
        try:
            best = self._heartbeat.get("best")
            if not isinstance(best, dict):
                best = {}
                self._heartbeat["best"] = best

            cur = best.get("edge_pct")
            cur_f = float(cur) if isinstance(cur, (int, float)) else float("-inf")
            e = float(edge_pct)
            if e <= cur_f:
                return

            best.update(
                {
                    "edge_pct": e,
                    "block": str(block or "unknown"),
                    "sport": str(sport) if sport is not None else None,
                    "market_id": str(market_id) if market_id is not None else None,
                    "matchup": str(matchup) if matchup is not None else None,
                    "action": str(action) if action is not None else None,
                    "confidence": int(confidence) if confidence is not None else None,
                    "threshold": float(threshold) if threshold is not None else None,
                }
            )
        except Exception:
            pass

    def _maybe_log_heartbeat(self) -> None:
        """Log a compact summary every N seconds (default 300)."""
        try:
            every = int(getattr(self, "_heartbeat_seconds", 0) or 0)
        except Exception:
            every = 0
        if every <= 0:
            return

        now = datetime.now(timezone.utc)
        elapsed = (now - self._heartbeat_last).total_seconds()
        if elapsed < float(every):
            return

        # Top suppression reasons
        suppressed = self._heartbeat.get("suppressed") if isinstance(self._heartbeat.get("suppressed"), dict) else {}
        top_supp = ""
        try:
            items = sorted(suppressed.items(), key=lambda kv: int(kv[1] or 0), reverse=True)[:6]
            top_supp = ",".join([f"{k}={int(v)}" for k, v in items if int(v or 0) > 0])
        except Exception:
            top_supp = ""

        def _fmt_map(bucket: str) -> str:
            d = self._heartbeat.get(bucket)
            if not isinstance(d, dict) or not d:
                return ""
            try:
                return ",".join([f"{k}={int(v)}" for k, v in sorted(d.items()) if int(v or 0) > 0])
            except Exception:
                return ""

        games_s = _fmt_map("games")
        markets_s = _fmt_map("markets")
        matched_s = _fmt_map("matched")

        # Model health snapshot (often the reason alerts stop).
        mh_n = mh_z = mh_cum = None
        mh_broken = None
        try:
            mh = self.regime_tracker.model_health
            mh_n = int(getattr(mh.stats.global_stats, "n", 0) or 0)
            mh_z = float(mh.stats.global_stats.z)
            mh_cum = float(getattr(mh.stats, "cumulative_log_score_advantage", 0.0) or 0.0)
            mh_broken = bool(mh.is_model_broken())
        except Exception:
            pass

        use_relay = str(os.environ.get("USE_CLAWDBOT_RELAY", "")).strip().lower() in {"1", "true", "yes"}
        token_set = bool(os.environ.get("TELEGRAM_BOT_TOKEN") or "")
        dm_set = bool(os.environ.get("TELEGRAM_CHAT_ID") or "")

        mh_n_s = str(mh_n) if mh_n is not None else "—"
        mh_z_s = f"{mh_z:.2f}" if isinstance(mh_z, (int, float)) else "—"
        mh_cum_s = f"{mh_cum:.1f}" if isinstance(mh_cum, (int, float)) else "—"
        mh_broken_s = str(mh_broken) if mh_broken is not None else "—"

        # Best-edge debug telemetry (what was the closest thing to an alert?)
        best = self._heartbeat.get("best") if isinstance(self._heartbeat.get("best"), dict) else {}
        best_s = ""
        try:
            be = best.get("edge_pct")
            if isinstance(be, (int, float)):
                b_thr = best.get("threshold")
                thr_s = f" thr={float(b_thr)*100.0:.1f}%" if isinstance(b_thr, (int, float)) else ""
                conf_s = f" conf={int(best.get('confidence'))}" if best.get("confidence") is not None else ""
                act_s = f" act={best.get('action')}" if best.get("action") else ""
                mkt_s = f" mkt={best.get('market_id')}" if best.get("market_id") else ""
                sport_s = f" sport={best.get('sport')}" if best.get("sport") else ""
                blk_s = f" block={best.get('block')}" if best.get("block") else ""
                best_s = f"best_edge[pct={float(be):.1f}%{thr_s}{conf_s}{act_s}{sport_s}{mkt_s}{blk_s}]"
        except Exception:
            best_s = ""

        logger.info(
            "HEARTBEAT | "
            f"polls={self.polls} alerts_total={self.alerts_sent} errors_total={self.errors} | "
            f"last={int(elapsed)}s cycles={int(self._heartbeat.get('cycles', 0) or 0)} "
            f"alerts={int(self._heartbeat.get('alerts', 0) or 0)} errors={int(self._heartbeat.get('errors', 0) or 0)} | "
            f"games[{games_s}] markets[{markets_s}] matched[{matched_s}] | "
            + (f"{best_s} | " if best_s else "")
            + f"suppressed[{top_supp}] | "
            + f"model_health[n={mh_n_s} z={mh_z_s} cum={mh_cum_s} broken={mh_broken_s}] | "
            + f"telegram[relay={use_relay} token={token_set} dm={dm_set}]"
        )

        # Reset window
        self._heartbeat_last = now
        self._heartbeat = {
            "cycles": 0,
            "alerts": 0,
            "errors": 0,
            "games": {},
            "markets": {},
            "matched": {},
            "suppressed": {},
            "best": {
                "edge_pct": None,
                "block": None,
                "sport": None,
                "market_id": None,
                "matchup": None,
                "action": None,
                "confidence": None,
                "threshold": None,
            },
        }

    def _ensure_coeff_versions(self) -> None:
        try:
            champ = self.coeff_store.get_champion("nba_inplay")
            if champ is None:
                self.coeff_store.create_initial_version(
                    model_name="nba_inplay",
                    specs=NBA_COEFFICIENTS,
                    created_by="unified_pipeline",
                    reason="bootstrap",
                    phase=1,
                    prior_var=1.0,
                )
        except Exception as e:
            logger.debug(f"CoeffStore bootstrap skipped/failed: {e}")

    # -------------------------
    # Main loop
    # -------------------------

    async def run(self, sports: List[str], dry_run: bool) -> None:
        """Main loop, poll every poll_interval seconds."""
        self.running = True
        sports_norm = [s.lower() for s in (sports or [])]
        logger.info(
            f"UnifiedPipeline start | sports={sports_norm} | dry_run={dry_run} | "
            f"threshold={self.base_edge_threshold:.3f} min_conf={self.min_confidence} poll={self.poll_interval}s"
        )

        try:
            # Start background event monitor tasks
            if self.event_monitor is not None:
                try:
                    await self.event_monitor.start()
                except Exception:
                    pass

            while self.running:
                await self._run_cycle(sports=sports_norm, dry_run=dry_run)

                # Either wait for the next poll tick OR an event-driven wakeup
                try:
                    await asyncio.wait_for(self._event_wake.wait(), timeout=float(self.poll_interval))
                except asyncio.TimeoutError:
                    pass
                finally:
                    try:
                        self._event_wake.clear()
                    except Exception:
                        pass

        except asyncio.CancelledError:
            pass
        finally:
            self.running = False
            if self.event_monitor is not None:
                try:
                    await self.event_monitor.stop()
                except Exception:
                    pass
            logger.info(
                f"UnifiedPipeline stop | polls={self.polls} alerts={self.alerts_sent} errors={self.errors}"
            )

    def stop(self) -> None:
        self.running = False

    # -----------------------------------------------------------------
    # Sprint 31: event-driven hooks
    # -----------------------------------------------------------------

    async def _on_event_signal(self, signal: "EventSignal") -> None:
        """Callback invoked by EventMonitor when a new signal is persisted."""

        self._last_event_signal = signal
        # Wake main loop early (immediate market scan)
        try:
            self._event_wake.set()
        except Exception:
            pass

    def _calculate_edge_with_events(self, *, sport: str, model_prob: float, home: str, away: str) -> float:
        """Apply event-driven team adjustments to model probability.

        For binary win markets the model_prob is the probability that the HOME team wins.
        """

        if self.event_monitor is None:
            return float(model_prob)

        try:
            adj_home = float(self.event_monitor.get_adjustment_for_team(sport=sport, team=home))
            adj_away = float(self.event_monitor.get_adjustment_for_team(sport=sport, team=away))
        except Exception:
            return float(model_prob)

        # If home gets worse (negative adj_home), home win prob should go down.
        # If away gets worse (negative adj_away), home win prob should go up.
        p_adj = float(model_prob) + adj_home - adj_away
        if p_adj < 0.01:
            p_adj = 0.01
        if p_adj > 0.99:
            p_adj = 0.99
        return float(p_adj)

    async def _send_event_driven_alert(self, *, alert_data: AlertData, signal: Optional["EventSignal"], dry_run: bool) -> None:
        """Send a NEWS-DRIVEN alert (always DM / high priority)."""

        headline = ""
        if signal is not None:
            headline = str(getattr(signal, "headline", "") or "")

        banner = "⚡ <b>NEWS-DRIVEN EDGE</b>"
        news_line = f"\n\n🏥 {headline}" if headline else ""
        footer = "\n\n⏰ <b>ACT FAST</b> — Market will adjust once news spreads"

        msg = f"{banner}{news_line}\n\n{self.alert_formatter.format_standard_alert(alert_data)}{footer}"

        if dry_run:
            logger.info(f"WOULD ALERT (news-driven dry-run):\n{msg}")
            return

        # Send to DM only (bypass group routing)
        try:
            if self.telegram_alerter.dm_chat_id:
                await self.telegram_alerter._send_message(chat_id=str(self.telegram_alerter.dm_chat_id), thread_id=None, text=msg)
            else:
                # fallback: send via normal routing
                await self.telegram_alerter.send_alert(alert_data, mode="standard")
        except Exception as e:
            logger.warning(f"Failed sending news-driven alert: {e}")

    async def _run_cycle(self, sports: List[str], dry_run: bool) -> None:
        """Update risk state, process each sport, update regime trackers."""
        self.polls += 1
        self._hb_incr("cycles", 1)
        self.bankroll_tracker.maybe_roll_day()

        # Sprint 27: keep persistence tracker memory bounded
        if self.polls % 720 == 0:  # ~1 hour at 5s poll
            try:
                self.persistence_tracker.clear_old_records()
            except Exception:
                pass

        # Reconcile outcomes periodically (cheap guard)
        if self.polls % 120 == 0:  # ~10 minutes at 5s poll
            try:
                await self.reconcile_outcomes()
            except Exception as e:
                logger.warning(f"reconcile_outcomes failed: {e}")

        sports = sports or ["nba"]
        if "all" in sports:
            sports = ["nba", "nfl", "soccer", "ufc", "tennis", "cbb", "econ"]

        # Fetch polymarket markets once per cycle (used as optional validation)
        poly_markets = await self._fetch_polymarket_markets()

        for sport in sports:
            try:
                if sport == "econ":
                    await self._process_econ(dry_run=dry_run)
                    continue

                games = await self._fetch_games(sport)
                markets = await self._fetch_kalshi_markets(sport)
                self._hb_incr_map("games", str(sport), len(games or []))
                self._hb_incr_map("markets", str(sport), len(markets or []))

                # Sprint 32: arbitrage scan after fetching both platforms
                try:
                    if sport in ("nba", "nfl"):
                        opps = self.arb_detector.scan_for_arbitrage(kalshi_markets=markets, poly_markets=poly_markets)
                        for opp in opps:
                            await self.telegram_alerter.send_arbitrage_alert(opp, dry_run=bool(dry_run))
                except Exception as e:
                    logger.debug(f"Arbitrage scan failed-open: {e}")

                # Match games to markets (tennis has no kalshi in this repo)
                if sport == "tennis":
                    # still allow logging/model-only in future; skip for now
                    continue

                matched = self.matcher.match_games_to_markets(games, markets, sport).get("matched", [])
                self._hb_incr_map("matched", str(sport), len(matched or []))

                # Build polymarket implied prices for this sport
                poly_prices = self._build_poly_prices_for_matched(poly_markets, matched)

                for m in matched:
                    await self._process_game(
                        game=m,
                        markets=markets,
                        poly_prices=poly_prices,
                        sport=sport,
                        dry_run=dry_run,
                    )

            except Exception as e:
                self.errors += 1
                self._hb_incr("errors", 1)
                logger.exception(f"Cycle error sport={sport}: {e}")

        # Periodic one-line truth summary (avoids silent failures)
        self._maybe_log_heartbeat()

    # -------------------------
    # Fetchers
    # -------------------------

    async def _fetch_games(self, sport: str) -> List[dict]:
        if sport == "nba":
            return await self.espn.fetch_live_nba_games()
        if sport == "nfl":
            return await self.espn.fetch_live_nfl_games()
        if sport == "soccer":
            if hasattr(self.espn, "get_soccer_games"):
                return await self.espn.get_soccer_games()
            return await self.espn.fetch_live_soccer_games()
        if sport == "ufc":
            events = await self.ufc_client.get_events()
            fights: List[dict] = []
            for ev in events:
                fights.extend(ev.get("fights", []))
            return fights
        if sport == "tennis":
            return await self.tennis_client.get_live_matches("atp")
        if sport == "cbb":
            return []
        return []

    async def _fetch_kalshi_markets(self, sport: str) -> List[dict]:
        if sport == "nba":
            return await self.kalshi.fetch_nba_markets()
        if sport == "nfl":
            return await self.kalshi.fetch_nfl_markets()
        if sport == "soccer":
            return await self.kalshi.fetch_soccer_markets()
        if sport == "ufc":
            return await self.kalshi.fetch_ufc_markets()
        if sport == "cbb":
            return await self.kalshi.fetch_cbb_markets()
        return []

    async def _fetch_polymarket_markets(self) -> List[dict]:
        try:
            return await self.polymarket.fetch_sports_markets()
        except Exception:
            return []

    def _build_poly_prices_for_matched(self, poly_markets: List[dict], matched: List[dict]) -> Dict[str, float]:
        """Best-effort mapping: kalshi_market_id -> polymarket implied prob.

        This is fuzzy: we look for both team names in the polymarket question.
        """
        out: Dict[str, float] = {}
        for rec in matched:
            mid = str(rec.get("kalshi_market_id") or "")
            home = str(rec.get("home_team") or "").lower()
            away = str(rec.get("away_team") or "").lower()
            if not mid or not home or not away:
                continue

            best: Optional[Tuple[float, float]] = None  # (volume, prob)
            for pm in poly_markets:
                q = str(pm.get("question") or "").lower()
                if home in q and away in q:
                    prices = pm.get("outcome_prices") or []
                    # For binary markets, outcome_prices[0] is often YES. If unknown, skip.
                    if prices and len(prices) >= 1:
                        prob = float(prices[0])
                        vol = float(pm.get("volume") or 0)
                        if best is None or vol > best[0]:
                            best = (vol, prob)
            if best is not None:
                out[mid] = float(best[1])
        return out

    # -------------------------
    # Per-game processing
    # -------------------------

    async def _process_game(self, game: dict, markets: list, poly_prices: Dict[str, float], sport: str, dry_run: bool) -> None:
        """Full pipeline: match → coeffs → prob → bucket → confidence → size → alert."""

        rec = game
        market_id = str(rec.get("kalshi_market_id") or "")
        game_id = str(rec.get("game_id") or rec.get("id") or "")

        home = rec.get("home_team") or "HOME"
        away = rec.get("away_team") or "AWAY"
        matchup = f"{away} vs {home}"

        # ----- Model probability -----
        gs: Dict[str, Any] = {
            "home_score": rec.get("home_score", 0),
            "away_score": rec.get("away_score", 0),
            "possession": rec.get("possession"),
            "minute": rec.get("minute", 0),
        }

        # Sprint 22 context (built once per game per cycle)
        context = None
        try:
            context = await self.context_builder.build(
                {
                    "home_team_id": rec.get("home_team_id") or "",
                    "away_team_id": rec.get("away_team_id") or "",
                    "home_team": home,
                    "away_team": away,
                    "game_date": rec.get("game_date") or rec.get("date") or None,
                    # leave external_odds empty for now (neutral base prior)
                },
                sport=sport,
                asof_ts=None,
            )
        except Exception:
            context = None

        model_prob: Optional[float] = None
        model_probs_3way: Optional[Dict[str, float]] = None
        display_state = ""

        coeff_version_id: Optional[str] = None
        if sport == "nba":
            quarter = rec.get("quarter") or "Q1"
            clock = rec.get("time_remaining") or "12:00"
            seconds_remaining = parse_game_clock(str(quarter), str(clock))
            gs["seconds_remaining"] = seconds_remaining
            score_diff = int(gs["home_score"]) - int(gs["away_score"])
            has_possession = (rec.get("possession") == home) if rec.get("possession") else False

            # Coeffs currently not plumbed into nba_win_probability; we still attach version id for tracking.
            champ = self.coeff_store.get_champion("nba_inplay")
            coeff_version_id = champ.version_id if champ else None

            base_p = float(
                nba_win_probability(
                    score_diff=score_diff,
                    seconds_remaining=int(seconds_remaining),
                    home=True,
                    has_possession=bool(has_possession),
                )
            )

            # Sprint 22: fuse carryover prior into state model
            if context is not None:
                p_start = float(nba_win_probability(score_diff=0, seconds_remaining=2880, home=True, has_possession=False))
                fused = PriorFusedModel(base_probability=lambda _gs, p=base_p: p, sport="nba", p_state_start=p_start)
                model_prob, sigma_ctx = fused.probability(gs, context)
                gs["sigma_ctx"] = sigma_ctx
            else:
                model_prob = base_p
            display_state = f"{quarter} | {clock} | {away} {gs['away_score']} - {home} {gs['home_score']}"

        elif sport == "nfl":
            quarter = rec.get("quarter") or "Q1"
            clock = rec.get("time_remaining") or "15:00"
            seconds_remaining = parse_nfl_game_clock(str(quarter), str(clock))
            gs["seconds_remaining"] = seconds_remaining
            score_diff = int(gs["home_score"]) - int(gs["away_score"])
            base_p = float(
                nfl_win_probability(score_diff=score_diff, seconds_remaining=int(seconds_remaining), home=True)
            )
            if context is not None:
                p_start = float(nfl_win_probability(score_diff=0, seconds_remaining=3600, home=True))
                fused = PriorFusedModel(base_probability=lambda _gs, p=base_p: p, sport="nfl", p_state_start=p_start)
                model_prob, sigma_ctx = fused.probability(gs, context)
                gs["sigma_ctx"] = sigma_ctx
            else:
                model_prob = base_p
            display_state = f"{quarter} | {clock} | {away} {gs['away_score']} - {home} {gs['home_score']}"

        elif sport == "ufc":
            home_id = rec.get("home_fighter_id")
            away_id = rec.get("away_fighter_id")
            home_stats = await self.ufc_client.fetch_fighter_stats(str(home), espn_athlete_id=str(home_id or ""))
            away_stats = await self.ufc_client.fetch_fighter_stats(str(away), espn_athlete_id=str(away_id or ""))
            model_prob = float(ufc_win_probability(home_stats, away_stats))
            display_state = str(rec.get("event_name") or "UFC")

        elif sport == "soccer":
            minute = int(rec.get("minute", 0) or 0)
            gs["minute"] = minute
            model_probs_3way = soccer_match_probability(
                home_xg=float(rec.get("home_xg", 1.4) or 1.4),
                away_xg=float(rec.get("away_xg", 1.1) or 1.1),
                minutes_played=minute,
                home_score=int(gs["home_score"]),
                away_score=int(gs["away_score"]),
                home_red_cards=int(rec.get("home_red_cards", 0) or 0),
                away_red_cards=int(rec.get("away_red_cards", 0) or 0),
            )
            model_prob = float(model_probs_3way.get("home_win", 0.0) or 0.0)
            display_state = f"{minute}' | {away} {gs['away_score']} - {home} {gs['home_score']}"

        else:
            self._hb_suppress("unsupported_sport")
            return

        if model_prob is None:
            self._hb_suppress("no_model_prob")
            return

        # ----- Market prices -----
        ask = rec.get("kalshi_home_yes_ask")
        bid = rec.get("kalshi_home_yes_bid")
        volume = float(rec.get("kalshi_volume") or 0)
        if ask is None or bid is None:
            self._hb_suppress("missing_market_prices")
            return
        ask = float(ask)
        bid = float(bid)

        # ----- Market filter (Sprint 28) -----
        try:
            mkt_title = ""
            for mm in markets or []:
                if str(mm.get("market_id") or "") == market_id:
                    mkt_title = str(mm.get("title") or "")
                    break
            mf_res = self.market_filter.check_market(
                {
                    "market_id": market_id,
                    "sport": sport,
                    "title": mkt_title,
                    "volume": volume,
                    "yes_bid": bid,
                    "yes_ask": ask,
                }
            )
            if not mf_res.should_trade:
                logger.debug(
                    f"MarketFilter skip | sport={sport} market_id={market_id} score={mf_res.score} tier={mf_res.tier.value} title={_safe(mkt_title)[:120]}"
                )
                self._hb_suppress("market_filter_skip")
                return
        except Exception as e:
            logger.debug(f"MarketFilter failed-open: {e}")

        # Sprint 31: odds movement detection (feed-driven)
        if self.event_monitor is not None:
            try:
                # Use YES ask as a consistent reference price; volume is Kalshi-reported.
                sigs = self.event_monitor.odds_detector.ingest_tick(
                    market_id=str(market_id or matchup),
                    price_yes=float(ask),
                    volume=float(volume or 0.0),
                    sport=str(sport or ""),
                    team=str(home) if "home" in locals() else None,
                )
                for s in sigs:
                    asyncio.create_task(self.event_monitor.process_signal(s))
            except Exception:
                pass

        # Sprint 31: apply event-driven probability adjustments
        try:
            if sport != "soccer":
                model_prob = self._calculate_edge_with_events(sport=sport, model_prob=float(model_prob), home=str(home), away=str(away))
        except Exception:
            pass

        # ----- Edge -----
        if sport == "soccer" and model_probs_3way is not None:
            edge_result = calculate_three_way_edge(
                model_probs_3way,
                {
                    "home_win_ask": rec.get("kalshi_home_yes_ask"),
                    "home_win_bid": rec.get("kalshi_home_yes_bid"),
                    "draw_ask": rec.get("kalshi_draw_yes_ask"),
                    "draw_bid": rec.get("kalshi_draw_yes_bid"),
                    "away_win_ask": rec.get("kalshi_away_yes_ask"),
                    "away_win_bid": rec.get("kalshi_away_yes_bid"),
                },
            )
        else:
            edge_result = calculate_edge(model_prob, ask, bid)

        action = str(edge_result.get("action"))
        edge = float(edge_result.get("edge") or 0.0)
        edge_pct = float(edge_result.get("edge_pct") or 0.0)
        expected_value = float(edge_result.get("expected_value") or 0.0)

        # ----- Side mapping (BUY_NO -> transform to NO-space for confidence/sizing) -----
        side = "YES"
        p_for_conf = float(model_prob)
        price_ask = float(ask)
        price_bid = float(bid)
        p_market = float(ask)

        if action == "BUY_NO":
            side = "NO"
            p_for_conf = 1.0 - float(model_prob)
            price_ask = 1.0 - float(bid)  # buy NO price
            price_bid = 1.0 - float(ask)
            p_market = price_ask

        # ----- Bucket -----
        bucket = make_bucket(sport, gs)

        # ----- Polymarket validation (optional) -----
        poly_prob = poly_prices.get(market_id)
        poly_tag = _poly_agreement(p_for_conf, poly_prob)

        # ----- Regime (update microstructure + compute combined score) -----
        try:
            spread = max(0.0, float(ask) - float(bid))
            self.regime_tracker.market_regime.record_snapshot(
                {
                    "spread": spread,
                    "volume": volume,
                    "seconds_to_close": float(rec.get("seconds_to_close") or 3600),
                }
            )
        except Exception:
            pass

        regime_score = self.regime_tracker.get_combined_score(sport=sport, bucket=bucket)
        threshold = self.regime_tracker.get_threshold_adjustment(self.base_edge_threshold, sport=sport, bucket=bucket)
        regime_multiplier = self.regime_tracker.get_sizing_multiplier(sport=sport, bucket=bucket)

        # ----- Calibration context + multiplier (Sprint 23) -----
        cal_ctx = self.calibration_tracker.extract_context(
            sport=sport,
            game_state=display_state,
            edge_pct=edge_pct,
            entry_price=float(price_ask),
        )
        cal_mult = self.calibration_tracker.get_calibration_multiplier(cal_ctx)

        # ----- Trade diagnostics (sigma/p_adj/fees) from legacy engine -----
        # Sprint 24 replaces the confidence *score* itself; we keep the diagnostics for sizing.
        conf = calculate_confidence(
            p_model=p_for_conf,
            price_ask=float(price_ask),
            price_bid=float(price_bid) if price_bid is not None else None,
            contracts=100,
            bucket=bucket,
            stats_store=self.stats_store,
            count=0.0,
            poly_prob=poly_prob,
            volume=max(100.0, volume),
            seconds_to_close=float(rec.get("seconds_to_close") or 3600),
            maker=False,
            slippage=0.0,
            regime_score=regime_score,
            calibration_multiplier=1.0,
        )

        # ----- Confidence grade (Sprint 24) -----
        grade = self.confidence_grader.grade(
            sport=sport,
            edge_pct=float(edge_pct),
            p_model=float(p_for_conf),
            p_market=float(p_market),
            ask=float(price_ask),
            bid=float(price_bid) if price_bid is not None else float(price_ask),
            volume=float(volume),
            seconds_to_close=float(rec.get("seconds_to_close") or 3600),
            poly_prob=poly_prob,
            calibration_context_key=cal_ctx,
        )
        confidence = int(grade.score)

        # ----- Bet sizing (Sprint 25: confidence-weighted Kelly + caps) -----
        # Sync bankroll into sizer (sizer persists independently; bankroll_tracker remains the source of truth)
        try:
            self.sizer.set_bankroll(float(self.bankroll_tracker.state.bankroll))
        except Exception:
            pass

        bet = self.sizer.size_bet(
            p_model=float(p_for_conf),
            p_market=float(conf["entry_net"]),
            confidence=float(confidence),
            bankroll=float(self.bankroll_tracker.state.bankroll),
            sport=sport,
            game_id=str(game_id),
        )

        # Apply regime multiplier as a final scaling (keeps sizer logic simple)
        if float(regime_multiplier) != 1.0 and bet.contracts > 0:
            scaled_stake = float(bet.stake) * float(regime_multiplier)
            # Re-apply caps via single-bet cap only (regime is small adjustment)
            max_stake = float(self.bankroll_tracker.state.bankroll) * 0.03
            scaled_stake = min(scaled_stake, max_stake)
            scaled_contracts = int(scaled_stake / float(conf["entry_net"]))
            if scaled_contracts >= 10:
                bet.contracts = int(scaled_contracts)
                bet.stake = float(scaled_contracts) * float(conf["entry_net"])
                bet.fraction = bet.stake / float(self.bankroll_tracker.state.bankroll)
                bet.details["regime_multiplier"] = float(regime_multiplier)
            else:
                bet.contracts = 0
                bet.stake = 0.0
                bet.fraction = 0.0
                bet.limited_reason = bet.limited_reason or "MIN_CONTRACTS"

        # ----- Log everything (even NO_TRADE) -----
        matchup = f"{away} vs {home}"
        pred = log_prediction(
            sport=sport,
            game_id=game_id,
            matchup=matchup,
            game_state=display_state,
            model_prob=float(model_prob),
            kalshi_ask=float(ask),
            kalshi_bid=float(bid),
            edge_pct=float(edge_pct),
            action=action,
            recommended_side=side,
            alert_sent=False,
            market_id=market_id,
            coeff_version_id=coeff_version_id,
            bucket=bucket,
            confidence=confidence,
            contracts=int(bet.contracts) if bet.contracts else 0,
            stake=float(bet.stake) if bet.stake else 0.0,
            fraction=float(bet.fraction) if bet.fraction else 0.0,
            regime_score=float(regime_score),
            poly_prob=poly_prob,
            poly_agreement=poly_tag,
            expected_value=expected_value,
            edge=edge,
            entry_price=float(p_market),
            entry_net=float(conf["entry_net"]),
            sigma_eff=float(conf["sigma_eff"]),
            threshold=float(threshold),
            meta={
                "state": bet.state.value if hasattr(bet.state, "value") else str(bet.state),
                "sizing_details": dict(getattr(bet, "details", {}) or {}),
                "limited_reason": bet.limited_reason,
                "p_exec": conf.get("p_exec"),
                "p_edge": conf.get("p_edge"),
                "p_val": conf.get("p_val"),
                "spread": conf.get("spread"),
                # Sprint 24 confidence gradation
                "confidence_tier": grade.tier.value,
                "confidence_factors": grade.factors.as_dict(),
                "confidence_notes": list(getattr(grade, "notes", ()) or ()),
                # Sprint 23 calibration
                "calibration_context": cal_ctx.to_str(),
                "calibration_multiplier": float(cal_mult),
                # Sprint 22 context logging
                "context_prior_logit": getattr(context, "prior_logit", None) if context is not None else None,
                "context_sigma": getattr(context, "context_sigma", None) if context is not None else None,
                "context_flags": list(getattr(context, "flags", ())) if context is not None else [],
                "context_base_prior_logit": getattr(context, "base_prior_logit", None) if context is not None else None,
                "context_rest_adj_points": getattr(context, "rest_adjustment", None) if context is not None else None,
                "context_injury_adj_points": getattr(context, "injury_adjustment", None) if context is not None else None,
                "context_travel_adj_points": getattr(context, "travel_adjustment", None) if context is not None else None,
                "sigma_fused": gs.get("sigma_ctx"),
            },
        )

        # Sprint 23: log pending calibration only when we have an edge signal
        try:
            if action != "NO_TRADE" and float(edge_pct) >= 5.0 and pred and pred.get("id"):
                self.calibration_tracker.log_prediction(
                    prediction_id=str(pred.get("id")),
                    sport=sport,
                    game_state=display_state,
                    edge_pct=float(edge_pct),
                    entry_price=float(price_ask),
                    p_win=float(p_for_conf),
                    ts=str(pred.get("timestamp") or None),
                    # Sprint 31 enrichment (used by daily digest)
                    confidence_score=float(confidence) if confidence is not None else None,
                    confidence_tier=str(grade.tier.value) if grade is not None else None,
                    calibration_score=float(cal_mult) if cal_mult is not None else None,
                    suggested_bet=f"{action} {side}" if action and side else None,
                )
        except Exception:
            pass

        # ----- Decision gates -----
        if action == "NO_TRADE":
            self._hb_best(
                edge_pct=float(edge_pct),
                block="no_trade",
                sport=str(sport),
                market_id=str(market_id),
                matchup=str(matchup),
                action=str(action),
                confidence=int(confidence) if confidence is not None else None,
                threshold=float(threshold) if threshold is not None else None,
            )
            self._hb_suppress("no_trade")
            return
        if self.regime_tracker.should_pause(sport=sport, bucket=bucket):
            try:
                if self.regime_tracker.model_health.is_model_broken():
                    self._hb_best(
                        edge_pct=float(edge_pct),
                        block="pause_model_broken",
                        sport=str(sport),
                        market_id=str(market_id),
                        matchup=str(matchup),
                        action=str(action),
                        confidence=int(confidence) if confidence is not None else None,
                        threshold=float(threshold) if threshold is not None else None,
                    )
                    self._hb_suppress("pause_model_broken")
                else:
                    self._hb_best(
                        edge_pct=float(edge_pct),
                        block="pause_regime_score",
                        sport=str(sport),
                        market_id=str(market_id),
                        matchup=str(matchup),
                        action=str(action),
                        confidence=int(confidence) if confidence is not None else None,
                        threshold=float(threshold) if threshold is not None else None,
                    )
                    self._hb_suppress("pause_regime_score")
            except Exception:
                self._hb_best(
                    edge_pct=float(edge_pct),
                    block="pause_regime",
                    sport=str(sport),
                    market_id=str(market_id),
                    matchup=str(matchup),
                    action=str(action),
                    confidence=int(confidence) if confidence is not None else None,
                    threshold=float(threshold) if threshold is not None else None,
                )
                self._hb_suppress("pause_regime")
            return
        if edge < threshold:
            self._hb_best(
                edge_pct=float(edge_pct),
                block="edge_below_threshold",
                sport=str(sport),
                market_id=str(market_id),
                matchup=str(matchup),
                action=str(action),
                confidence=int(confidence) if confidence is not None else None,
                threshold=float(threshold) if threshold is not None else None,
            )
            self._hb_suppress("edge_below_threshold")
            return
        if confidence < self.min_confidence:
            self._hb_best(
                edge_pct=float(edge_pct),
                block="confidence_below_min",
                sport=str(sport),
                market_id=str(market_id),
                matchup=str(matchup),
                action=str(action),
                confidence=int(confidence) if confidence is not None else None,
                threshold=float(threshold) if threshold is not None else None,
            )
            self._hb_suppress("confidence_below_min")
            return
        sizer_blocked = bool(int(getattr(bet, "contracts", 0) or 0) <= 0)
        if sizer_blocked and not bool(getattr(self, "alert_when_sizer_zero", False)):
            self._hb_best(
                edge_pct=float(edge_pct),
                block="sizer_zero_contracts",
                sport=str(sport),
                market_id=str(market_id),
                matchup=str(matchup),
                action=str(action),
                confidence=int(confidence) if confidence is not None else None,
                threshold=float(threshold) if threshold is not None else None,
            )
            self._hb_suppress("sizer_zero_contracts")
            return

        # Sprint 27: persistence gate (avoid alerting on momentary spikes)
        news_driven = False
        if self.event_monitor is not None:
            try:
                if self.event_monitor.should_bypass_persistence(sport=str(sport), team=str(home), market_id=str(market_id or "")):
                    news_driven = True
                elif self.event_monitor.should_bypass_persistence(sport=str(sport), team=str(away), market_id=str(market_id or "")):
                    news_driven = True
            except Exception:
                pass

        if not news_driven:
            status = self.persistence_tracker.record_edge(
                game_id=str(game_id),
                sport=str(sport),
                edge_pct=float(edge_pct),
                price=float(p_market),
            )
            if status == EdgeStatus.TRACKING:
                logger.info(
                    f"EDGE TRACKING | sport={sport} game_id={game_id} market_id={market_id} edge_pct={edge_pct:.1f} price={p_market:.3f}"
                )
                self._hb_best(
                    edge_pct=float(edge_pct),
                    block="persistence_tracking",
                    sport=str(sport),
                    market_id=str(market_id),
                    matchup=str(matchup),
                    action=str(action),
                    confidence=int(confidence) if confidence is not None else None,
                    threshold=float(threshold) if threshold is not None else None,
                )
                self._hb_suppress("persistence_tracking")
                return
            if status == EdgeStatus.DISCARDED:
                logger.info(
                    f"EDGE DISCARDED | sport={sport} game_id={game_id} market_id={market_id} edge_pct={edge_pct:.1f} price={p_market:.3f}"
                )
                self._hb_best(
                    edge_pct=float(edge_pct),
                    block="persistence_discarded",
                    sport=str(sport),
                    market_id=str(market_id),
                    matchup=str(matchup),
                    action=str(action),
                    confidence=int(confidence) if confidence is not None else None,
                    threshold=float(threshold) if threshold is not None else None,
                )
                self._hb_suppress("persistence_discarded")
                return

        # ----- Sprint 34: Paper Trading Decision -----
        # Check if we should enter/hold/add/bail instead of just alerting
        is_live = bool(display_state and ("Q" in display_state or "'" in display_state))
        trade_decision = self.trade_simulator.evaluate_edge(
            market_ticker=str(market_id or matchup),
            market_title=matchup,
            sport=sport,
            game_id=str(game_id),
            side=side,
            current_price=float(p_market),
            model_prob=float(p_for_conf),
            edge_pct=float(edge_pct),
            confidence_score=int(confidence),
            bucket_id=bucket,
            is_live=is_live
        )

        # Handle paper trading decisions
        if trade_decision.action == "hold":
            # Position exists, no material change — suppress alert (solves microfluctuation spam)
            logger.debug(f"PAPER HOLD | {matchup} | {trade_decision.reason}")
            self._hb_best(
                edge_pct=float(edge_pct),
                block="paper_hold",
                sport=str(sport),
                market_id=str(market_id),
                matchup=str(matchup),
                action=str(action),
                confidence=int(confidence) if confidence is not None else None,
                threshold=float(threshold) if threshold is not None else None,
            )
            self._hb_suppress("paper_hold")
            return
        elif trade_decision.action == "skip":
            # Didn't meet paper trading thresholds
            logger.debug(f"PAPER SKIP | {matchup} | {trade_decision.reason}")
            self._hb_best(
                edge_pct=float(edge_pct),
                block="paper_skip",
                sport=str(sport),
                market_id=str(market_id),
                matchup=str(matchup),
                action=str(action),
                confidence=int(confidence) if confidence is not None else None,
                threshold=float(threshold) if threshold is not None else None,
            )
            self._hb_suppress("paper_skip")
            return
        elif trade_decision.action == "bail":
            # Bailed out of position — still send alert
            logger.info(f"PAPER BAIL | {matchup} | {trade_decision.reason}")
        elif trade_decision.action == "add":
            # Added to position — still send alert
            logger.info(f"PAPER ADD | {matchup} | {trade_decision.reason}")
        elif trade_decision.action == "enter":
            # New position entry — send alert
            logger.info(f"PAPER ENTER | {matchup} | {trade_decision.reason} | ${trade_decision.size_usd:.2f}")

        # Cooldown gate (recorded only when we will actually send).
        # If the sizer blocked the bet (0 contracts), use a separate cooldown key so we
        # still allow a later actionable (non-zero) alert through.
        cooldown_action = action if not sizer_blocked else f"{action}_BLOCKED"
        if not should_send_alert(market_id or matchup, cooldown_action, cooldown_seconds=self.cooldown_seconds):
            self._hb_best(
                edge_pct=float(edge_pct),
                block="cooldown",
                sport=str(sport),
                market_id=str(market_id),
                matchup=str(matchup),
                action=str(action),
                confidence=int(confidence) if confidence is not None else None,
                threshold=float(threshold) if threshold is not None else None,
            )
            self._hb_suppress("cooldown")
            return

        # ----- Alert -----
        alert_payload = {
            "sport": sport,
            "title": matchup,
            "game_state": display_state,
            "side": side,
            "action": action,
            "p_model": p_for_conf,
            "p_market": p_market,
            "edge": edge,
            "edge_pct": edge_pct,
            "expected_value": expected_value,
            "bucket": bucket,
            "confidence": confidence,
            "confidence_tier": grade.tier.value,
            "confidence_factors": grade.factors.as_dict(),
            "sigma_eff": float(conf["sigma_eff"]),
            "entry_net": float(conf["entry_net"]),
            "regime_score": regime_score,
            "regime_state": bet.state.value if hasattr(bet.state, "value") else str(bet.state),
            "sizing_details": dict(getattr(bet, "details", {}) or {}),
            "contracts": bet.contracts,
            "stake": bet.stake,
            "fraction": bet.fraction,
            "bankroll": self.bankroll_tracker.state.bankroll,
            "drawdown": self.bankroll_tracker.state.drawdown,
            "limited_reason": bet.limited_reason,
            "market_id": market_id,
            "event_ticker": str(rec.get("kalshi_event_ticker") or "") or None,
            "extra": {"poly": poly_tag, "poly_prob": poly_prob},
        }

        alert_data = self._build_alert_data(alert_payload)
        msg = self.alert_formatter.format_standard_alert(alert_data)

        # Mark alert_sent for the last prediction row (best-effort)
        if dry_run:
            if news_driven:
                await self._send_event_driven_alert(alert_data=alert_data, signal=self._last_event_signal, dry_run=True)
            else:
                logger.info(f"WOULD ALERT (dry-run):\n{msg}")

            try:
                rec_p = self.persistence_tracker.get_record(game_id=str(game_id), sport=str(sport))
                if rec_p is not None:
                    rec_p.alerted = True
            except Exception:
                pass
        else:
            if news_driven:
                await self._send_event_driven_alert(alert_data=alert_data, signal=self._last_event_signal, dry_run=False)
            else:
                await self.telegram_alerter.send_alert(alert_data, mode="standard")

            self.alerts_sent += 1
            self._hb_incr("alerts", 1)
            try:
                rec_p = self.persistence_tracker.get_record(game_id=str(game_id), sport=str(sport))
                if rec_p is not None:
                    rec_p.alerted = True
            except Exception:
                pass

            # Mark prediction row as an alert for downstream reporting/digest.
            try:
                if pred and pred.get("id"):
                    update_prediction(str(pred.get("id")), {"alert_sent": True})
                    pred["alert_sent"] = True
            except Exception:
                pass

            # record open bet for exposure tracking + later close-out (Sprint 25)
            try:
                if pred and pred.get("id") and market_id and int(getattr(bet, "contracts", 0) or 0) > 0:
                    self.sizer.open_bet(
                        bet_id=str(pred.get("id")),
                        market_id=str(market_id),
                        game_id=str(game_id),
                        sport=str(sport),
                        side=str(side),
                        contracts=int(bet.contracts),
                        entry_price=float(conf["entry_net"]),
                    )
            except Exception as e:
                logger.warning(f"Failed to record sizer bet: {e}")

            # legacy bookkeeping (kept for compatibility)
            try:
                if market_id and int(getattr(bet, "contracts", 0) or 0) > 0:
                    self.bankroll_tracker.add_position(
                        market_id=market_id,
                        game_id=game_id,
                        sport=sport,
                        side=side,
                        contracts=int(bet.contracts),
                        entry_price=float(price_ask),
                    )
            except Exception as e:
                logger.warning(f"Failed to record position: {e}")

    def _build_alert_data(self, alert: dict) -> AlertData:
        """Normalize legacy alert payload -> AlertData (Sprint 30)."""

        sd = dict(alert.get("sizing_details") or {})

        return AlertData(
            ts=datetime.utcnow().replace(tzinfo=timezone.utc).replace(microsecond=0).isoformat(),
            sport=str(alert.get("sport") or ""),
            matchup=str(alert.get("title") or ""),
            game_state=str(alert.get("game_state") or ""),
            market_ticker=str(alert.get("market_id") or ""),
            event_ticker=alert.get("event_ticker"),
            side=str(alert.get("side") or "YES"),
            action=str(alert.get("action") or ""),
            p_model=float(alert.get("p_model") or 0.0),
            p_market=float(alert.get("p_market") or 0.0),
            entry_net=float(alert.get("entry_net")) if alert.get("entry_net") is not None else None,
            edge_pct=float(alert.get("edge_pct") or 0.0),
            ev_pct=(100.0 * float(alert.get("expected_value"))) if alert.get("expected_value") is not None else None,
            bucket=alert.get("bucket"),
            regime_state=alert.get("regime_state"),
            regime_score=alert.get("regime_score"),
            sigma_eff=alert.get("sigma_eff"),
            confidence=int(alert.get("confidence")) if alert.get("confidence") is not None else None,
            confidence_tier=alert.get("confidence_tier"),
            confidence_factors=alert.get("confidence_factors"),
            calibration_score=alert.get("calibration_score"),
            calibration_multiplier=alert.get("calibration_multiplier"),
            calibration_reliable=alert.get("calibration_reliable"),
            calibration_context=alert.get("calibration_context"),
            poly_price=alert.get("poly_price"),
            poly_agreement=alert.get("poly_agreement"),
            poly_adjustment=alert.get("poly_adjustment"),
            persistence_status=alert.get("persistence_status"),
            persistence_age_seconds=alert.get("persistence_age_seconds"),
            modelability_score=alert.get("modelability_score"),
            modelability_tier=alert.get("modelability_tier"),
            contracts=int(alert.get("contracts")) if alert.get("contracts") is not None else None,
            stake=float(alert.get("stake")) if alert.get("stake") is not None else None,
            fraction=float(alert.get("fraction")) if alert.get("fraction") is not None else None,
            bankroll=float(alert.get("bankroll")) if alert.get("bankroll") is not None else None,
            drawdown=float(alert.get("drawdown")) if alert.get("drawdown") is not None else None,
            sizing_state=str(sd.get("state") or alert.get("regime_state") or "") or None,
            limited_reason=alert.get("limited_reason"),
            # Sprint 30 breakdown (propagated from DynamicSizer.SizeResult)
            raw_kelly=sd.get("raw_kelly"),
            base_kelly_fraction=sd.get("base_kelly_fraction"),
            confidence_multiplier=sd.get("confidence_multiplier"),
            state_multiplier=sd.get("performance_state_multiplier"),
            sport_multiplier=sd.get("sport_multiplier"),
            drawdown_multiplier=sd.get("drawdown_multiplier"),
            final_fraction=sd.get("f_final") or sd.get("final_fraction"),
            extra=alert.get("extra"),
        )

    # -------------------------
    # Telegram
    # -------------------------

    # Sprint 30: Telegram sending is delegated to alerter.TelegramAlerter

    # -------------------------
    # Econ (already self-contained)
    # -------------------------

    async def _process_econ(self, dry_run: bool) -> None:
        try:
            signals = await self.econ_scanner.scan()
        except Exception as e:
            logger.warning(f"Econ scan failed: {e}")
            self._hb_suppress("econ_scan_failed")
            return

        for sig in (signals or [])[:10]:
            if getattr(sig, "action", "NO_TRADE") == "NO_TRADE":
                continue
            market_id = getattr(sig, "ticker", None) or f"ECON:{getattr(sig, 'release', '')}:{getattr(sig, 'title', '')}"

            ticker = getattr(sig, "ticker", "") or ""
            matchup = f"{getattr(sig, 'release', 'ECON')} — {getattr(sig, 'title', '')}"
            side = "YES" if "YES" in str(getattr(sig, "action", "")).upper() else "NO"
            p_model = float(getattr(sig, "model_prob", 0.0) or 0.0)
            p_market = float(getattr(sig, "market_yes_ask", 0.0) or 0.0)
            edge_pct = float(getattr(sig, "edge", 0.0) or 0.0) * 100.0

            # ----- Paper Trading Decision (Sprint 35 fix) -----
            trade_decision = self.trade_simulator.evaluate_edge(
                market_ticker=str(ticker or market_id),
                market_title=matchup,
                sport="econ",
                game_id=None,
                side=side,
                current_price=p_market,
                model_prob=p_model,
                edge_pct=edge_pct,
                confidence_score=70,  # Default confidence for econ (no grading system)
                bucket_id="econ|general",
                is_live=False
            )

            # Handle paper trading decisions
            if trade_decision.action == "hold":
                logger.debug(f"PAPER HOLD | {matchup} | {trade_decision.reason}")
                self._hb_suppress("econ_paper_hold")
                continue
            elif trade_decision.action == "skip":
                logger.debug(f"PAPER SKIP | {matchup} | {trade_decision.reason}")
                self._hb_suppress("econ_paper_skip")
                continue
            elif trade_decision.action == "bail":
                logger.info(f"PAPER BAIL | {matchup} | {trade_decision.reason}")
            elif trade_decision.action == "add":
                logger.info(f"PAPER ADD | {matchup} | {trade_decision.reason}")
            elif trade_decision.action == "enter":
                logger.info(f"PAPER ENTER | {matchup} | {trade_decision.reason} | ${trade_decision.size_usd:.2f}")

            # Cooldown gate (recorded only when we will actually send).
            if not should_send_alert(str(market_id), str(getattr(sig, "action", "")), cooldown_seconds=self.cooldown_seconds):
                self._hb_suppress("econ_cooldown")
                continue

            econ_alert = AlertData(
                ts=datetime.utcnow().replace(tzinfo=timezone.utc).replace(microsecond=0).isoformat(),
                sport="econ",
                matchup=matchup,
                game_state="",
                market_ticker=str(ticker or market_id),
                event_ticker=None,
                side=side,
                action=str(getattr(sig, "action", "")),
                p_model=p_model,
                p_market=p_market,
                edge_pct=edge_pct,
                confidence=None,
                confidence_tier=None,
            )

            msg = self.alert_formatter.format_standard_alert(econ_alert)

            if dry_run:
                logger.info(f"WOULD ALERT (dry-run):\n{msg}")
            else:
                await self.telegram_alerter.send_alert(econ_alert, mode="standard")
                self.alerts_sent += 1
                self._hb_incr("alerts", 1)

    # -------------------------
    # Outcome reconciliation (Sprint 21 Part 4)
    # -------------------------

    async def reconcile_outcomes(self) -> int:
        """Update stats_store, regime_tracker, mark resolved, calculate P&L (best-effort)."""
        settled = await self.outcome_tracker.reconcile_outcomes()
        if settled <= 0:
            return 0

        # Reload predictions and process newly-settled rows.
        preds = load_predictions()
        updated = 0

        for p in preds:
            if not p.get("settled"):
                continue
            if p.get("_reconciled_v2"):
                continue

            try:
                sport = p.get("sport", "unknown")
                bucket = p.get("bucket") or "unknown"
                outcome = 1.0 if bool(p.get("outcome")) else 0.0

                # 1) Update bucket stats (bias/variance)
                self.stats_store.update(bucket=bucket, p_model=float(p.get("model_prob", 0.5)), outcome=outcome)

                # 2) Update model health tracker (inside regime tracker)
                adv = self.regime_tracker.model_health.update_from_prediction(p, bucket=bucket)

                # 3) Close any recorded open position and feed RiskManager outcome
                market_id = p.get("market_id")
                if market_id:
                    # Determine settlement price for our side
                    # p['action'] is based on home YES market. For recorded positions we stored side YES/NO.
                    side = (p.get("recommended_side") or "YES").upper()
                    if side == "YES":
                        exit_price = 1.0 if bool(p.get("outcome")) else 0.0
                    else:
                        exit_price = 1.0 if (not bool(p.get("outcome"))) else 0.0

                    # best-effort: close full position
                    try:
                        realized = self.bankroll_tracker.close_position(market_id=str(market_id), exit_price=float(exit_price))
                        # Update bankroll (cash PnL only): add realized
                        self.bankroll_tracker.update_bankroll(self.bankroll_tracker.state.bankroll + float(realized))
                        pnl_frac = float(realized) / float(self.bankroll_tracker.state.day_start_bankroll or 1.0)
                        conf = float(p.get("confidence") or 0.0)
                        self.risk_manager.register_trade_outcome(pnl_fraction_of_bankroll=pnl_frac, confidence=conf)
                    except Exception:
                        pass

                # Mark as reconciled (in-place update)
                p["_reconciled_v2"] = True
                if adv is not None:
                    p["model_logscore_advantage"] = float(adv)
                updated += 1

            except Exception as e:
                logger.debug(f"reconcile post-process failed: {e}")

        if updated:
            # Persist updated reconcile flags
            from predictions_log import save_predictions

            save_predictions(preds)

        logger.info(f"reconcile_outcomes: settled={settled} post_updated={updated}")
        return int(settled)


# ==========================================================
# Sprint 29 — UnifiedPipelineV2 integration
# ==========================================================

from dataclasses import dataclass

from calibration_tracker import get_game_context
from edge_persistence import get_persistence_tracker
from poly_validator import PolyValidator


@dataclass
class ProcessedEdge:
    # Identity
    game_id: str
    sport: str
    matchup: str
    direction: str

    # Core edge
    model_prob: float
    kalshi_price: float
    edge_pct: float

    # Sprint 23 calibration
    calibration_score: float
    calibration_reliable: bool

    # Sprint 24 confidence
    confidence_score: int
    confidence_tier: str
    confidence_reasoning: str

    # Sprint 26 poly validation
    poly_price: Optional[float]
    poly_agreement: str
    poly_adjustment: float

    # Sprint 27 persistence
    persistence_status: str
    persistence_age_seconds: float

    # Sprint 28 modelability
    modelability_score: int
    modelability_tier: str

    # Sprint 25 sizing
    bet_amount: float
    contracts: int
    sizing_state: str

    # Decision
    should_alert: bool
    block_reason: Optional[str] = None


class UnifiedPipelineV2(UnifiedPipeline):
    """Sprint 29: Semet-level optimization integration.

    This class keeps the existing UnifiedPipeline IO/orchestration but makes the
    per-edge decision path explicit and testable via process_edge().
    """

    def __init__(self, config: Optional[dict] = None):
        super().__init__(config=config)
        self.poly_validator = PolyValidator()
        # Prefer singleton persistence tracker so state survives across instances.
        try:
            self.persistence_tracker = get_persistence_tracker()
        except Exception:
            pass

    async def process_edge(
        self,
        *,
        game: dict,
        markets: list,
        poly_prices: Dict[str, float],
        sport: str,
    ) -> ProcessedEdge:
        """Run the full 8-step flow for a single (game, market) pair."""

        rec = game
        sport = str(sport or "").lower()
        market_id = str(rec.get("kalshi_market_id") or "")
        game_id = str(rec.get("game_id") or rec.get("id") or "")

        home = rec.get("home_team") or "HOME"
        away = rec.get("away_team") or "AWAY"
        matchup = f"{away} vs {home}"

        # Pull market microstructure early (needed by MarketFilter first)
        ask = rec.get("kalshi_home_yes_ask")
        bid = rec.get("kalshi_home_yes_bid")
        volume = float(rec.get("kalshi_volume") or 0.0)
        if ask is None or bid is None:
            return ProcessedEdge(
                game_id=game_id,
                sport=sport,
                matchup=matchup,
                direction="N/A",
                model_prob=0.0,
                kalshi_price=0.0,
                edge_pct=0.0,
                calibration_score=0.0,
                calibration_reliable=False,
                confidence_score=0,
                confidence_tier="SKIP",
                confidence_reasoning="missing_market_prices",
                poly_price=None,
                poly_agreement="NO_DATA",
                poly_adjustment=1.0,
                persistence_status="N/A",
                persistence_age_seconds=0.0,
                modelability_score=0,
                modelability_tier="LOW",
                bet_amount=0.0,
                contracts=0,
                sizing_state="N/A",
                should_alert=False,
                block_reason="missing_market_prices",
            )

        ask = float(ask)
        bid = float(bid)

        # 1) Market Filter (Sprint 28)
        mkt_title = ""
        for mm in markets or []:
            if str(mm.get("market_id") or "") == market_id:
                mkt_title = str(mm.get("title") or "")
                break
        spread = max(0.0, ask - bid)
        mf_res = None
        try:
            mf_res = self.market_filter.check_market(
                {
                    "market_id": market_id,
                    "sport": sport,
                    "title": mkt_title,
                    "volume": volume,
                    "yes_bid": bid,
                    "yes_ask": ask,
                }
            )
            if not mf_res.should_trade:
                return ProcessedEdge(
                    game_id=game_id,
                    sport=sport,
                    matchup=matchup,
                    direction="N/A",
                    model_prob=0.0,
                    kalshi_price=float(ask),
                    edge_pct=0.0,
                    calibration_score=0.0,
                    calibration_reliable=False,
                    confidence_score=0,
                    confidence_tier="SKIP",
                    confidence_reasoning=f"market_filter:{mf_res.tier.value}:{mf_res.score}",
                    poly_price=None,
                    poly_agreement="NO_DATA",
                    poly_adjustment=1.0,
                    persistence_status="N/A",
                    persistence_age_seconds=0.0,
                    modelability_score=int(mf_res.score),
                    modelability_tier=str(mf_res.tier.value),
                    bet_amount=0.0,
                    contracts=0,
                    sizing_state="N/A",
                    should_alert=False,
                    block_reason="market_filter",
                )
        except Exception:
            # fail-open (as in legacy)
            pass

        # 2) Calculate model probability
        # Keep the existing per-sport logic. (Context fusion is best-effort.)
        model_prob: Optional[float] = None
        display_state = ""
        gs: Dict[str, Any] = {
            "home_score": rec.get("home_score", 0),
            "away_score": rec.get("away_score", 0),
            "possession": rec.get("possession"),
            "minute": rec.get("minute", 0),
        }

        context = None
        try:
            context = await self.context_builder.build(
                {
                    "home_team_id": rec.get("home_team_id") or "",
                    "away_team_id": rec.get("away_team_id") or "",
                    "home_team": home,
                    "away_team": away,
                    "game_date": rec.get("game_date") or rec.get("date") or None,
                },
                sport=sport,
                asof_ts=None,
            )
        except Exception:
            context = None

        if sport == "nba":
            quarter = rec.get("quarter") or "Q1"
            clock = rec.get("time_remaining") or "12:00"
            seconds_remaining = parse_game_clock(str(quarter), str(clock))
            gs["seconds_remaining"] = seconds_remaining
            score_diff = int(gs["home_score"]) - int(gs["away_score"])
            has_possession = (rec.get("possession") == home) if rec.get("possession") else False
            base_p = float(
                nba_win_probability(
                    score_diff=score_diff,
                    seconds_remaining=int(seconds_remaining),
                    home=True,
                    has_possession=bool(has_possession),
                )
            )
            if context is not None:
                p_start = float(nba_win_probability(score_diff=0, seconds_remaining=2880, home=True, has_possession=False))
                fused = PriorFusedModel(base_probability=lambda _gs, p=base_p: p, sport="nba", p_state_start=p_start)
                model_prob, sigma_ctx = fused.probability(gs, context)
                gs["sigma_ctx"] = sigma_ctx
            else:
                model_prob = base_p
            display_state = f"{quarter} | {clock} | {away} {gs['away_score']} - {home} {gs['home_score']}"

        elif sport == "nfl":
            quarter = rec.get("quarter") or "Q1"
            clock = rec.get("time_remaining") or "15:00"
            seconds_remaining = parse_nfl_game_clock(str(quarter), str(clock))
            gs["seconds_remaining"] = seconds_remaining
            score_diff = int(gs["home_score"]) - int(gs["away_score"])
            base_p = float(nfl_win_probability(score_diff=score_diff, seconds_remaining=int(seconds_remaining), home=True))
            if context is not None:
                p_start = float(nfl_win_probability(score_diff=0, seconds_remaining=3600, home=True))
                fused = PriorFusedModel(base_probability=lambda _gs, p=base_p: p, sport="nfl", p_state_start=p_start)
                model_prob, sigma_ctx = fused.probability(gs, context)
                gs["sigma_ctx"] = sigma_ctx
            else:
                model_prob = base_p
            display_state = f"{quarter} | {clock} | {away} {gs['away_score']} - {home} {gs['home_score']}"

        elif sport == "soccer":
            minute = int(rec.get("minute", 0) or 0)
            gs["minute"] = minute
            model_probs_3way = soccer_match_probability(
                home_xg=float(rec.get("home_xg", 1.4) or 1.4),
                away_xg=float(rec.get("away_xg", 1.1) or 1.1),
                minutes_played=minute,
                home_score=int(gs["home_score"]),
                away_score=int(gs["away_score"]),
                home_red_cards=int(rec.get("home_red_cards", 0) or 0),
                away_red_cards=int(rec.get("away_red_cards", 0) or 0),
            )
            model_prob = float(model_probs_3way.get("home_win", 0.0) or 0.0)
            display_state = f"{minute}' | {away} {gs['away_score']} - {home} {gs['home_score']}"

        else:
            # Keep V2 tests focused on NBA/NFL/Soccer.
            model_prob = None

        if model_prob is None:
            return ProcessedEdge(
                game_id=game_id,
                sport=sport,
                matchup=matchup,
                direction="N/A",
                model_prob=0.0,
                kalshi_price=float(ask),
                edge_pct=0.0,
                calibration_score=0.0,
                calibration_reliable=False,
                confidence_score=0,
                confidence_tier="SKIP",
                confidence_reasoning="unsupported_sport",
                poly_price=None,
                poly_agreement="NO_DATA",
                poly_adjustment=1.0,
                persistence_status="N/A",
                persistence_age_seconds=0.0,
                modelability_score=int(getattr(mf_res, "score", 0) or 0),
                modelability_tier=str(getattr(getattr(mf_res, "tier", None), "value", "LOW")),
                bet_amount=0.0,
                contracts=0,
                sizing_state="N/A",
                should_alert=False,
                block_reason="unsupported_sport",
            )

        # 3) Edge + side mapping
        edge_result = calculate_edge(float(model_prob), ask, bid)
        action = str(edge_result.get("action"))
        edge_pct = float(edge_result.get("edge_pct") or 0.0)

        side = "YES"
        direction = "HOME"
        p_for_conf = float(model_prob)
        p_market = float(ask)
        price_ask = float(ask)
        price_bid = float(bid)

        if action == "BUY_NO":
            side = "NO"
            direction = "AWAY"
            p_for_conf = 1.0 - float(model_prob)
            price_ask = 1.0 - float(bid)
            price_bid = 1.0 - float(ask)
            p_market = float(price_ask)

        if action == "NO_TRADE":
            return ProcessedEdge(
                game_id=game_id,
                sport=sport,
                matchup=matchup,
                direction=direction,
                model_prob=float(p_for_conf),
                kalshi_price=float(p_market),
                edge_pct=float(edge_pct),
                calibration_score=0.0,
                calibration_reliable=False,
                confidence_score=0,
                confidence_tier="SKIP",
                confidence_reasoning="no_trade",
                poly_price=None,
                poly_agreement="NO_DATA",
                poly_adjustment=1.0,
                persistence_status="N/A",
                persistence_age_seconds=0.0,
                modelability_score=int(getattr(mf_res, "score", 0) or 0),
                modelability_tier=str(getattr(getattr(mf_res, "tier", None), "value", "LOW")),
                bet_amount=0.0,
                contracts=0,
                sizing_state="N/A",
                should_alert=False,
                block_reason="no_trade",
            )

        # 4) Poly validation (Sprint 26)
        poly_prob = poly_prices.get(market_id)
        poly_val = self.poly_validator.validate(p_model=float(p_for_conf), p_market=float(p_market), poly_prob=poly_prob)

        # 5) Calibration lookup (Sprint 23)
        cal_ctx = get_game_context(
            sport=sport,
            game_state=display_state,
            edge_pct=float(edge_pct),
            entry_price=float(price_ask),
            tracker=self.calibration_tracker,
        )
        cal_stats = None
        try:
            cal_stats = self.calibration_tracker.get_context_stats(cal_ctx)
        except Exception:
            cal_stats = None
        cal_mult = 1.0
        try:
            cal_mult = float(self.calibration_tracker.get_calibration_multiplier(cal_ctx))
        except Exception:
            cal_mult = 1.0
        cal_reliable = bool(cal_stats and int(cal_stats.get("n", 0) or 0) >= int(self.calibration_tracker.min_samples_full))

        # 6) Confidence grading (Sprint 24)
        bucket = make_bucket(sport, gs)
        grade = self.confidence_grader.grade(
            sport=sport,
            edge_pct=float(edge_pct),
            p_model=float(p_for_conf),
            p_market=float(p_market),
            ask=float(price_ask),
            bid=float(price_bid),
            volume=float(volume),
            seconds_to_close=float(rec.get("seconds_to_close") or 3600),
            poly_prob=poly_prob,
            calibration_context_key=cal_ctx,
        )

        # 7) Persistence (Sprint 27)
        persistence_status = "N/A"
        persistence_age = 0.0
        status = self.persistence_tracker.record_edge(
            game_id=str(game_id),
            sport=str(sport),
            edge_pct=float(edge_pct),
            price=float(p_market),
        )
        persistence_status = status.value if hasattr(status, "value") else str(status)
        try:
            rec_p = self.persistence_tracker.get_record(game_id=str(game_id), sport=str(sport))
            if rec_p is not None:
                persistence_age = float((rec_p.last_seen - rec_p.first_seen).total_seconds())
        except Exception:
            pass

        # 8) Dynamic sizing + alert decision (Sprint 25)
        try:
            self.sizer.set_bankroll(float(self.bankroll_tracker.state.bankroll))
        except Exception:
            pass

        # Use legacy diagnostics to compute entry_net (fees/slippage) for sizing.
        conf_diag = calculate_confidence(
            p_model=float(p_for_conf),
            price_ask=float(price_ask),
            price_bid=float(price_bid),
            contracts=100,
            bucket=bucket,
            stats_store=self.stats_store,
            count=0.0,
            poly_prob=poly_prob,
            volume=max(100.0, volume),
            seconds_to_close=float(rec.get("seconds_to_close") or 3600),
            maker=False,
            slippage=0.0,
            regime_score=float(self.regime_tracker.get_combined_score(sport=sport, bucket=bucket)),
            calibration_multiplier=1.0,
        )

        bet = self.sizer.size_bet(
            p_model=float(p_for_conf),
            p_market=float(conf_diag["entry_net"]),
            confidence=float(grade.score),
            bankroll=float(self.bankroll_tracker.state.bankroll),
            sport=sport,
            game_id=str(game_id),
        )

        block_reason: Optional[str] = None
        should_alert = True

        if float(edge_pct) < float(self.base_edge_threshold * 100.0):
            should_alert = False
            block_reason = "edge_below_threshold"
        if int(grade.score) < int(self.min_confidence):
            should_alert = False
            block_reason = "confidence_below_min"
        if int(getattr(bet, "contracts", 0) or 0) <= 0 and not bool(getattr(self, "alert_when_sizer_zero", False)):
            should_alert = False
            block_reason = "sizer_zero_contracts"
        if str(persistence_status) != "APPROVED":
            should_alert = False
            block_reason = "persistence_not_approved"

        # Cooldown gate
        if should_alert and not should_send_alert(market_id or matchup, action, cooldown_seconds=self.cooldown_seconds):
            should_alert = False
            block_reason = "cooldown"

        modelability_score = int(getattr(mf_res, "score", 0) or 0)
        modelability_tier = str(getattr(getattr(mf_res, "tier", None), "value", "UNKNOWN"))

        return ProcessedEdge(
            game_id=str(game_id),
            sport=str(sport),
            matchup=str(matchup),
            direction=str(direction),
            model_prob=float(p_for_conf),
            kalshi_price=float(p_market),
            edge_pct=float(edge_pct),
            calibration_score=float(cal_mult),
            calibration_reliable=bool(cal_reliable),
            confidence_score=int(grade.score),
            confidence_tier=str(grade.tier.value),
            confidence_reasoning=";".join(list(getattr(grade, "notes", ()) or ())),
            poly_price=poly_prob,
            poly_agreement=str(poly_val.agreement_level.value),
            poly_adjustment=float(poly_val.blended_adjustment),
            persistence_status=str(persistence_status),
            persistence_age_seconds=float(persistence_age),
            modelability_score=modelability_score,
            modelability_tier=modelability_tier,
            bet_amount=float(getattr(bet, "stake", 0.0) or 0.0),
            contracts=int(getattr(bet, "contracts", 0) or 0),
            sizing_state=str(getattr(getattr(bet, "state", None), "value", getattr(bet, "state", "N/A"))),
            should_alert=bool(should_alert),
            block_reason=block_reason,
        )

# Backward compatible export: the app still imports UnifiedPipeline.
UnifiedPipeline = UnifiedPipelineV2


def smoke_test_pipeline() -> bool:
    """Sprint 29 smoke test: imports + basic component wiring."""

    ok = True
    try:
        _ = CalibrationTracker()
        _ = ConfidenceGrader(calibration_tracker=_)
        _ = DynamicSizer()
        _ = PolyValidator()
        _ = EdgePersistenceTracker()
        _ = get_persistence_tracker()
        _ = MarketFilter()
    except Exception as e:
        print(f"✗ FAIL: component imports/wiring: {e}")
        return False

    try:
        mf = MarketFilter(history_path=os.path.join("data", "_smoke_market_filter.json"))
        res = mf.check_market({"market_id": "X", "sport": "nba", "title": "Winner", "volume": 1000, "yes_bid": 0.49, "yes_ask": 0.51})
        ok &= bool(res is not None)
    except Exception as e:
        print(f"✗ FAIL: MarketFilter: {e}")
        ok = False

    try:
        pv = PolyValidator(history_path=os.path.join("data", "_smoke_poly.json"))
        vr = pv.validate(p_model=0.62, p_market=0.54, poly_prob=0.60)
        ok &= float(vr.blended_adjustment) > 0
    except Exception as e:
        print(f"✗ FAIL: PolyValidator: {e}")
        ok = False

    try:
        tr = CalibrationTracker(history_path=os.path.join("data", "_smoke_cal.json"))
        ctx = tr.extract_context(sport="nba", game_state="Q4 | 01:23 | A 80 - B 81", edge_pct=8.0, entry_price=0.55)
        _ = tr.get_calibration_multiplier(ctx)
        ok &= bool(ctx)
    except Exception as e:
        print(f"✗ FAIL: CalibrationTracker: {e}")
        ok = False

    try:
        ep = EdgePersistenceTracker()
        st = ep.record_edge(game_id="g", sport="nba", edge_pct=9.0, price=0.55)
        ok &= st.value in {"TRACKING", "APPROVED", "DISCARDED"}
    except Exception as e:
        print(f"✗ FAIL: EdgePersistenceTracker: {e}")
        ok = False

    try:
        from dynamic_sizer import SizingConfig

        sz = DynamicSizer(config=SizingConfig(state_path=os.path.join("data", "_smoke_sizer.json")))
        _ = sz.size_bet(p_model=0.62, p_market=0.54, confidence=75, bankroll=1000, sport="nba", game_id="g")
        ok &= True
    except Exception as e:
        print(f"✗ FAIL: DynamicSizer: {e}")
        ok = False

    print("✓ PASS: smoke_test_pipeline" if ok else "✗ FAIL: smoke_test_pipeline")
    return bool(ok)
