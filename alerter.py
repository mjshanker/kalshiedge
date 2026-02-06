"""Telegram alerting for Kalshi edge detection.

Sprint 30:
- Introduce TelegramAlerter with dual routing:
  - Always send to Kalshi topic thread
  - High priority (edge>=15% AND confidence>=70) also sends to DM with 🚨 prefix
- Centralize cooldown handling
- Use AlertFormatter for message formatting (Telegram HTML)

Legacy helpers remain for compatibility with older tests.
"""

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

import aiohttp

from alert_formatter import AlertData, AlertFormatter


# Track sent alerts to avoid duplicates
ALERT_HISTORY_FILE = Path("/home/claude/kalshi-edge/state/alert_history.json")

# Telegram routing config (Sprint 30)
KALSHI_GROUP_CHAT_ID = "-1003823970753"  # "Michael and OpenClaw" group
KALSHI_TOPIC_THREAD_ID = 2  # Kalshi topic
HIGH_PRIORITY_EDGE_THRESHOLD = 0.15  # 15% edge (fraction)
HIGH_PRIORITY_MIN_CONFIDENCE = 70  # 0..100


def format_alert_message(
    sport: str,
    matchup: str,
    model_prob: float,
    market_price: float,
    edge_pct: float,
    action: str,
    contracts: int,
    dollars: float,
    game_state: str,
    ev_pct: float = 0,
    team_to_bet: str = None,
    confidence: int | None = None,
    confidence_tier: str | None = None,
    confidence_factors: dict | None = None,
) -> str:
    """Legacy Markdown formatter (kept for older scripts)."""
    emoji = "🏀" if sport.upper() == "NBA" else "🏈"

    if team_to_bet:
        bet_action = f"**BET: {team_to_bet.upper()} TO WIN** @ ${market_price:.2f}"
    else:
        bet_action = f"{action} @ ${market_price:.2f}"

    tier_emoji = {
        "TIER_1": "🟢",
        "TIER_2": "🟡",
        "TIER_3": "🟠",
        "SKIP": "⚫",
    }.get(str(confidence_tier or ""), "")

    conf_line = ""
    if confidence is not None:
        conf_line = f"\nConfidence: **{int(confidence)}/100** {tier_emoji}"

    breakdown_line = ""
    if isinstance(confidence_factors, dict) and confidence_factors:
        try:
            breakdown_line = (
                "\n"
                + "Breakdown: "
                f"edge {float(confidence_factors.get('edge_magnitude', 0.0)):.1f}/25, "
                f"cal {float(confidence_factors.get('calibration', 0.0)):.1f}/25, "
                f"poly {float(confidence_factors.get('poly_validation', 0.0)):.1f}/20, "
                f"mkt {float(confidence_factors.get('market_quality', 0.0)):.1f}/15, "
                f"time {float(confidence_factors.get('timing', 0.0)):.1f}/15"
            )
        except Exception:
            breakdown_line = ""

    message = f"""{emoji} **{sport.upper()} EDGE DETECTED**

**{matchup}**
{game_state}

Model: {model_prob*100:.1f}% | Market: {market_price*100:.1f}%
**Edge: +{edge_pct:.1f}%**{conf_line}{breakdown_line}

{bet_action}
Size: {contracts} contracts (${dollars:.2f})
EV: +{ev_pct:.1f}% per dollar

_Kalshi Edge Bot_"""

    return message


def format_econ_alert(signal) -> str:
    """Legacy econ formatter (Markdown)."""

    try:
        release = getattr(signal, "release", "ECON")
        title = getattr(signal, "title", "")
        p = float(getattr(signal, "model_prob", 0.0) or 0.0)
        ask = float(getattr(signal, "market_yes_ask", 0.0) or 0.0)
        bid = float(getattr(signal, "market_yes_bid", 0.0) or 0.0)
        edge = float(getattr(signal, "edge", 0.0) or 0.0)
        action = getattr(signal, "action", "NO_TRADE")
        ticker = getattr(signal, "ticker", "")
        threshold = getattr(signal, "threshold", None)
        estimate = getattr(signal, "estimate", None)

        header = f"📈 **ECON EDGE** | {release}"
        if title:
            header += f"\n**{title}**"

        est_line = ""
        if estimate is not None:
            est_line += f"\nModel estimate: {estimate}"
        if threshold is not None:
            est_line += f" | Threshold: {threshold}"

        market_line = f"\nMarket YES: ask {ask*100:.0f}% | bid {bid*100:.0f}%"
        model_line = f"\nModel YES: {p*100:.1f}%"
        edge_line = f"\n**Edge: {edge*100:+.1f}%** | Action: **{action}**"
        ticker_line = f"\nTicker: `{ticker}`" if ticker else ""

        return header + est_line + model_line + market_line + edge_line + ticker_line + "\n\n_Kalshi Edge Bot_"

    except Exception:
        return f"📈 **ECON EDGE**\n{signal}"


def should_send_alert(
    market_id: str,
    action: str,
    cooldown_seconds: int = 300,
) -> bool:
    """Cooldown gate to avoid duplicate alerts."""

    ALERT_HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)

    history = {}
    if ALERT_HISTORY_FILE.exists():
        try:
            history = json.loads(ALERT_HISTORY_FILE.read_text())
        except (json.JSONDecodeError, IOError):
            history = {}

    key = f"{market_id}:{action}"
    now = datetime.utcnow().timestamp()

    if key in history:
        last_sent = history[key]
        if now - last_sent < cooldown_seconds:
            return False

    history[key] = now

    cutoff = now - 3600
    history = {k: v for k, v in history.items() if v > cutoff}

    try:
        ALERT_HISTORY_FILE.write_text(json.dumps(history, indent=2))
    except IOError:
        pass

    return True


class TelegramAlerter:
    """Telegram sender with Sprint 30 routing rules.

    Sprint 32:
    - Adds send_arbitrage_alert() which always routes to DM (time sensitive).
    """

    def __init__(
        self,
        *,
        bot_token: Optional[str] = None,
        dm_chat_id: Optional[str] = None,
        cooldown_seconds: int = 300,
        formatter: Optional[AlertFormatter] = None,
    ):
        self.bot_token = bot_token or os.environ.get("TELEGRAM_BOT_TOKEN")
        self.dm_chat_id = dm_chat_id or os.environ.get("TELEGRAM_CHAT_ID")
        self.cooldown_seconds = int(cooldown_seconds)
        self.formatter = formatter or AlertFormatter()

    def _is_configured(self) -> bool:
        return bool(self.bot_token)

    async def _send_message(self, *, chat_id: str, thread_id: Optional[int], text: str, parse_mode: str = "HTML") -> None:
        """Send a Telegram message.

        If USE_CLAWDBOT_RELAY=1 is set, we DO NOT call the Telegram Bot API.
        Instead we append messages to a JSONL spool file that Clawdbot relays to Michael.
        This avoids Telegram client quirks (bot chats hidden/muted) and centralizes delivery.
        """

        use_relay = str(os.environ.get("USE_CLAWDBOT_RELAY", "")).strip().lower() in {"1", "true", "yes"}
        if use_relay:
            # Relay delivery does NOT apply Telegram parse modes.
            # Ensure the payload is readable by converting common Telegram-HTML to plain text.
            try:
                s = str(text)

                # Convert links: <a href="URL">LABEL</a> -> LABEL (URL)
                def _link_repl(m):
                    url = m.group(1)
                    label = m.group(2)
                    label = re.sub(r"<[^>]+>", "", label or "").strip()  # strip nested tags
                    if label and label != url:
                        return f"{label} ({url})"
                    return url

                s = re.sub(r"<a\s+href=\"([^\"]+)\"\s*>\s*(.*?)\s*</a>", _link_repl, s, flags=re.IGNORECASE | re.DOTALL)

                # Strip remaining tags (bold/italic/code/etc)
                s = re.sub(r"</?\w+[^>]*>", "", s)

                # Unescape a couple of common entities
                s = s.replace("&lt;", "<").replace("&gt;", ">")

                # Collapse excessive whitespace
                s = re.sub(r"\n{3,}", "\n\n", s).strip()

                spool = Path("/home/claude/kalshi-edge/state/outgoing_alerts.jsonl")
                spool.parent.mkdir(parents=True, exist_ok=True)
                rec = {
                    "ts": datetime.utcnow().isoformat() + "Z",
                    "chat_id": str(chat_id),
                    "thread_id": int(thread_id) if thread_id is not None else None,
                    "parse_mode": "TEXT",
                    "text": s,
                }
                with spool.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            except Exception:
                # last resort
                print(text)
            return

        if not self._is_configured():
            print(text)
            return

        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload = {
            "chat_id": chat_id,
            "text": text,
            "parse_mode": parse_mode,
            "disable_web_page_preview": True,
        }
        if thread_id is not None:
            payload["message_thread_id"] = int(thread_id)

        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    raise RuntimeError(f"telegram send failed: {resp.status} {body}")

    async def send_alert(self, a: AlertData, *, mode: str = "standard") -> None:
        """Format + send according to routing rules.

        NOTE: Cooldown is handled by unified_pipeline.py BEFORE calling send_alert().
        Do NOT add another should_send_alert() call here — it would double-gate and block all alerts.
        """

        if mode == "compact":
            msg = self.formatter.format_compact_alert(a)
        elif mode == "explain":
            msg = self.formatter.format_explain_alert(a)
        elif mode == "paused":
            msg = self.formatter.format_paused_alert(a)
        elif mode == "tracking":
            msg = self.formatter.format_tracking_alert(a)
        else:
            msg = self.formatter.format_standard_alert(a)

        # Always send to Kalshi topic in group
        await self._send_message(chat_id=KALSHI_GROUP_CHAT_ID, thread_id=KALSHI_TOPIC_THREAD_ID, text=msg)

        # Sprint 33 (per Michael): also DM every alert (so he doesn't have to live in Topics).
        if self.dm_chat_id:
            await self._send_message(chat_id=str(self.dm_chat_id), thread_id=None, text=msg)

        # High priority DM (extra 🚨 prefix)
        edge_frac = float(a.edge_pct or 0.0) / 100.0
        conf = float(a.confidence or 0.0)
        if self.dm_chat_id and edge_frac >= float(HIGH_PRIORITY_EDGE_THRESHOLD) and conf >= float(HIGH_PRIORITY_MIN_CONFIDENCE):
            await self._send_message(chat_id=str(self.dm_chat_id), thread_id=None, text=f"🚨 <b>HIGH PRIORITY</b>\n\n{msg}")

    # -------------------------
    # Sprint 32: arbitrage alerts
    # -------------------------

    def _format_arbitrage_alert(self, opp) -> str:
        """Return a Telegram-HTML formatted arbitrage alert."""

        # Prices in dollars for display
        k_price = opp.kalshi_yes if opp.kalshi_side == "YES" else opp.kalshi_no
        p_price = opp.poly_yes if opp.poly_side == "YES" else opp.poly_no

        title = str(getattr(opp, "title", "") or "Arbitrage")

        # Use plain unicode lines; Telegram HTML supports them fine.
        msg = (
            "💰 <b>ARBITRAGE OPPORTUNITY</b>\n\n"
            f"{title}\n"
            "═══════════════════════════════\n"
            "<b>EXECUTION:</b>\n"
            f"KALSHI: Buy {opp.kalshi_side} @ ${k_price:.2f}\n"
            f"POLY:   Buy {opp.poly_side}  @ ${p_price:.2f}\n\n"
            "<b>PROFIT:</b>\n"
            f"├─ Divergence: {opp.divergence_pct*100:.1f}%\n"
            f"├─ Gross: {opp.gross_profit_pct*100:.1f}%\n"
            f"├─ Fees: -{opp.fees_pct*100:.1f}%\n"
            f"└─ Net: {opp.net_profit_pct*100:.1f}%\n\n"
            "<b>SIZING:</b>\n"
            f"├─ Max Size: ${opp.max_size_usd:,.0f}\n"
            f"├─ Expected Profit: ${opp.expected_profit_usd:,.0f}\n"
            f"└─ Liquidity: K={opp.kalshi_liquidity_usd:,.0f} / P={opp.poly_liquidity_usd:,.0f}\n\n"
            "⏰ <b>ACT FAST</b> — Arb windows close quickly\n\n"
        )

        if getattr(opp, "kalshi_url", None):
            msg += f"🔗 <a href=\"{opp.kalshi_url}\">KALSHI</a>\n"
        if getattr(opp, "polymarket_url", None):
            msg += f"🔗 <a href=\"{opp.polymarket_url}\">POLYMARKET</a>\n"

        return msg

    async def send_arbitrage_alert(self, opp, *, dry_run: bool = False) -> None:
        """Send an arbitrage alert.

        Routing rule (per Sprint 32 spec): always DM (time sensitive).
        """

        msg = self._format_arbitrage_alert(opp)
        if dry_run or not self._is_configured() or not self.dm_chat_id:
            print(msg)
            return

        await self._send_message(chat_id=str(self.dm_chat_id), thread_id=None, text=msg, parse_mode="HTML")

    # -------------------------
    # Sprint 35: Command handling
    # -------------------------

    def set_command_handler(self, handler) -> None:
        """Set the TelegramCommandHandler for processing commands."""
        self._command_handler = handler

    async def handle_incoming_message(self, text: str, chat_id: str) -> Optional[str]:
        """Handle incoming message from Telegram.
        
        If it's a command (starts with /), route to TelegramCommandHandler.
        Only processes commands from DM chat for security.
        
        Returns:
            Response message to send back, or None if not a command
        """
        # Only accept commands from DM chat
        if str(chat_id) != str(self.dm_chat_id):
            return None
        
        # Check if it's a command
        if not text or not text.startswith('/'):
            return None
        
        # Route to command handler if available
        handler = getattr(self, '_command_handler', None)
        if handler is None:
            return "⚠️ Command handler not configured"
        
        try:
            result = await handler.handle_command(text)
            return result.message
        except Exception as e:
            return f"❌ Command error: {e}"

    async def send_message(self, chat_id: str, text: str, parse_mode: str = "HTML") -> None:
        """Public method to send a message to any chat."""
        await self._send_message(chat_id=chat_id, thread_id=None, text=text, parse_mode=parse_mode)


def print_alert(
    sport: str,
    matchup: str,
    model_prob: float,
    market_price: float,
    edge_pct: float,
    action: str,
    contracts: int,
    dollars: float,
    game_state: str,
    ev_pct: float = 0,
    team_to_bet: str = None,
) -> str:
    message = format_alert_message(
        sport=sport,
        matchup=matchup,
        model_prob=model_prob,
        market_price=market_price,
        edge_pct=edge_pct,
        action=action,
        contracts=contracts,
        dollars=dollars,
        game_state=game_state,
        ev_pct=ev_pct,
        team_to_bet=team_to_bet,
    )

    print("\n" + "=" * 50)
    print(message)
    print("=" * 50 + "\n")

    return message
