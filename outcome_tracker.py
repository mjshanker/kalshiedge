"""Outcome tracker - fetches final results and reconciles predictions."""

import asyncio
import logging
from datetime import datetime
from typing import Optional

import aiohttp

from predictions_log import (
    load_predictions,
    load_unsettled_predictions,
    save_predictions,
    update_prediction,
)
from calibration_tracker import CalibrationTracker
from poly_validator import PolyValidator

# Sprint 33: auto-calibration
try:
    from auto_calibrator import AutoCalibrator
except Exception:  # pragma: no cover
    AutoCalibrator = None  # type: ignore

logger = logging.getLogger(__name__)

# ESPN endpoints for final scores
ESPN_SCOREBOARD = {
    "nba": "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard",
    "nfl": "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard",
    "soccer": "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard",
}


class OutcomeTracker:
    """Tracks game outcomes and reconciles predictions.

    Sprint 25: can optionally close bets in DynamicSizer when outcomes settle.
    """

    def __init__(self, sizer=None, bankroll_tracker=None):
        self.timeout = aiohttp.ClientTimeout(total=10.0)
        self._game_cache = {}  # Cache results during a reconcile run
        self.calibration_tracker = CalibrationTracker()
        self.poly_validator = PolyValidator()
        self.auto_calibrator = AutoCalibrator() if AutoCalibrator is not None else None
        self.sizer = sizer
        self.bankroll_tracker = bankroll_tracker
    
    async def reconcile_outcomes(self) -> int:
        """
        Fetch final results for all unsettled predictions.
        
        Returns number of predictions settled.
        """
        unsettled = load_unsettled_predictions()
        
        if not unsettled:
            logger.info("No unsettled predictions to reconcile")
            return 0
        
        logger.info(f"Reconciling {len(unsettled)} unsettled predictions")
        
        settled_count = 0
        predictions = load_predictions()
        
        for pred in unsettled:
            sport = pred.get("sport", "nba")
            game_id = pred.get("game_id", "")
            
            result = await self.get_game_result(sport, game_id)
            
            if result and result.get("status") == "final":
                home_won = result["home_score"] > result["away_score"]
                
                # Find and update this prediction
                for i, p in enumerate(predictions):
                    if p.get("id") == pred.get("id"):
                        predictions[i]["outcome"] = home_won
                        predictions[i]["winner"] = (
                            result["home_team"] if home_won else result["away_team"]
                        )
                        predictions[i]["final_score"] = (
                            f"{result['home_score']}-{result['away_score']}"
                        )
                        
                        # Did our recommended side win?
                        action = pred.get("action", "")
                        if action == "BUY_YES":
                            predictions[i]["correct"] = home_won
                        else:  # BUY_NO means we bet on away
                            predictions[i]["correct"] = not home_won
                        
                        predictions[i]["settled"] = True
                        settled_count += 1

                        # Sprint 23: resolve calibration
                        try:
                            self.calibration_tracker.resolve_prediction(
                                prediction_id=str(pred.get("id")),
                                actual_win=bool(predictions[i].get("correct")),
                                ts=str(predictions[i].get("timestamp") or None),
                            )
                        except Exception:
                            pass

                        # Sprint 33: auto-calibration (best-effort)
                        try:
                            if self.auto_calibrator is not None:
                                meta = (pred.get("meta") or {})
                                ctx = meta.get("calibration_context")
                                # Derive p_model for the *recommended* side.
                                base_p = float(pred.get("model_prob", 0.5) or 0.5)
                                action = str(pred.get("action") or "")
                                rec_side = str(pred.get("recommended_side") or "")
                                if rec_side.upper() == "NO" or action == "BUY_NO":
                                    p_rec = 1.0 - base_p
                                else:
                                    p_rec = base_p
                                self.auto_calibrator.record_outcome(
                                    prediction_id=str(pred.get("id")),
                                    context_key=str(ctx or "unknown"),
                                    p_model=float(p_rec),
                                    actual=bool(predictions[i].get("correct")),
                                    ts=str(predictions[i].get("timestamp") or None),
                                )
                        except Exception:
                            pass

                        # Sprint 26: resolve Polymarket validation history (best-effort)
                        try:
                            self.poly_validator.resolve_validation(
                                prediction_id=str(pred.get("id")),
                                actual_correct=bool(predictions[i].get("correct")),
                                agreement_level=pred.get("poly_agreement"),
                            )
                        except Exception:
                            pass

                        # Sprint 25: close bet in sizer (if recorded)
                        try:
                            if self.sizer is not None and pred.get("id") is not None:
                                rec = self.sizer.close_bet(
                                    str(pred.get("id")),
                                    resolved_true=bool(home_won),
                                )
                                # keep legacy bankroll_tracker in sync (best-effort)
                                if rec is not None and self.bankroll_tracker is not None:
                                    self.bankroll_tracker.update_bankroll(float(self.sizer.bankroll_state.bankroll))
                        except Exception:
                            pass
                        
                        logger.info(
                            f"Settled: {pred.get('matchup')} | "
                            f"Winner: {predictions[i]['winner']} | "
                            f"Correct: {predictions[i]['correct']}"
                        )
                        break
        
        if settled_count > 0:
            save_predictions(predictions)
        
        return settled_count
    
    async def get_game_result(self, sport: str, game_id: str) -> Optional[dict]:
        """Fetch final score for a specific game from ESPN."""
        cache_key = f"{sport}:{game_id}"
        
        if cache_key in self._game_cache:
            return self._game_cache[cache_key]
        
        url = ESPN_SCOREBOARD.get(sport.lower())
        if not url:
            return None
        
        try:
            async with aiohttp.ClientSession(timeout=self.timeout) as session:
                async with session.get(url) as response:
                    if response.status != 200:
                        return None
                    
                    data = await response.json()
                    
                    for event in data.get("events", []):
                        if str(event.get("id")) == str(game_id):
                            result = self._parse_game_result(event)
                            self._game_cache[cache_key] = result
                            return result
                    
                    return None
                    
        except Exception as e:
            logger.warning(f"Failed to fetch game result: {e}")
            return None
    
    def _parse_game_result(self, event: dict) -> dict:
        """Parse ESPN event into game result."""
        status = event.get("status", {}).get("type", {}).get("state", "")
        
        if status == "post":
            status = "final"
        elif status == "in":
            status = "in_progress"
        else:
            status = "scheduled"
        
        competitions = event.get("competitions", [])
        if not competitions:
            return {"status": status}
        
        comp = competitions[0]
        competitors = comp.get("competitors", [])
        
        home_team = None
        away_team = None
        home_score = 0
        away_score = 0
        
        for c in competitors:
            team_name = c.get("team", {}).get("shortDisplayName", "")
            score = int(c.get("score", 0) or 0)
            
            if c.get("homeAway") == "home":
                home_team = team_name
                home_score = score
            else:
                away_team = team_name
                away_score = score
        
        return {
            "status": status,
            "home_team": home_team,
            "away_team": away_team,
            "home_score": home_score,
            "away_score": away_score,
            "game_id": event.get("id"),
        }
    
    async def check_all_games_final(self, date_str: str = None) -> bool:
        """Check if all games for a date are final."""
        if date_str is None:
            date_str = datetime.utcnow().strftime("%Y%m%d")
        
        for sport, base_url in ESPN_SCOREBOARD.items():
            url = f"{base_url}?dates={date_str}"
            
            try:
                async with aiohttp.ClientSession(timeout=self.timeout) as session:
                    async with session.get(url) as response:
                        if response.status != 200:
                            continue
                        
                        data = await response.json()
                        
                        for event in data.get("events", []):
                            status = event.get("status", {}).get("type", {}).get("state", "")
                            if status != "post":
                                return False
            except Exception:
                continue
        
        return True


async def reconcile_all():
    """Convenience function to reconcile all outcomes."""
    tracker = OutcomeTracker()
    return await tracker.reconcile_outcomes()
