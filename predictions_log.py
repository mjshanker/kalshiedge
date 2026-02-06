"""Prediction logging system - records all edge calculations."""

import json
import logging
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent / "data"
PREDICTIONS_FILE = DATA_DIR / "predictions.json"
BACKUPS_DIR = DATA_DIR / "backups"


def ensure_data_dirs():
    """Create data directories if they don't exist."""
    DATA_DIR.mkdir(exist_ok=True)
    BACKUPS_DIR.mkdir(exist_ok=True)


def load_predictions() -> list[dict]:
    """Load all predictions from file."""
    ensure_data_dirs()
    if not PREDICTIONS_FILE.exists():
        return []
    
    try:
        with open(PREDICTIONS_FILE, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        logger.error(f"Failed to load predictions: {e}")
        return []


def save_predictions(predictions: list[dict]):
    """Save predictions to file."""
    ensure_data_dirs()
    
    # Write to temp file first, then rename (atomic)
    tmp_path = PREDICTIONS_FILE.with_suffix(".tmp")
    with open(tmp_path, "w") as f:
        json.dump(predictions, f, indent=2)
    tmp_path.rename(PREDICTIONS_FILE)


def backup_predictions():
    """Create dated backup of predictions."""
    ensure_data_dirs()
    if not PREDICTIONS_FILE.exists():
        return
    
    date_str = datetime.now().strftime("%Y-%m-%d")
    backup_path = BACKUPS_DIR / f"predictions_{date_str}.json"
    
    # Only backup once per day
    if backup_path.exists():
        return
    
    import shutil
    shutil.copy(PREDICTIONS_FILE, backup_path)
    logger.info(f"Backed up predictions to {backup_path}")


def log_prediction(
    sport: str,
    game_id: str,
    matchup: str,
    game_state: str,
    model_prob: float,
    kalshi_ask: float,
    kalshi_bid: float,
    edge_pct: float,
    action: str,
    recommended_side: str,
    alert_sent: bool,
    market_id: Optional[str] = None,
    coeff_version_id: Optional[str] = None,
    # --- Sprint 21 enrichment fields (optional) ---
    bucket: Optional[str] = None,
    confidence: Optional[int] = None,
    contracts: Optional[int] = None,
    stake: Optional[float] = None,
    fraction: Optional[float] = None,
    regime_score: Optional[float] = None,
    poly_prob: Optional[float] = None,
    poly_agreement: Optional[str] = None,
    expected_value: Optional[float] = None,
    edge: Optional[float] = None,
    entry_price: Optional[float] = None,
    entry_net: Optional[float] = None,
    sigma_eff: Optional[float] = None,
    threshold: Optional[float] = None,
    meta: Optional[dict] = None,
) -> dict:
    """Log a prediction/decision to the persistent store.

    Backwards compatible: older callers can omit new fields.

    Returns the prediction dict that was logged.
    """
    prediction = {
        "id": str(uuid.uuid4()),
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "sport": sport.lower(),
        "game_id": str(game_id),
        "matchup": matchup,
        "game_state": game_state,
        "model_prob": round(model_prob, 4),
        "kalshi_ask": round(kalshi_ask, 4),
        "kalshi_bid": round(kalshi_bid, 4),
        "edge_pct": round(edge_pct, 2),
        "action": action,
        "recommended_side": recommended_side,
        "market_id": market_id,
        "coeff_version_id": coeff_version_id,
        "alert_sent": alert_sent,
        # --- enrichment ---
        "bucket": bucket,
        "confidence": int(confidence) if confidence is not None else None,
        "contracts": int(contracts) if contracts is not None else None,
        "stake": float(stake) if stake is not None else None,
        "fraction": float(fraction) if fraction is not None else None,
        "regime_score": float(regime_score) if regime_score is not None else None,
        "poly_prob": float(poly_prob) if poly_prob is not None else None,
        "poly_agreement": poly_agreement,
        "expected_value": float(expected_value) if expected_value is not None else None,
        "edge": float(edge) if edge is not None else None,
        "entry_price": float(entry_price) if entry_price is not None else None,
        "entry_net": float(entry_net) if entry_net is not None else None,
        "sigma_eff": float(sigma_eff) if sigma_eff is not None else None,
        "threshold": float(threshold) if threshold is not None else None,
        "meta": meta or {},
        # Outcome fields (filled in later)
        "outcome": None,  # True = home won, False = away won
        "winner": None,
        "correct": None,
        "settled": False,
        "final_score": None,
    }
    
    predictions = load_predictions()
    predictions.append(prediction)
    save_predictions(predictions)
    
    logger.debug(f"Logged prediction: {matchup} | Edge: {edge_pct:.1f}%")
    
    return prediction


def load_unsettled_predictions() -> list[dict]:
    """Load predictions that haven't been settled yet."""
    predictions = load_predictions()
    return [p for p in predictions if not p.get("settled", False)]


def load_predictions_for_date(date_str: str) -> list[dict]:
    """Load predictions for a specific date (YYYY-MM-DD)."""
    predictions = load_predictions()
    return [
        p for p in predictions
        if p.get("timestamp", "").startswith(date_str)
    ]


def load_predictions_in_range(start_date: datetime, end_date: datetime) -> list[dict]:
    """Load predictions within a date range."""
    predictions = load_predictions()
    
    results = []
    for p in predictions:
        try:
            ts = datetime.fromisoformat(p.get("timestamp", "").replace("Z", "+00:00"))
            if start_date <= ts <= end_date:
                results.append(p)
        except (ValueError, TypeError):
            continue
    
    return results


def update_prediction(pred_id: str, updates: dict) -> bool:
    """Update a prediction by ID."""
    predictions = load_predictions()
    
    for i, p in enumerate(predictions):
        if p.get("id") == pred_id:
            predictions[i].update(updates)
            save_predictions(predictions)
            return True
    
    return False


def get_prediction_stats() -> dict:
    """Get quick stats about predictions."""
    predictions = load_predictions()
    settled = [p for p in predictions if p.get("settled")]
    alerts = [p for p in predictions if p.get("alert_sent")]
    
    return {
        "total": len(predictions),
        "settled": len(settled),
        "unsettled": len(predictions) - len(settled),
        "alerts_sent": len(alerts),
        "correct": sum(1 for p in settled if p.get("correct")),
        "incorrect": sum(1 for p in settled if p.get("correct") is False),
    }
