"""Coefficient storage + versioning for self-tuning system.

CRITICAL ARCHITECTURE
- Do NOT modify base model coefficients directly.
- Keep BASE COEFFICIENTS frozen (research values).
- Learn small TUNING PARAMETERS θ that adjust them.
- Effective coefficient:
    - multiplicative: c = c0 * exp(θ)
    - additive:       c = c0 + θ
- Champion/challenger process before promoting changes.

This module implements the *versioned store* + audit trail.

Storage
- JSON files under `path` (default: data/coefficients)
  - versions/<version_id>.json
  - events/coeff_change_events.jsonl

The store is intentionally model-agnostic: it stores specs-derived base coeffs,
posterior over θ, and computed effective coeffs.
"""

from __future__ import annotations

import json
import math
import os
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Dict, List, Optional, Sequence


class TransformType(Enum):
    MULTIPLICATIVE = "mul"  # c = c0 * exp(θ)
    ADDITIVE = "add"  # c = c0 + θ


@dataclass(frozen=True)
class CoeffSpec:
    name: str
    base_value: float
    transform: TransformType
    bound: float  # max |Δθ| change per cycle
    description: str


# --- Default coefficient specs (expand with research values) ---

NBA_COEFFICIENTS: List[CoeffSpec] = [
    CoeffSpec("home_advantage", 2.5, TransformType.MULTIPLICATIVE, 0.182, "Home court points"),
    CoeffSpec("home_decay_rate", 0.02, TransformType.MULTIPLICATIVE, 0.14, "How fast home fades"),
    CoeffSpec("variance_scale", 1.0, TransformType.MULTIPLICATIVE, 0.095, "σ multiplier"),
    CoeffSpec("time_curve_exp", 0.5, TransformType.MULTIPLICATIVE, 0.095, "Time variance curve"),
    CoeffSpec("possession_value", 1.0, TransformType.MULTIPLICATIVE, 0.14, "Possession edge"),
]

NFL_COEFFICIENTS: List[CoeffSpec] = []
UFC_COEFFICIENTS: List[CoeffSpec] = []
SOCCER_COEFFICIENTS: List[CoeffSpec] = []
TENNIS_COEFFICIENTS: List[CoeffSpec] = []
CBB_COEFFICIENTS: List[CoeffSpec] = []


@dataclass
class CoeffVersion:
    version_id: str
    model_name: str
    created_at: str
    parent_version_id: Optional[str]
    status: str  # champion | challenger | archived | rolled_back
    base_coeffs: Dict[str, float]
    theta_mu: List[float]
    theta_cov: List[List[float]]
    effective_coeffs: Dict[str, float]
    bounds: Dict[str, float]
    phase: int  # 1,2,3
    created_by: str
    reason: str
    n_observations: int


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def specs_to_base_coeffs(specs: Sequence[CoeffSpec]) -> Dict[str, float]:
    return {s.name: float(s.base_value) for s in specs}


def specs_to_bounds(specs: Sequence[CoeffSpec]) -> Dict[str, float]:
    return {s.name: float(s.bound) for s in specs}


def theta_prior_cov_from_bounds(specs: Sequence[CoeffSpec]) -> List[List[float]]:
    """Initial covariance per spec: (bound/3)^2 on the diagonal."""
    n = len(specs)
    cov = [[0.0] * n for _ in range(n)]
    for i, s in enumerate(specs):
        cov[i][i] = float(s.bound) ** 2 / 9.0
    return cov


def compute_effective_coeffs_from_theta(
    specs: Sequence[CoeffSpec],
    theta: Sequence[float],
    base_coeffs: Dict[str, float],
) -> Dict[str, float]:
    if len(theta) != len(specs):
        raise ValueError("theta/specs length mismatch")

    eff: Dict[str, float] = {}
    for i, s in enumerate(specs):
        c0 = float(base_coeffs[s.name])
        th = float(theta[i])
        if s.transform == TransformType.MULTIPLICATIVE:
            eff[s.name] = c0 * math.exp(th)
        elif s.transform == TransformType.ADDITIVE:
            eff[s.name] = c0 + th
        else:
            raise ValueError(f"unknown transform {s.transform}")
    return eff


class CoeffStore:
    """Versioned coefficient store with full audit trail (JSON)."""

    def __init__(self, path: str = "data/coefficients"):
        self.path = path
        self.versions_dir = os.path.join(self.path, "versions")
        self.events_dir = os.path.join(self.path, "events")
        os.makedirs(self.versions_dir, exist_ok=True)
        os.makedirs(self.events_dir, exist_ok=True)

        self.events_path = os.path.join(self.events_dir, "coeff_change_events.jsonl")

    # ---- persistence ----

    def _version_path(self, version_id: str) -> str:
        return os.path.join(self.versions_dir, f"{version_id}.json")

    def save_version(self, version: CoeffVersion) -> None:
        with open(self._version_path(version.version_id), "w", encoding="utf-8") as f:
            json.dump(asdict(version), f, indent=2, sort_keys=True)

    def load_version(self, version_id: str) -> CoeffVersion:
        with open(self._version_path(version_id), "r", encoding="utf-8") as f:
            data = json.load(f)
        return CoeffVersion(**data)

    def list_versions(self, model_name: Optional[str] = None) -> List[CoeffVersion]:
        out: List[CoeffVersion] = []
        for fn in sorted(os.listdir(self.versions_dir)):
            if not fn.endswith(".json"):
                continue
            with open(os.path.join(self.versions_dir, fn), "r", encoding="utf-8") as f:
                data = json.load(f)
            v = CoeffVersion(**data)
            if model_name is None or v.model_name == model_name:
                out.append(v)
        out.sort(key=lambda v: v.created_at)
        return out

    def append_event(self, event: Dict) -> None:
        event = dict(event)
        event.setdefault("ts", utc_now_iso())
        with open(self.events_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, sort_keys=True) + "\n")

    # ---- queries ----

    def get_champion(self, model_name: str) -> Optional[CoeffVersion]:
        champs = [v for v in self.list_versions(model_name) if v.status == "champion"]
        return champs[-1] if champs else None

    def get_challengers(self, model_name: str) -> List[CoeffVersion]:
        return [v for v in self.list_versions(model_name) if v.status == "challenger"]

    # ---- core API from spec ----

    def create_initial_version(self, model_name: str, specs: Sequence[CoeffSpec]) -> CoeffVersion:
        base_coeffs = specs_to_base_coeffs(specs)
        bounds = specs_to_bounds(specs)

        theta_mu = [0.0] * len(specs)
        theta_cov = theta_prior_cov_from_bounds(specs)
        effective = compute_effective_coeffs_from_theta(specs, theta_mu, base_coeffs)

        v = CoeffVersion(
            version_id=str(uuid.uuid4()),
            model_name=model_name,
            created_at=utc_now_iso(),
            parent_version_id=None,
            status="champion",
            base_coeffs=base_coeffs,
            theta_mu=theta_mu,
            theta_cov=theta_cov,
            effective_coeffs=effective,
            bounds=bounds,
            phase=1,
            created_by="system",
            reason="initial",
            n_observations=0,
        )

        self.save_version(v)
        self.append_event(
            {
                "event": "create_initial_version",
                "model_name": model_name,
                "version_id": v.version_id,
                "status": v.status,
            }
        )
        return v

    def compute_effective_coeffs(self, version: CoeffVersion, specs: Sequence[CoeffSpec]) -> Dict[str, float]:
        return compute_effective_coeffs_from_theta(specs, version.theta_mu, version.base_coeffs)

    def create_challenger(
        self,
        model_name: str,
        parent: CoeffVersion,
        specs: Sequence[CoeffSpec],
        theta_mu: Sequence[float],
        theta_cov: Sequence[Sequence[float]],
        created_by: str,
        reason: str,
        n_observations: int,
        phase: int,
    ) -> CoeffVersion:
        v = CoeffVersion(
            version_id=str(uuid.uuid4()),
            model_name=model_name,
            created_at=utc_now_iso(),
            parent_version_id=parent.version_id,
            status="challenger",
            base_coeffs=dict(parent.base_coeffs),
            theta_mu=[float(x) for x in theta_mu],
            theta_cov=[[float(vv) for vv in row] for row in theta_cov],
            effective_coeffs=compute_effective_coeffs_from_theta(specs, theta_mu, parent.base_coeffs),
            bounds=dict(parent.bounds),
            phase=int(phase),
            created_by=created_by,
            reason=reason,
            n_observations=int(n_observations),
        )
        self.save_version(v)
        self.append_event(
            {
                "event": "create_challenger",
                "model_name": model_name,
                "version_id": v.version_id,
                "parent_version_id": parent.version_id,
                "phase": phase,
                "created_by": created_by,
                "reason": reason,
                "n_observations": n_observations,
            }
        )
        return v

    def promote_challenger(self, model_name: str, challenger_id: str, reason: str) -> None:
        challenger = self.load_version(challenger_id)
        if challenger.model_name != model_name:
            raise ValueError("challenger model mismatch")
        if challenger.status != "challenger":
            raise ValueError("can only promote a challenger")

        # Demote existing champion(s)
        for v in self.list_versions(model_name):
            if v.status == "champion":
                v.status = "archived"
                v.reason = f"{v.reason} | archived_by_promotion: {reason}"
                self.save_version(v)

        challenger.status = "champion"
        challenger.reason = f"{challenger.reason} | promoted: {reason}"
        self.save_version(challenger)

        self.append_event(
            {
                "event": "promote_challenger",
                "model_name": model_name,
                "challenger_id": challenger_id,
                "reason": reason,
            }
        )

    def rollback(self, model_name: str, to_version_id: str, reason: str) -> None:
        champ = self.get_champion(model_name)
        if champ is not None:
            champ.status = "rolled_back"
            champ.reason = f"{champ.reason} | rolled_back: {reason}"
            self.save_version(champ)

        target = self.load_version(to_version_id)
        if target.model_name != model_name:
            raise ValueError("rollback target model mismatch")

        # Demote existing champion(s)
        for v in self.list_versions(model_name):
            if v.status == "champion":
                v.status = "archived"
                self.save_version(v)

        target.status = "champion"
        target.reason = f"{target.reason} | promoted_by_rollback: {reason}"
        self.save_version(target)

        self.append_event(
            {
                "event": "rollback",
                "model_name": model_name,
                "to_version_id": to_version_id,
                "reason": reason,
            }
        )
