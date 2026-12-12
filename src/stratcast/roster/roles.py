"""Roster Compatibility Index (RCI): 11-dim continuous role vectors, conflict & communication fit."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from stratcast.core.clock import ensure_utc, parse_utc

ROLE_DIMENSIONS: tuple[str, ...] = (
    "primary_awp",
    "secondary_awp",
    "entry",
    "trade_rifler",
    "lurker",
    "utility_support",
    "ct_anchor",
    "ct_rotator",
    "clutch",
    "igl_primary",
    "igl_secondary",
)

# Soft language/communication clusters for communication-compatibility estimation.
# Cross-cluster international teams with verified shared matches adapt rapidly.
_LANG_CLUSTER: dict[str, str] = {
    "DK": "nordic_intl",
    "SE": "nordic_intl",
    "NO": "nordic_intl",
    "FI": "nordic_intl",
    "NL": "west_intl",
    "BE": "west_intl",
    "DE": "dach_intl",
    "AT": "dach_intl",
    "CH": "dach_intl",
    "GB": "anglo",
    "US": "anglo",
    "CA": "anglo",
    "AU": "anglo",
    "NZ": "anglo",
    "ZA": "anglo",
    "FR": "french",
    "RU": "cis",
    "UA": "cis",
    "KZ": "cis",
    "BY": "cis",
    "UZ": "cis",
    "KG": "cis",
    "BR": "portuguese",
    "PT": "portuguese",
    "AR": "spanish",
    "CL": "spanish",
    "ES": "spanish",
    "UY": "spanish",
    "MX": "spanish",
    "PL": "polish",
    "TR": "turkish",
    "MN": "mongolian",
    "CN": "chinese",
    "HK": "chinese",
    "TW": "chinese",
    "RO": "east_eu",
    "BG": "east_eu",
    "HU": "east_eu",
    "CZ": "east_eu",
    "SK": "east_eu",
    "RS": "balkan",
    "BA": "balkan",
    "HR": "balkan",
    "ME": "balkan",
    "MK": "balkan",
    "XK": "balkan",
    "EE": "baltic_intl",
    "LV": "baltic_intl",
    "LT": "baltic_intl",
    "IL": "mena_intl",
    "JO": "mena_intl",
}


@dataclass(slots=True)
class RoleVector:
    """Continuous 11-dimensional CS2 tactical role profile in [0, 1]."""

    weights: dict[str, float] = field(default_factory=dict)
    primary_label: str = "unknown"
    confidence: float = 0.0
    source: str = "unknown"

    def vec(self) -> list[float]:
        return [float(max(0.0, min(1.0, self.weights.get(k, 0.0)))) for k in ROLE_DIMENSIONS]

    def get(self, dim: str) -> float:
        val = self.weights.get(dim, 0.0)
        return 0.0 if val < 0.0 else (1.0 if val > 1.0 else float(val))

    def top_roles(self, n: int = 3) -> list[tuple[str, float]]:
        ranked = sorted(
            ((k, self.get(k)) for k in ROLE_DIMENSIONS),
            key=lambda x: x[1],
            reverse=True,
        )
        return [(k, round(v, 3)) for k, v in ranked[:n] if v > 0.15]

    def distance_to(self, other: RoleVector) -> float:
        sq = sum((self.get(k) - other.get(k)) ** 2 for k in ROLE_DIMENSIONS)
        return math.sqrt(sq / len(ROLE_DIMENSIONS))

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary_label": self.primary_label,
            "confidence": round(self.confidence, 3),
            "source": self.source,
            "vector": {k: round(self.get(k), 3) for k in ROLE_DIMENSIONS},
            "top_roles": [{"role": k, "weight": v} for k, v in self.top_roles(3)],
        }


def default_role_vector(primary_role: str = "unknown", *, is_igl: bool = False) -> RoleVector:
    """Construct a conservative continuous RoleVector from coarse categorical role labels."""
    norm = (primary_role or "unknown").strip().lower()
    if is_igl or norm == "igl":
        return RoleVector(
            weights={
                "primary_awp": 0.05,
                "secondary_awp": 0.10,
                "entry": 0.35,
                "trade_rifler": 0.45,
                "lurker": 0.25,
                "utility_support": 0.80,
                "ct_anchor": 0.45,
                "ct_rotator": 0.65,
                "clutch": 0.40,
                "igl_primary": 0.95,
                "igl_secondary": 0.40,
            },
            primary_label="igl",
            confidence=0.72,
            source="tenure_igl",
        )
    if norm == "awp":
        return RoleVector(
            weights={
                "primary_awp": 0.95,
                "secondary_awp": 0.45,
                "entry": 0.25,
                "trade_rifler": 0.30,
                "lurker": 0.20,
                "utility_support": 0.25,
                "ct_anchor": 0.30,
                "ct_rotator": 0.80,
                "clutch": 0.55,
                "igl_primary": 0.05,
                "igl_secondary": 0.15,
            },
            primary_label="awp",
            confidence=0.75,
            source="player_primary_role",
        )
    if norm == "rifler":
        return RoleVector(
            weights={
                "primary_awp": 0.05,
                "secondary_awp": 0.20,
                "entry": 0.55,
                "trade_rifler": 0.65,
                "lurker": 0.45,
                "utility_support": 0.50,
                "ct_anchor": 0.50,
                "ct_rotator": 0.55,
                "clutch": 0.50,
                "igl_primary": 0.05,
                "igl_secondary": 0.20,
            },
            primary_label="rifler",
            confidence=0.55,
            source="player_primary_role",
        )
    # Unknown role: balanced neutral prior with explicit low confidence (never guesses AWP/IGL!)
    return RoleVector(
        weights={
            "primary_awp": 0.12,
            "secondary_awp": 0.18,
            "entry": 0.42,
            "trade_rifler": 0.45,
            "lurker": 0.35,
            "utility_support": 0.45,
            "ct_anchor": 0.42,
            "ct_rotator": 0.45,
            "clutch": 0.40,
            "igl_primary": 0.08,
            "igl_secondary": 0.15,
        },
        primary_label="unknown",
        confidence=0.15,
        source="neutral_prior",
    )


@dataclass(slots=True)
class RoleHistoryEntry:
    player_id: str
    team_id: str | None
    role_vector: dict[str, float]
    primary_role: str
    map_name: str | None
    side: str | None
    confidence: float
    effective_from_utc: datetime
    effective_to_utc: datetime | None
    published_at_utc: datetime
    source: str


class RoleTracker:
    """PIT-strict role resolver supporting map/side/team/time role evolution."""

    def __init__(self) -> None:
        self.entries: dict[str, list[RoleHistoryEntry]] = {}
        self.player_fallback_role: dict[str, str] = {}
        self.player_country: dict[str, str] = {}

    def apply_role_row(self, row: dict[str, Any]) -> None:
        pid = str(row["player_id"])
        raw_vec = row.get("role_vector_json")
        vec: dict[str, float] = {}
        if raw_vec:
            try:
                parsed = json.loads(str(raw_vec))
                if isinstance(parsed, dict):
                    vec = {str(k): float(v) for k, v in parsed.items() if k in ROLE_DIMENSIONS}
            except Exception:
                vec = {}
        self.entries.setdefault(pid, []).append(
            RoleHistoryEntry(
                player_id=pid,
                team_id=str(row["team_id"]) if row.get("team_id") else None,
                role_vector=vec,
                primary_role=str(row.get("primary_role") or "unknown"),
                map_name=str(row["map_name"]) if row.get("map_name") else None,
                side=str(row["side"]) if row.get("side") else None,
                confidence=float(row.get("confidence") or 0.5),
                effective_from_utc=parse_utc(str(row["effective_from_utc"])),
                effective_to_utc=(
                    parse_utc(str(row["effective_to_utc"])) if row.get("effective_to_utc") else None
                ),
                published_at_utc=parse_utc(str(row["published_at_utc"])),
                source=str(row.get("source") or "agent"),
            )
        )

    def resolve_player_role(
        self,
        player_id: str,
        as_of_utc: datetime,
        *,
        team_id: str | None = None,
        map_name: str | None = None,
        side: str | None = None,
        is_igl: bool = False,
        override_role: dict[str, float] | str | None = None,
    ) -> RoleVector:
        if isinstance(override_role, dict):
            return RoleVector(
                weights={k: float(override_role.get(k, 0.0)) for k in ROLE_DIMENSIONS},
                primary_label=max(override_role.items(), key=lambda x: x[1])[0] if override_role else "custom",
                confidence=0.95,
                source="hypothetical_override",
            )
        if isinstance(override_role, str) and override_role.strip():
            return default_role_vector(override_role, is_igl=(is_igl or override_role.lower() == "igl"))

        as_of = ensure_utc(as_of_utc)
        cands = [
            e
            for e in self.entries.get(player_id, ())
            if e.published_at_utc <= as_of
            and e.effective_from_utc <= as_of
            and (e.effective_to_utc is None or e.effective_to_utc > as_of)
            and (team_id is None or e.team_id is None or e.team_id == team_id)
            and (map_name is None or e.map_name is None or e.map_name == map_name)
            and (side is None or e.side is None or e.side in (side, "BOTH"))
        ]
        if cands:
            # Prefer exact team + map + side match, then most recent
            def specificity(e: RoleHistoryEntry) -> tuple[int, int, int, datetime]:
                return (
                    1 if (team_id and e.team_id == team_id) else 0,
                    1 if (map_name and e.map_name == map_name) else 0,
                    1 if (side and e.side == side) else 0,
                    e.effective_from_utc,
                )

            best = max(cands, key=specificity)
            weights = dict(best.role_vector)
            if is_igl:
                weights["igl_primary"] = max(weights.get("igl_primary", 0.0), 0.90)
            return RoleVector(
                weights=weights,
                primary_label="igl" if is_igl else best.primary_role,
                confidence=best.confidence,
                source=best.source,
            )

        base_role = self.player_fallback_role.get(player_id, "unknown")
        return default_role_vector(base_role, is_igl=is_igl)


@dataclass(slots=True)
class RosterCompatibilityResult:
    score: float                 # 0-100
    coverage_score: float        # 0-1
    conflict_penalty: float      # 0-1 (higher = worse conflict)
    complementarity_score: float # 0-1
    tactical_flexibility: float  # 0-1
    communication_fit: float     # 0-1
    forced_role_shift_cost: float  # 0-1 (when replacing departed specialists)
    conflicts: list[dict[str, Any]]
    coverage_breakdown: dict[str, float]
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": round(self.score, 2),
            "coverage_score": round(self.coverage_score, 4),
            "conflict_penalty": round(self.conflict_penalty, 4),
            "complementarity_score": round(self.complementarity_score, 4),
            "tactical_flexibility": round(self.tactical_flexibility, 4),
            "communication_fit": round(self.communication_fit, 4),
            "forced_role_shift_cost": round(self.forced_role_shift_cost, 4),
            "conflicts": self.conflicts,
            "coverage_breakdown": {k: round(v, 3) for k, v in self.coverage_breakdown.items()},
            "confidence": round(self.confidence, 3),
        }


def evaluate_roster_compatibility(
    lineup: list[str],
    role_vectors: dict[str, RoleVector],
    *,
    player_countries: dict[str, str] | None = None,
    shared_international_maps: int = 0,
    previous_lineup: list[str] | None = None,
    previous_roles: dict[str, RoleVector] | None = None,
) -> RosterCompatibilityResult:
    """Evaluate 5-player role coverage, conflicts, resource competition, flexibility, and comms fit.

    Does NOT hardcode 5 mutually-exclusive role labels; uses soft-saturated continuous vectors.
    """
    if not lineup:
        return RosterCompatibilityResult(
            score=50.0,
            coverage_score=0.5,
            conflict_penalty=0.0,
            complementarity_score=0.5,
            tactical_flexibility=0.5,
            communication_fit=0.5,
            forced_role_shift_cost=0.0,
            conflicts=[],
            coverage_breakdown={k: 0.0 for k in ROLE_DIMENSIONS},
            confidence=0.0,
        )

    vecs = [role_vectors.get(pid, default_role_vector("unknown")) for pid in lineup]
    avg_conf = sum(v.confidence for v in vecs) / len(vecs)

    # 1. Soft-saturated role coverage across key team needs (no rigid 1-player-per-role rule)
    key_needs: dict[str, float] = {
        "primary_awp": 0.90,
        "entry": 1.10,
        "trade_rifler": 1.20,
        "lurker": 0.85,
        "utility_support": 1.20,
        "ct_anchor": 1.15,
        "ct_rotator": 1.10,
        "clutch": 0.95,
        "igl_primary": 0.90,
    }
    cov_breakdown: dict[str, float] = {}
    cov_terms: list[float] = []
    for dim in ROLE_DIMENSIONS:
        s_val = sum(v.get(dim) for v in vecs)
        cov_breakdown[dim] = min(1.0, s_val / max(0.5, key_needs.get(dim, 1.0)))
    for dim, target in key_needs.items():
        s_val = sum(v.get(dim) for v in vecs)
        cov_terms.append(1.0 - math.exp(-s_val / max(0.4, 0.7 * target)))
    coverage_score = sum(cov_terms) / len(cov_terms)

    # 2. Resource & position conflict detection (dual primary AWP, dual primary IGL, over-passive/over-aggro)
    conflicts: list[dict[str, Any]] = []
    conflict_pen = 0.0

    awp_prim = [pid for pid, v in zip(lineup, vecs, strict=True) if v.get("primary_awp") >= 0.70]
    if len(awp_prim) >= 2:
        pen = min(0.35, 0.16 * (len(awp_prim) - 1))
        conflict_pen += pen
        conflicts.append({
            "type": "primary_awp_overlap",
            "severity": "high" if len(awp_prim) >= 2 else "medium",
            "players": awp_prim,
            "penalty": round(pen, 3),
            "note": "Multiple primary AWPers compete for expensive sniper economy and rotator positions.",
        })

    igl_prim = [pid for pid, v in zip(lineup, vecs, strict=True) if v.get("igl_primary") >= 0.70]
    if len(igl_prim) >= 2:
        pen = min(0.25, 0.11 * (len(igl_prim) - 1))
        conflict_pen += pen
        conflicts.append({
            "type": "primary_igl_overlap",
            "severity": "medium",
            "players": igl_prim,
            "penalty": round(pen, 3),
            "note": "Multiple primary callers require mid-round hierarchy adjustment.",
        })
    elif len(igl_prim) == 0 and avg_conf >= 0.4:
        pen = 0.12
        conflict_pen += pen
        conflicts.append({
            "type": "missing_clear_igl",
            "severity": "medium",
            "players": [],
            "penalty": round(pen, 3),
            "note": "No verified primary IGL identified in active lineup.",
        })

    lurk_heavy = [pid for pid, v in zip(lineup, vecs, strict=True) if v.get("lurker") >= 0.75]
    if len(lurk_heavy) >= 3:
        pen = 0.10
        conflict_pen += pen
        conflicts.append({
            "type": "lurk_space_crowding",
            "severity": "low",
            "players": lurk_heavy,
            "penalty": round(pen, 3),
            "note": "Excess passive/lurk preference can reduce T-side pack entry pressure.",
        })

    conflict_pen = min(0.75, conflict_pen)

    # 3. Tactical flexibility (secondary AWP, multi-role breadth, secondary calling)
    multi_role_counts = [sum(1 for d in ROLE_DIMENSIONS if v.get(d) >= 0.45) for v in vecs]
    flex = min(1.0, (sum(multi_role_counts) / max(1, len(vecs))) / 5.0)
    sec_awp_support = min(1.0, sum(v.get("secondary_awp") for v in vecs) / 0.8)
    tactical_flex = 0.7 * flex + 0.3 * sec_awp_support

    # 4. Complementarity: pairwise role diversity across lineup
    if len(vecs) >= 2:
        dists = [
            vecs[i].distance_to(vecs[j])
            for i in range(len(vecs))
            for j in range(i + 1, len(vecs))
        ]
        mean_dist = sum(dists) / len(dists)
        complementarity = min(1.0, mean_dist / 0.38)
    else:
        complementarity = 0.5

    # 5. Communication / language compatibility
    countries = player_countries or {}
    clusters = [_LANG_CLUSTER.get(str(countries.get(pid, "")).upper(), "unknown") for pid in lineup]
    known_clusters = [c for c in clusters if c != "unknown"]
    if len(known_clusters) >= 3:
        dominant_share = max(known_clusters.count(c) for c in set(known_clusters)) / len(known_clusters)
        intl_adapt = min(0.25, 0.25 * (1.0 - math.exp(-shared_international_maps / 18.0)))
        comm_fit = min(1.0, 0.65 + 0.35 * dominant_share + intl_adapt)
    else:
        comm_fit = 0.80  # Neutral prior when nationality/language metadata missing

    # 6. Forced role-shift cost for retained players when replacing departed specialists
    forced_shift = 0.0
    if previous_lineup and previous_roles:
        old_set = set(previous_lineup)
        new_set = set(lineup)
        departed = [p for p in previous_lineup if p not in new_set]
        joined = [p for p in lineup if p not in old_set]
        if departed and joined:
            # Measure unsatisfied specialist role vacuum left by departed players vs newcomers
            vacuum = 0.0
            for dim in ("primary_awp", "igl_primary", "entry", "ct_anchor", "utility_support"):
                dep_supply = sum(previous_roles.get(p, default_role_vector("unknown")).get(dim) for p in departed)
                join_supply = sum(role_vectors.get(p, default_role_vector("unknown")).get(dim) for p in joined)
                vacuum += max(0.0, dep_supply - join_supply)
            forced_shift = min(1.0, vacuum / 2.2)

    raw_comp = (
        0.38 * coverage_score
        + 0.24 * complementarity
        + 0.18 * tactical_flex
        + 0.20 * comm_fit
        - 0.45 * conflict_pen
        - 0.20 * forced_shift
    )
    # Shrink toward neutral 0.55 when role confidence is low so unknown profiles aren't falsely penalized
    shrunk = avg_conf * raw_comp + (1.0 - avg_conf) * (0.55 - 0.15 * conflict_pen)
    score = max(15.0, min(98.0, 100.0 * shrunk))

    return RosterCompatibilityResult(
        score=score,
        coverage_score=coverage_score,
        conflict_penalty=conflict_pen,
        complementarity_score=complementarity,
        tactical_flexibility=tactical_flex,
        communication_fit=comm_fit,
        forced_role_shift_cost=forced_shift,
        conflicts=conflicts,
        coverage_breakdown=cov_breakdown,
        confidence=avg_conf,
    )


__all__ = [
    "ROLE_DIMENSIONS",
    "RoleHistoryEntry",
    "RoleTracker",
    "RoleVector",
    "RosterCompatibilityResult",
    "default_role_vector",
    "evaluate_roster_compatibility",
]
