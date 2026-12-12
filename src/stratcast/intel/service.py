"""Optional structured scenario / news adjustments audit layer (zero LLM hard dependency)."""

from __future__ import annotations

import math
import uuid
from datetime import datetime
from typing import Any

from stratcast.core.clock import ensure_utc, format_utc, utc_now
from stratcast.storage.db import Database


def _logit(p: float) -> float:
    c = max(1e-6, min(1.0 - 1e-6, p))
    return math.log(c / (1.0 - c))


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


class IntelAdjustmentService:
    """Manages bounded, time-scoped, auditable situational adjustments (`intel_adjustments`)."""

    def __init__(self, db: Database) -> None:
        self.db = db

    def add_adjustment(
        self,
        *,
        team_id: str,
        event_type: str,
        logit_delta: float,
        reason: str,
        reliability: float = 0.8,
        source_url: str | None = None,
        series_id: str | None = None,
        tournament_id: str | None = None,
        effective_from_utc: datetime | None = None,
        effective_to_utc: datetime | None = None,
        created_by: str = "user",
    ) -> str:
        bounded_delta = max(-1.2, min(1.2, float(logit_delta)))
        bounded_rel = max(0.0, min(1.0, float(reliability)))
        now = utc_now()
        eff_from = ensure_utc(effective_from_utc) if effective_from_utc else now
        adj_id = f"adj_{uuid.uuid4().hex[:10]}"
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO intel_adjustments (
                    adj_id, series_id, tournament_id, team_id, event_type,
                    source_url, reliability, logit_delta, reason,
                    effective_from_utc, effective_to_utc, published_at_utc, created_by
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    adj_id,
                    series_id,
                    tournament_id,
                    team_id,
                    event_type,
                    source_url,
                    bounded_rel,
                    bounded_delta,
                    reason,
                    format_utc(eff_from),
                    format_utc(ensure_utc(effective_to_utc)) if effective_to_utc else None,
                    format_utc(now),
                    created_by,
                ),
            )
        return adj_id

    def list_active_adjustments(
        self,
        *,
        team_id: str | None = None,
        tournament_id: str | None = None,
        series_id: str | None = None,
        as_of_utc: datetime | None = None,
    ) -> list[dict[str, Any]]:
        ref = format_utc(ensure_utc(as_of_utc) if as_of_utc else utc_now())
        sql = """
            SELECT * FROM intel_adjustments
            WHERE published_at_utc <= ?
              AND effective_from_utc <= ?
              AND (effective_to_utc IS NULL OR effective_to_utc > ?)
        """
        params: list[Any] = [ref, ref, ref]
        if team_id is not None:
            sql += " AND team_id = ?"
            params.append(team_id)
        if series_id is not None:
            sql += " AND (series_id IS NULL OR series_id = ?)"
            params.append(series_id)
        elif team_id is not None:
            sql += " AND series_id IS NULL"
        if tournament_id is not None:
            sql += " AND (tournament_id IS NULL OR tournament_id = ?)"
            params.append(tournament_id)
        elif team_id is not None:
            sql += " AND tournament_id IS NULL"
        sql += " ORDER BY published_at_utc DESC"
        with self.db.connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def apply_to_probability(
        self,
        base_prob_a: float,
        team_a_id: str,
        team_b_id: str,
        *,
        tournament_id: str | None = None,
        series_id: str | None = None,
        as_of_utc: datetime | None = None,
    ) -> tuple[float, list[dict[str, Any]]]:
        adj_a = self.list_active_adjustments(
            team_id=team_a_id,
            tournament_id=tournament_id,
            series_id=series_id,
            as_of_utc=as_of_utc,
        )
        adj_b = self.list_active_adjustments(
            team_id=team_b_id,
            tournament_id=tournament_id,
            series_id=series_id,
            as_of_utc=as_of_utc,
        )
        net_delta = sum(r["logit_delta"] * r["reliability"] for r in adj_a) - sum(
            r["logit_delta"] * r["reliability"] for r in adj_b
        )
        net_delta = max(-1.2, min(1.2, net_delta))
        adjusted_prob = _sigmoid(_logit(base_prob_a) + net_delta)
        return adjusted_prob, adj_a + adj_b
