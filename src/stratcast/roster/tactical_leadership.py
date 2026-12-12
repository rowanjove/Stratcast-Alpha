"""Tactical Leadership Index (TLI): IGL & Coach evaluation controlling for roster firepower."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from stratcast.core.clock import ensure_utc, parse_utc
from stratcast.roster.config import RosterIntelligenceConfig


@dataclass(slots=True)
class LeadershipObs:
    dt: datetime
    team_id: str
    map_name: str
    won: bool
    rdiff: float
    actual_score: float
    firepower_expected: float
    excess_over_firepower: float
    t_wr_residual: float
    ct_wr_residual: float
    is_close: bool
    is_ot: bool
    is_map2_after_loss: bool
    is_reverse_sweep_opportunity: bool
    reverse_sweep_won: bool
    weight: float
    dt_days: float = 0.0


@dataclass(slots=True)
class TacticalLeadershipAssessment:
    igl_id: str | None
    coach_id: str | None
    tli_score: float                  # 0-100 (50.0 neutral when unknown)
    tli_logit: float                  # Centered at 0.0
    excess_over_firepower: float
    t_side_organization: float
    ct_t_adaptability: float
    close_game_clutch_rate: float
    man_advantage_conversion_proxy: float
    in_game_adjustment_proxy: float
    comeback_resilience: float
    map_pool_depth_score: float
    coach_igl_shared_maps: int
    igl_maps_recorded: int
    coach_maps_recorded: int
    dual_or_part_time_igl: bool
    confidence: str                   # high | medium | low | unknown
    confidence_value: float           # 0..1
    observability_note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "igl_id": self.igl_id,
            "coach_id": self.coach_id,
            "tli_score": round(self.tli_score, 2),
            "tli_logit": round(self.tli_logit, 4),
            "excess_over_firepower": round(self.excess_over_firepower, 4),
            "t_side_organization": round(self.t_side_organization, 4),
            "ct_t_adaptability": round(self.ct_t_adaptability, 4),
            "close_game_clutch_rate": round(self.close_game_clutch_rate, 4),
            "man_advantage_conversion_proxy": round(self.man_advantage_conversion_proxy, 4),
            "in_game_adjustment_proxy": round(self.in_game_adjustment_proxy, 4),
            "comeback_resilience": round(self.comeback_resilience, 4),
            "map_pool_depth_score": round(self.map_pool_depth_score, 3),
            "coach_igl_shared_maps": self.coach_igl_shared_maps,
            "igl_maps_recorded": self.igl_maps_recorded,
            "coach_maps_recorded": self.coach_maps_recorded,
            "dual_or_part_time_igl": self.dual_or_part_time_igl,
            "confidence": self.confidence,
            "confidence_value": round(self.confidence_value, 3),
            "observability_note": self.observability_note,
        }


@dataclass(slots=True)
class TenureWindow:
    entity_id: str
    effective_from: datetime
    effective_to: datetime | None
    published_at: datetime
    superseded_at: datetime | None


class TacticalLeadershipTracker:
    """Evaluates IGL & Coach tactical impact strictly from PIT observable match dynamics."""

    def __init__(self, cfg: RosterIntelligenceConfig | None = None) -> None:
        self.cfg = cfg or RosterIntelligenceConfig()
        self.team_igl_tenures: dict[str, list[TenureWindow]] = {}
        self.team_coach_tenures: dict[str, list[TenureWindow]] = {}
        self.event_coaches: dict[tuple[str, str], str] = {}
        self.igl_obs: dict[str, list[LeadershipObs]] = {}
        self.coach_obs: dict[str, list[LeadershipObs]] = {}
        self.team_tactical_obs: dict[str, list[LeadershipObs]] = {}
        self.coach_igl_maps: dict[tuple[str, str], int] = {}
        self.team_igl_history: dict[str, list[tuple[datetime, str]]] = {}

    def apply_igl_tenure(self, row: dict[str, Any]) -> None:
        tid = str(row["team_id"])
        pid = str(row["player_id"])
        self.team_igl_tenures.setdefault(tid, []).append(
            TenureWindow(
                entity_id=pid,
                effective_from=parse_utc(str(row["effective_from_utc"])),
                effective_to=(
                    parse_utc(str(row["effective_to_utc"])) if row.get("effective_to_utc") else None
                ),
                published_at=parse_utc(str(row["published_at_utc"])),
                superseded_at=(
                    parse_utc(str(row["superseded_at_utc"])) if row.get("superseded_at_utc") else None
                ),
            )
        )

    def apply_coach_tenure(self, row: dict[str, Any]) -> None:
        tid = str(row["team_id"])
        cid = str(row.get("coach_player_id") or row.get("player_id") or "")
        if not cid:
            return
        self.team_coach_tenures.setdefault(tid, []).append(
            TenureWindow(
                entity_id=cid,
                effective_from=parse_utc(str(row["effective_from_utc"])),
                effective_to=(
                    parse_utc(str(row["effective_to_utc"])) if row.get("effective_to_utc") else None
                ),
                published_at=parse_utc(str(row["published_at_utc"])),
                superseded_at=(
                    parse_utc(str(row["superseded_at_utc"])) if row.get("superseded_at_utc") else None
                ),
            )
        )

    def apply_event_coach(self, tournament_id: str, team_id: str, coach_id: str | None) -> None:
        if tournament_id and team_id and coach_id:
            self.event_coaches[(tournament_id, team_id)] = str(coach_id)

    def resolve_active_igls(self, team_id: str, as_of_utc: datetime) -> list[str]:
        as_of = ensure_utc(as_of_utc)
        active = [
            w
            for w in self.team_igl_tenures.get(team_id, ())
            if w.published_at <= as_of
            and w.effective_from <= as_of
            and (w.effective_to is None or w.effective_to > as_of)
            and (w.superseded_at is None or w.superseded_at > as_of)
        ]
        active.sort(key=lambda w: w.effective_from, reverse=True)
        seen: list[str] = []
        for w in active:
            if w.entity_id not in seen:
                seen.append(w.entity_id)
        return seen

    def resolve_active_coach(
        self, team_id: str, as_of_utc: datetime, *, tournament_id: str | None = None
    ) -> str | None:
        if tournament_id and (tournament_id, team_id) in self.event_coaches:
            return self.event_coaches[(tournament_id, team_id)]
        as_of = ensure_utc(as_of_utc)
        active = [
            w
            for w in self.team_coach_tenures.get(team_id, ())
            if w.published_at <= as_of
            and w.effective_from <= as_of
            and (w.effective_to is None or w.effective_to > as_of)
            and (w.superseded_at is None or w.superseded_at > as_of)
        ]
        if not active:
            return None
        active.sort(key=lambda w: w.effective_from, reverse=True)
        return active[0].entity_id

    def record_map_outcome(
        self,
        *,
        dt: datetime,
        team_id: str,
        lineup: list[str],
        map_name: str,
        won: bool,
        rdiff: float,
        actual_score_mov: float,
        firepower_expected: float,
        t_wr: float,
        ct_wr: float,
        is_ot: bool,
        is_map2_after_loss: bool,
        is_reverse_sweep_opp: bool,
        reverse_sweep_won: bool,
        weight: float,
        tournament_id: str | None = None,
    ) -> None:
        dt_utc = ensure_utc(dt)
        igls = [p for p in self.resolve_active_igls(team_id, dt_utc) if not lineup or p in lineup]
        igl_id = igls[0] if igls else None
        coach_id = self.resolve_active_coach(team_id, dt_utc, tournament_id=tournament_id)

        if igl_id:
            hist = self.team_igl_history.setdefault(team_id, [])
            if not hist or hist[-1][1] != igl_id:
                hist.append((dt_utc, igl_id))

        excess = float(actual_score_mov) - float(firepower_expected)
        t_res = (float(t_wr) - 0.48) if math.isfinite(t_wr) else 0.0
        ct_res = (float(ct_wr) - 0.52) if math.isfinite(ct_wr) else 0.0
        obs = LeadershipObs(
            dt=dt_utc,
            team_id=team_id,
            map_name=map_name,
            won=won,
            rdiff=float(rdiff),
            actual_score=float(actual_score_mov),
            firepower_expected=float(firepower_expected),
            excess_over_firepower=excess,
            t_wr_residual=t_res,
            ct_wr_residual=ct_res,
            is_close=abs(float(rdiff)) <= 3.0,
            is_ot=is_ot,
            is_map2_after_loss=is_map2_after_loss,
            is_reverse_sweep_opportunity=is_reverse_sweep_opp,
            reverse_sweep_won=reverse_sweep_won,
            weight=max(0.1, float(weight)),
            dt_days=dt_utc.timestamp() / 86400.0,
        )
        self.team_tactical_obs.setdefault(team_id, []).append(obs)
        if igl_id:
            self.igl_obs.setdefault(igl_id, []).append(obs)
        if coach_id:
            self.coach_obs.setdefault(coach_id, []).append(obs)
        if igl_id and coach_id:
            pair = (coach_id, igl_id)
            self.coach_igl_maps[pair] = self.coach_igl_maps.get(pair, 0) + 1

    def assess_leadership(
        self,
        *,
        team_id: str,
        lineup: list[str],
        as_of_utc: datetime,
        map_pool_breadth_score: float = 0.5,
        igl_override: str | None = None,
        coach_override: str | None = None,
        tournament_id: str | None = None,
    ) -> TacticalLeadershipAssessment:
        as_of = ensure_utc(as_of_utc)
        active_igls = self.resolve_active_igls(team_id, as_of)
        if igl_override:
            igl_id: str | None = igl_override
            dual_igl = False
        else:
            in_lineup = [p for p in active_igls if not lineup or p in lineup]
            igl_id = in_lineup[0] if in_lineup else (active_igls[0] if active_igls else None)
            dual_igl = len(in_lineup) >= 2

        coach_id = coach_override if coach_override is not None else self.resolve_active_coach(
            team_id, as_of, tournament_id=tournament_id
        )

        # Blend IGL career observations + current team tactical execution (if IGL known, prioritize IGL's record)
        hl = max(30.0, self.cfg.decay.tactical_system_days)
        igl_list = self.igl_obs.get(igl_id, []) if igl_id else []
        coach_list = self.coach_obs.get(coach_id, []) if coach_id else []
        team_list = self.team_tactical_obs.get(team_id, [])

        # Combine IGL personal record (weight 1.0) with current team record when IGL is unknown (marked low confidence)
        source_obs = igl_list if len(igl_list) >= 3 else team_list
        used_team_fallback = igl_id is None or len(igl_list) < 3

        as_of_days = as_of.timestamp() / 86400.0

        def _weighted_metric(items: list[LeadershipObs], fn: Any, prior: float, k_prior: float) -> tuple[float, float]:
            if not items:
                return prior, 0.0
            recent = items[-80:]
            w_sum = 0.0
            val_sum = 0.0
            ln2_hl = math.log(2.0) / hl
            for o in recent:
                o_days = o.dt_days if o.dt_days != 0.0 else (o.dt.timestamp() / 86400.0)
                age = max(0.0, as_of_days - o_days)
                if age > 540.0:
                    continue
                val = fn(o)
                if val is None or not math.isfinite(float(val)):
                    continue
                w = math.exp(-age * ln2_hl) * o.weight
                w_sum += w
                val_sum += w * float(val)
            denom = k_prior + w_sum
            if denom <= 1e-12:
                return prior, 0.0
            return (k_prior * prior + val_sum) / denom, w_sum

        excess, w_exc = _weighted_metric(source_obs, lambda o: o.excess_over_firepower, 0.0, 12.0)
        t_org, _ = _weighted_metric(source_obs, lambda o: o.t_wr_residual, 0.0, 14.0)
        ct_res, _ = _weighted_metric(source_obs, lambda o: o.ct_wr_residual, 0.0, 14.0)
        ct_t_adapt = 0.5 * (t_org + ct_res) - 0.25 * abs(t_org - ct_res)

        close_items = [o for o in source_obs if o.is_close or o.is_ot]
        close_wr, _ = _weighted_metric(close_items, lambda o: 1.0 if o.won else 0.0, 0.5, 10.0)

        m2_items = [o for o in source_obs if o.is_map2_after_loss]
        adj_wr, _ = _weighted_metric(m2_items, lambda o: 1.0 if o.won else 0.0, 0.5, 8.0)

        rev_items = [o for o in source_obs if o.is_reverse_sweep_opportunity]
        rev_wr, _ = _weighted_metric(rev_items, lambda o: 1.0 if o.reverse_sweep_won else 0.0, 0.25, 8.0)

        # Man-advantage conversion proxy via tactical close-out efficiency (blowouts vs close losses)
        close_out, _ = _weighted_metric(
            source_obs,
            lambda o: 1.0 if o.rdiff >= 4.0 else (0.0 if o.rdiff <= -4.0 else 0.5),
            0.5,
            12.0,
        )

        # Coach synergy / tactical excess contribution (small, regularized)
        coach_excess, w_coach = _weighted_metric(coach_list, lambda o: o.excess_over_firepower, 0.0, 15.0)
        shared_ci = self.coach_igl_maps.get((coach_id, igl_id), 0) if (coach_id and igl_id) else 0
        coach_igl_bonus = 0.03 * (1.0 - math.exp(-shared_ci / 25.0)) if shared_ci > 0 else 0.0

        # Confidence & observability gating — NEVER invent leadership confidence
        n_igl = len(igl_list)
        n_coach = len(coach_list)
        if igl_id is None:
            conf_label = "unknown"
            conf_val = 0.15 if len(team_list) >= self.cfg.min_leadership_maps else 0.05
            note = "IGL identity unverified in PIT records; returning shrunk neutral team tactical proxy only."
        elif n_igl < self.cfg.min_leadership_maps:
            conf_label = "low"
            conf_val = max(0.20, 0.45 * (n_igl / float(self.cfg.min_leadership_maps)))
            note = f"IGL '{igl_id}' has only {n_igl} tracked maps (<{self.cfg.min_leadership_maps}); heavily shrunk toward neutral prior."
        elif n_igl < 30:
            conf_label = "medium"
            conf_val = 0.50 + 0.30 * ((n_igl - self.cfg.min_leadership_maps) / 20.0)
            note = f"IGL '{igl_id}' evaluated from {n_igl} controlled maps (never penalized for low fragging)."
        else:
            conf_label = "high"
            conf_val = min(0.95, 0.80 + 0.15 * (1.0 - math.exp(-w_exc / 35.0)))
            note = f"IGL '{igl_id}' evaluated from {n_igl} maps controlling for roster firepower & opponent strength."

        if used_team_fallback:
            excess *= 0.4
            t_org *= 0.4

        raw_logit = (
            1.40 * excess
            + 0.70 * t_org
            + 0.45 * ct_t_adapt
            + 0.35 * (close_wr - 0.5)
            + 0.25 * (adj_wr - 0.5)
            + 0.40 * (0.0 if coach_id is None else coach_excess * min(1.0, w_coach / 10.0))
            + coach_igl_bonus
            + 0.15 * (map_pool_breadth_score - 0.5)
        )
        # Shrink logit by observability confidence so unknown/sparse leaders stay near 0
        tli_logit = max(-0.85, min(0.85, raw_logit * (0.25 + 0.75 * conf_val)))
        tli_score = max(15.0, min(95.0, 50.0 + 35.0 * tli_logit))

        return TacticalLeadershipAssessment(
            igl_id=igl_id,
            coach_id=coach_id,
            tli_score=tli_score,
            tli_logit=tli_logit,
            excess_over_firepower=excess,
            t_side_organization=t_org,
            ct_t_adaptability=ct_t_adapt,
            close_game_clutch_rate=close_wr,
            man_advantage_conversion_proxy=close_out,
            in_game_adjustment_proxy=adj_wr,
            comeback_resilience=rev_wr,
            map_pool_depth_score=map_pool_breadth_score,
            coach_igl_shared_maps=shared_ci,
            igl_maps_recorded=n_igl,
            coach_maps_recorded=n_coach,
            dual_or_part_time_igl=dual_igl,
            confidence=conf_label,
            confidence_value=conf_val,
            observability_note=note,
        )


__all__ = [
    "LeadershipObs",
    "TacticalLeadershipAssessment",
    "TacticalLeadershipTracker",
    "TenureWindow",
]
