"""Synergy Graph: PIT pairwise/triad/IGL-centric collaboration & competitive familiarity graph."""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np

from stratcast.core.clock import ensure_utc
from stratcast.roster.config import RosterIntelligenceConfig


@dataclass(slots=True)
class SynergyEdgeState:
    player_a: str
    player_b: str
    shared_series: int = 0
    shared_maps: int = 0
    first_played_utc: datetime | None = None
    last_played_utc: datetime | None = None
    current_stint_start: datetime | None = None
    historical_active_days: float = 0.0
    effective_experience: float = 0.0
    last_decay_dt: datetime | None = None
    opp_adj_resid_num: float = 0.0
    opp_adj_resid_den: float = 0.0
    shared_teams: set[str] = field(default_factory=set)
    same_igl_maps: int = 0
    same_coach_maps: int = 0
    map_resid_num: dict[str, float] = field(default_factory=dict)
    map_resid_den: dict[str, float] = field(default_factory=dict)
    map_counts: dict[str, int] = field(default_factory=dict)
    reunion_events: int = 0
    last_team_id: str | None = None
    competitive_familiarity_maps: int = 0  # Matches played AGAINST each other (Ching et al. 2024)


@dataclass(slots=True)
class SynergyEdgeView:
    player_a: str
    player_b: str
    shared_series: int
    shared_maps: int
    current_stint_days: float
    historical_days: float
    effective_experience: float
    familiarity: float
    opp_adj_synergy: float
    synergy_std: float
    synergy_label: str        # positive | negative | neutral | unknown
    shared_teams: list[str]
    last_played_utc: str | None
    separation_days: float | None
    is_reunion: bool
    same_igl_maps: int
    same_coach_maps: int
    competitive_familiarity_maps: int
    map_synergy: dict[str, dict[str, float]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "player_a": self.player_a,
            "player_b": self.player_b,
            "shared_series": self.shared_series,
            "shared_maps": self.shared_maps,
            "current_stint_days": round(self.current_stint_days, 1),
            "historical_days": round(self.historical_days, 1),
            "effective_experience": round(self.effective_experience, 2),
            "familiarity": round(self.familiarity, 4),
            "opp_adj_synergy": round(self.opp_adj_synergy, 4),
            "synergy_std": round(self.synergy_std, 4),
            "synergy_label": self.synergy_label,
            "shared_teams": self.shared_teams,
            "last_played_utc": self.last_played_utc,
            "separation_days": round(self.separation_days, 1) if self.separation_days is not None else None,
            "is_reunion": self.is_reunion,
            "same_igl_maps": self.same_igl_maps,
            "same_coach_maps": self.same_coach_maps,
            "competitive_familiarity_maps": self.competitive_familiarity_maps,
            "map_synergy": self.map_synergy,
        }


@dataclass(slots=True)
class LineupSynergyAnalysis:
    score: float                   # 0-100 interpretable synergy score
    mean_familiarity: float        # 0..1 across 10 pairs
    min_pair_familiarity: float
    mean_opp_adj_synergy: float    # Shrunk residual (-0.3..+0.3)
    best_triad_familiarity: float  # Highest 3-player core familiarity
    igl_star_familiarity: float    # Mean familiarity between IGL and 4 teammates
    igl_star_synergy: float
    reunion_pair_count: int
    reunion_bonus: float
    low_rank_latent_synergy: float # Regularized low-rank interaction factor
    pair_edges: list[SynergyEdgeView]
    map_specific_synergy: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": round(self.score, 2),
            "mean_familiarity": round(self.mean_familiarity, 4),
            "min_pair_familiarity": round(self.min_pair_familiarity, 4),
            "mean_opp_adj_synergy": round(self.mean_opp_adj_synergy, 4),
            "best_triad_familiarity": round(self.best_triad_familiarity, 4),
            "igl_star_familiarity": round(self.igl_star_familiarity, 4),
            "igl_star_synergy": round(self.igl_star_synergy, 4),
            "reunion_pair_count": self.reunion_pair_count,
            "reunion_bonus": round(self.reunion_bonus, 4),
            "low_rank_latent_synergy": round(self.low_rank_latent_synergy, 4),
            "map_specific_synergy": round(self.map_specific_synergy, 4),
            "pair_edges": [e.to_dict() for e in self.pair_edges],
        }


class SynergyGraph:
    """Tracks actual played teammate & opponent interactions strictly from official matches."""

    def __init__(self, cfg: RosterIntelligenceConfig | None = None) -> None:
        self.cfg = cfg or RosterIntelligenceConfig()
        self.edges: dict[tuple[str, str], SynergyEdgeState] = {}
        self.series_seen_pairs: set[tuple[str, str, str]] = set()
        self.player_last_team: dict[str, tuple[str, datetime]] = {}
        # Low-rank player latent collaboration embeddings (regularized online matrix factorization)
        self._rank = 4
        self._latent: dict[str, np.ndarray] = {}

    @staticmethod
    def _key(pa: str, pb: str) -> tuple[str, str]:
        return (pa, pb) if pa <= pb else (pb, pa)

    def _get_or_create(self, pa: str, pb: str) -> SynergyEdgeState:
        k = self._key(pa, pb)
        st = self.edges.get(k)
        if st is None:
            st = SynergyEdgeState(player_a=k[0], player_b=k[1])
            self.edges[k] = st
        return st

    def _decay_edge_to(self, st: SynergyEdgeState, dt: datetime) -> None:
        if st.last_decay_dt is None:
            st.last_decay_dt = dt
            return
        delta_days = max(0.0, (dt - st.last_decay_dt).total_seconds() / 86400.0)
        if delta_days > 1e-4:
            hl = max(30.0, self.cfg.decay.teammate_synergy_days)
            factor = math.pow(2.0, -delta_days / hl)
            st.effective_experience *= factor
            st.opp_adj_resid_num *= factor
            st.opp_adj_resid_den *= factor
            for mname in list(st.map_resid_num):
                st.map_resid_num[mname] *= factor
                st.map_resid_den[mname] *= factor
            st.last_decay_dt = dt

    def _update_latent_pair(self, pa: str, pb: str, target_res: float, weight: float) -> None:
        va = self._latent.get(pa)
        if va is None:
            va = np.zeros(self._rank, dtype=np.float64)
            # Deterministic small orthogonal-like seed from CRC32 so zero-order is smooth across processes
            h = zlib.crc32(pa.encode("utf-8")) & 0xFFFFFFFF
            for idx in range(self._rank):
                va[idx] = (((h >> (idx * 6)) & 0x3F) - 31.5) * 0.002
            self._latent[pa] = va
        vb = self._latent.get(pb)
        if vb is None:
            vb = np.zeros(self._rank, dtype=np.float64)
            h = zlib.crc32(pb.encode("utf-8")) & 0xFFFFFFFF
            for idx in range(self._rank):
                vb[idx] = (((h >> (idx * 6)) & 0x3F) - 31.5) * 0.002
            self._latent[pb] = vb
        pred = float(np.dot(va, vb))
        err = max(-0.8, min(0.8, target_res - pred))
        lr = 0.04 * min(1.5, weight)
        reg = 0.02
        va_new = va + lr * (err * vb - reg * va)
        vb_new = vb + lr * (err * va - reg * vb)
        self._latent[pa] = np.clip(va_new, -0.6, 0.6)
        self._latent[pb] = np.clip(vb_new, -0.6, 0.6)

    def record_played_map(
        self,
        *,
        series_id: str,
        dt: datetime,
        team_id: str,
        lineup: list[str],
        opp_lineup: list[str],
        map_name: str,
        residual: float,
        weight: float,
        igl_id: str | None = None,
        coach_id: str | None = None,
    ) -> None:
        """Record actual played teammate pairs and opponent-familiarity pairs.

        Explicitly never triggered by overlapping club contracts without real matches.
        """
        dt_utc = ensure_utc(dt)
        clean = list(dict.fromkeys(p for p in lineup if p))
        n = len(clean)
        for i in range(n):
            for j in range(i + 1, n):
                pa, pb = clean[i], clean[j]
                st = self._get_or_create(pa, pb)
                self._decay_edge_to(st, dt_utc)

                if st.first_played_utc is None:
                    st.first_played_utc = dt_utc
                if st.current_stint_start is None:
                    st.current_stint_start = dt_utc
                elif st.last_played_utc is not None:
                    gap = (dt_utc - st.last_played_utc).total_seconds() / 86400.0
                    # A separation >= 60 days or switching to a different team after separation marks reunion
                    if gap >= 60.0 or (st.last_team_id is not None and st.last_team_id != team_id and gap >= 21.0):
                        st.historical_active_days += max(0.0, (st.last_played_utc - st.current_stint_start).total_seconds() / 86400.0)
                        st.current_stint_start = dt_utc
                        st.reunion_events += 1

                s_key = (series_id, st.player_a, st.player_b)
                if s_key not in self.series_seen_pairs:
                    self.series_seen_pairs.add(s_key)
                    st.shared_series += 1

                st.shared_maps += 1
                st.last_played_utc = dt_utc
                st.last_team_id = team_id
                st.shared_teams.add(team_id)
                st.effective_experience += max(0.2, float(weight))
                st.opp_adj_resid_num += float(weight) * float(residual)
                st.opp_adj_resid_den += float(weight)
                st.map_counts[map_name] = st.map_counts.get(map_name, 0) + 1
                st.map_resid_num[map_name] = st.map_resid_num.get(map_name, 0.0) + float(weight) * float(residual)
                st.map_resid_den[map_name] = st.map_resid_den.get(map_name, 0.0) + float(weight)
                if igl_id and (igl_id in (pa, pb) or igl_id in clean):
                    st.same_igl_maps += 1
                if coach_id:
                    st.same_coach_maps += 1
                self._update_latent_pair(pa, pb, float(residual), float(weight))

        # Record competitive familiarity (playing against each other)
        opp_clean = [p for p in opp_lineup if p]
        for pa in clean:
            for pb in opp_clean:
                if pa == pb:
                    continue
                st = self._get_or_create(pa, pb)
                st.competitive_familiarity_maps += 1

    def view_edge(self, pa: str, pb: str, as_of_utc: datetime) -> SynergyEdgeView:
        as_of = ensure_utc(as_of_utc)
        k = self._key(pa, pb)
        st = self.edges.get(k)
        if st is None or st.shared_maps == 0 or st.last_played_utc is None:
            comp_maps = st.competitive_familiarity_maps if st is not None else 0
            return SynergyEdgeView(
                player_a=k[0],
                player_b=k[1],
                shared_series=0,
                shared_maps=0,
                current_stint_days=0.0,
                historical_days=0.0,
                effective_experience=0.0,
                familiarity=0.0,
                opp_adj_synergy=0.0,
                synergy_std=0.25,
                synergy_label="unknown",
                shared_teams=[],
                last_played_utc=None,
                separation_days=None,
                is_reunion=False,
                same_igl_maps=0,
                same_coach_maps=0,
                competitive_familiarity_maps=comp_maps,
                map_synergy={},
            )

        hl = max(30.0, self.cfg.decay.teammate_synergy_days)
        ref_dt = st.last_decay_dt or st.last_played_utc
        dt_days = max(0.0, (as_of - ref_dt).total_seconds() / 86400.0)
        decay_f = math.pow(2.0, -dt_days / hl)
        eff_exp = st.effective_experience * decay_f
        familiarity = 1.0 - math.exp(-eff_exp / max(1.0, self.cfg.synergy_tau))

        num = st.opp_adj_resid_num * decay_f
        den = st.opp_adj_resid_den * decay_f
        k_prior = float(self.cfg.synergy_shrink_k)
        syn_mean = num / (den + k_prior)
        syn_std = 0.25 / math.sqrt(1.0 + den / 2.0)

        if st.shared_maps < 4:
            label = "unknown"
        elif syn_mean >= 0.025:
            label = "positive"
        elif syn_mean <= -0.025:
            label = "negative"
        else:
            label = "neutral"

        sep_days = max(0.0, (as_of - st.last_played_utc).total_seconds() / 86400.0)
        cur_stint = (
            max(0.0, (st.last_played_utc - st.current_stint_start).total_seconds() / 86400.0)
            if st.current_stint_start is not None
            else 0.0
        )
        hist_days = st.historical_active_days + cur_stint
        is_reunion = st.reunion_events > 0 or (sep_days >= 45.0 and st.shared_maps >= 5)

        map_syn: dict[str, dict[str, float]] = {}
        for mname, mcnt in st.map_counts.items():
            m_num = st.map_resid_num.get(mname, 0.0) * decay_f
            m_den = st.map_resid_den.get(mname, 0.0) * decay_f
            map_syn[mname] = {
                "shared_maps": float(mcnt),
                "synergy": round(m_num / (m_den + 5.0), 4),
            }

        return SynergyEdgeView(
            player_a=k[0],
            player_b=k[1],
            shared_series=st.shared_series,
            shared_maps=st.shared_maps,
            current_stint_days=cur_stint,
            historical_days=hist_days,
            effective_experience=eff_exp,
            familiarity=familiarity,
            opp_adj_synergy=syn_mean,
            synergy_std=syn_std,
            synergy_label=label,
            shared_teams=sorted(st.shared_teams),
            last_played_utc=st.last_played_utc.isoformat().replace("+00:00", "Z"),
            separation_days=sep_days,
            is_reunion=is_reunion,
            same_igl_maps=st.same_igl_maps,
            same_coach_maps=st.same_coach_maps,
            competitive_familiarity_maps=st.competitive_familiarity_maps,
            map_synergy=map_syn,
        )

    def analyze_lineup(
        self,
        lineup: list[str],
        as_of_utc: datetime,
        *,
        igl_id: str | None = None,
        map_name: str | None = None,
    ) -> LineupSynergyAnalysis:
        clean = list(dict.fromkeys(p for p in lineup if p))
        edges: list[SynergyEdgeView] = []
        edge_by_pair: dict[tuple[str, str], SynergyEdgeView] = {}
        for i in range(len(clean)):
            for j in range(i + 1, len(clean)):
                ev = self.view_edge(clean[i], clean[j], as_of_utc)
                edges.append(ev)
                edge_by_pair[(clean[i], clean[j])] = ev
                edge_by_pair[(clean[j], clean[i])] = ev

        if not edges:
            return LineupSynergyAnalysis(
                score=50.0,
                mean_familiarity=0.0,
                min_pair_familiarity=0.0,
                mean_opp_adj_synergy=0.0,
                best_triad_familiarity=0.0,
                igl_star_familiarity=0.0,
                igl_star_synergy=0.0,
                reunion_pair_count=0,
                reunion_bonus=0.0,
                low_rank_latent_synergy=0.0,
                pair_edges=[],
                map_specific_synergy=0.0,
            )

        mean_fam = sum(e.familiarity for e in edges) / len(edges)
        min_fam = min(e.familiarity for e in edges)
        mean_syn = sum(e.opp_adj_synergy for e in edges) / len(edges)
        reunion_cnt = sum(1 for e in edges if e.is_reunion)
        reunion_bonus = sum(
            0.04 * e.familiarity * max(0.0, 0.5 + e.opp_adj_synergy) for e in edges if e.is_reunion
        ) / max(1, len(edges))

        # Best 3-player core triad familiarity
        best_triad = 0.0
        if len(clean) >= 3:
            for i in range(len(clean)):
                for j in range(i + 1, len(clean)):
                    for k in range(j + 1, len(clean)):
                        tri = (
                            edge_by_pair[(clean[i], clean[j])].familiarity
                            + edge_by_pair[(clean[i], clean[k])].familiarity
                            + edge_by_pair[(clean[j], clean[k])].familiarity
                        ) / 3.0
                        if tri > best_triad:
                            best_triad = tri

        # IGL-centric star graph
        if igl_id and igl_id in clean and len(clean) >= 2:
            igl_edges = [edge_by_pair[(igl_id, p)] for p in clean if p != igl_id]
            igl_fam = sum(e.familiarity for e in igl_edges) / len(igl_edges)
            igl_syn = sum(e.opp_adj_synergy for e in igl_edges) / len(igl_edges)
        else:
            igl_fam = mean_fam
            igl_syn = mean_syn

        # Low-rank regularized pairwise interaction
        latent_terms = []
        for i in range(len(clean)):
            for j in range(i + 1, len(clean)):
                va = self._latent.get(clean[i])
                vb = self._latent.get(clean[j])
                if va is not None and vb is not None:
                    latent_terms.append(float(np.dot(va, vb)))
        low_rank = float(np.mean(latent_terms)) if latent_terms else 0.0

        # Map-specific synergy across pairs
        if map_name:
            m_syns = [e.map_synergy.get(map_name, {}).get("synergy", 0.0) for e in edges]
            map_syn = sum(m_syns) / len(m_syns)
        else:
            map_syn = 0.0

        score_raw = (
            42.0
            + 28.0 * mean_fam
            + 8.0 * best_triad
            + 65.0 * mean_syn
            + 25.0 * low_rank
            + 12.0 * reunion_bonus
        )
        score = max(10.0, min(98.0, score_raw))
        return LineupSynergyAnalysis(
            score=score,
            mean_familiarity=mean_fam,
            min_pair_familiarity=min_fam,
            mean_opp_adj_synergy=mean_syn,
            best_triad_familiarity=best_triad,
            igl_star_familiarity=igl_fam,
            igl_star_synergy=igl_syn,
            reunion_pair_count=reunion_cnt,
            reunion_bonus=reunion_bonus,
            low_rank_latent_synergy=low_rank,
            pair_edges=edges,
            map_specific_synergy=map_syn,
        )


__all__ = [
    "LineupSynergyAnalysis",
    "SynergyEdgeState",
    "SynergyEdgeView",
    "SynergyGraph",
]
