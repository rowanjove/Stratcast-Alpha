"""Player Value Index (PVI): Time-decayed MOV Plackett-Luce, CS2-RAPM, VORP, and verified micro-stats."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
from openskill.models import PlackettLuce, PlackettLuceRating
from scipy.linalg import cho_factor, cho_solve

from stratcast.core.clock import ensure_utc, parse_utc
from stratcast.roster.config import RosterIntelligenceConfig

# Verified micro-stat fields that may arrive in player_stats_snapshots (never fabricated).
BOXSCORE_METRICS: tuple[str, ...] = (
    "rating",
    "adr",
    "kast",
    "kd_ratio",
    "opening_kill_ratio",
    "multi_kill_rate",
    "clutch_win_rate",
)
DEEP_TELEMETRY_METRICS: tuple[str, ...] = (
    "kpr",
    "dpr",
    "trade_rate",
    "impact_kills",
    "wpa",
    "utility_score",
    "econ_efficiency",
    "ct_rating",
    "t_rating",
)


@dataclass(slots=True)
class PlayerMatchObs:
    dt: datetime
    map_name: str
    won: bool
    rdiff: float
    opp_expected: float
    opp_strength: float
    ct_wr: float
    t_wr: float
    lan_flag: bool
    tier_weight: float
    residual: float
    dt_days: float = 0.0


@dataclass(slots=True)
class PlayerStatsRecord:
    source_name: str
    rating_version: str
    window_label: str
    maps_played: int
    published_at_utc: datetime
    metrics: dict[str, float | None]
    map_stats: dict[str, Any]


@dataclass(slots=True)
class PlayerValueAssessment:
    player_id: str
    pvi_score: float              # 0-100 composite interpretable score
    pvi_logit: float              # Centered around 0.0 (approx team logit contribution scale)
    openskill_mu: float
    openskill_sigma: float
    openskill_ordinal: float
    rapm_mu: float
    rapm_sigma: float
    vorp: float                   # Value Over Replacement Player (same role or active pool)
    replacement_baseline: float
    recent_form_21d: float        # Opponent-adjusted residual
    medium_form_30d: float
    long_term_180d: float
    consistency_std: float
    floor_p10: float
    career_slope_180d: float
    lan_vs_online_delta: float
    ct_residual: float
    t_residual: float
    map_residuals: dict[str, dict[str, float]]
    maps_played: int
    days_since_last_match: float | None
    is_comeback: bool
    comeback_rust_penalty: float
    data_tier: str                # full_telemetry | boxscore_verified | outcome_rapm_only | cold_start
    rating_version: str | None
    verified_micro_stats: dict[str, float | None]
    available_metrics: list[str]
    missing_metrics: list[str]
    confidence: float             # 0..1

    def to_dict(self) -> dict[str, Any]:
        return {
            "player_id": self.player_id,
            "pvi_score": round(self.pvi_score, 2),
            "pvi_logit": round(self.pvi_logit, 4),
            "openskill_mu": round(self.openskill_mu, 3),
            "openskill_sigma": round(self.openskill_sigma, 3),
            "openskill_ordinal": round(self.openskill_ordinal, 3),
            "rapm_mu": round(self.rapm_mu, 4),
            "rapm_sigma": round(self.rapm_sigma, 4),
            "vorp": round(self.vorp, 4),
            "replacement_baseline": round(self.replacement_baseline, 4),
            "recent_form_21d": round(self.recent_form_21d, 4),
            "medium_form_30d": round(self.medium_form_30d, 4),
            "long_term_180d": round(self.long_term_180d, 4),
            "consistency_std": round(self.consistency_std, 4),
            "floor_p10": round(self.floor_p10, 4),
            "career_slope_180d": round(self.career_slope_180d, 4),
            "lan_vs_online_delta": round(self.lan_vs_online_delta, 4),
            "ct_residual": round(self.ct_residual, 4),
            "t_residual": round(self.t_residual, 4),
            "map_residuals": self.map_residuals,
            "maps_played": self.maps_played,
            "days_since_last_match": (
                round(self.days_since_last_match, 1) if self.days_since_last_match is not None else None
            ),
            "is_comeback": self.is_comeback,
            "comeback_rust_penalty": round(self.comeback_rust_penalty, 4),
            "data_tier": self.data_tier,
            "rating_version": self.rating_version,
            "verified_micro_stats": self.verified_micro_stats,
            "available_metrics": self.available_metrics,
            "missing_metrics": self.missing_metrics,
            "confidence": round(self.confidence, 3),
        }


class PlayerValueTracker:
    """PIT-strict player value estimator combining Bayesian Plackett-Luce + decayed RAPM + verified stats."""

    def __init__(self, cfg: RosterIntelligenceConfig | None = None) -> None:
        self.cfg = cfg or RosterIntelligenceConfig()
        self.pl_model = PlackettLuce(mu=25.0, sigma=25.0 / 3.0, tau=25.0 / 300.0)
        self.pl_ratings: dict[str, PlackettLuceRating] = {}
        self.last_match_dt: dict[str, datetime] = {}
        self.prev_gap_days: dict[str, float] = {}
        self.obs: dict[str, list[PlayerMatchObs]] = {}
        self.verified_stats: dict[str, list[PlayerStatsRecord]] = {}

        # Incremental exponentially-decayed RAPM normal equations:
        #   A = sum_i w_i x_i x_i^T, b = sum_i w_i x_i y_i
        # Scaled by 2^(-delta_days / H_long) whenever time advances so past matches decay smoothly.
        self._p_to_idx: dict[str, int] = {}
        self._idx_to_p: list[str] = []
        self._cap = 256
        self._A = np.zeros((self._cap, self._cap), dtype=np.float64)
        self._b = np.zeros(self._cap, dtype=np.float64)
        self._rapm_last_dt: datetime | None = None
        self._rapm_last_solved_dt: datetime | None = None
        self._rapm_dirty: bool = False
        self._rapm_updates_since_solve: int = 0
        self._rapm_mu: dict[str, float] = {}
        self._rapm_sigma: dict[str, float] = {}
        self.rapm_solve_epoch: int = 0
        # O(1) incremental exponentially-decayed accumulators per player
        # tuple: [last_dt, w21_n, w21_d, w30_n, w30_d, w180_n, w180_d, lan_n, lan_d, onl_n, onl_d, ct_s, ct_c, t_s, t_c]
        self._inc: dict[str, list[Any]] = {}
        # (player_id, map_name) -> [last_dt, num, den, count]
        self._map_inc: dict[tuple[str, str], list[Any]] = {}

    def _ensure_player_idx(self, pid: str) -> int:
        idx = self._p_to_idx.get(pid)
        if idx is not None:
            return idx
        idx = len(self._idx_to_p)
        if idx >= self._cap:
            new_cap = self._cap * 2
            new_A = np.zeros((new_cap, new_cap), dtype=np.float64)
            new_A[: self._cap, : self._cap] = self._A
            new_b = np.zeros(new_cap, dtype=np.float64)
            new_b[: self._cap] = self._b
            self._A = new_A
            self._b = new_b
            self._cap = new_cap
        self._p_to_idx[pid] = idx
        self._idx_to_p.append(pid)
        return idx

    def _decay_rapm_to(self, dt: datetime) -> None:
        if self._rapm_last_dt is None:
            self._rapm_last_dt = dt
            return
        delta_days = (dt - self._rapm_last_dt).total_seconds() / 86400.0
        if delta_days > 1e-4:
            factor = math.pow(2.0, -delta_days / max(30.0, self.cfg.decay.long_term_player_days))
            n = len(self._idx_to_p)
            if n > 0:
                self._A[:n, :n] *= factor
                self._b[:n] *= factor
            self._rapm_last_dt = dt
            self._rapm_dirty = True

    def solve_rapm(self, as_of_utc: datetime | None = None, *, force: bool = False) -> None:
        if not force:
            if not self._rapm_dirty:
                return
            if self._rapm_updates_since_solve < self.cfg.rapm_refresh_every and (
                as_of_utc is None
                or self._rapm_last_solved_dt is None
                or (as_of_utc - self._rapm_last_solved_dt).total_seconds() < 86400.0 * 7.0
            ):
                return
        if as_of_utc is not None:
            self._decay_rapm_to(ensure_utc(as_of_utc))
        n = len(self._idx_to_p)
        if n == 0:
            return
        lam = float(self.cfg.rapm_ridge_lambda)
        A_sub = self._A[:n, :n].copy()
        A_sub[np.diag_indices(n)] += lam
        b_sub = self._b[:n]
        try:
            c_fac, low = cho_factor(A_sub, lower=True, check_finite=False)
            beta = cho_solve((c_fac, low), b_sub, check_finite=False)
            # Fast diagonal posterior std approximation: 0.5 / sqrt(diag(A + lam I))
            diag_prec = np.maximum(1.0, np.diag(A_sub))
            sig = 0.5 / np.sqrt(diag_prec)
        except Exception:
            beta = np.linalg.lstsq(A_sub, b_sub, rcond=None)[0]
            sig = np.full(n, 0.25 / math.sqrt(lam), dtype=np.float64)

        self._rapm_mu = {self._idx_to_p[i]: float(beta[i]) for i in range(n)}
        self._rapm_sigma = {self._idx_to_p[i]: float(sig[i]) for i in range(n)}
        self._rapm_dirty = False
        self._rapm_updates_since_solve = 0
        self._rapm_last_solved_dt = as_of_utc or self._rapm_last_dt
        self.rapm_solve_epoch += 1

    def get_pl_rating(self, player_id: str, as_of_utc: datetime | None = None) -> PlackettLuceRating:
        base = self.pl_ratings.get(player_id)
        if base is None:
            return self.pl_model.rating(name=player_id)
        if as_of_utc is None or player_id not in self.last_match_dt:
            return base
        gap_days = max(0.0, (ensure_utc(as_of_utc) - self.last_match_dt[player_id]).total_seconds() / 86400.0)
        if gap_days <= 14.0:
            return base
        # Inactivity sigma inflation (capped at prior sigma 8.333)
        inflated_sig = min(
            self.pl_model.sigma,
            math.sqrt(base.sigma * base.sigma + (gap_days / 30.0) * (self.pl_model.tau * 6.0) ** 2),
        )
        return self.pl_model.rating(mu=base.mu, sigma=inflated_sig, name=player_id)

    def apply_verified_stats_row(self, row: dict[str, Any]) -> None:
        """Ingest a PIT-published `player_stats_snapshots` row without cross-version mixing."""
        pid = str(row["player_id"])
        pub = parse_utc(str(row["published_at_utc"]))
        metrics: dict[str, float | None] = {}
        for k in BOXSCORE_METRICS:
            val = row.get(k)
            metrics[k] = float(val) if val is not None else None
        raw_map = row.get("map_stats_json")
        map_stats: dict[str, Any] = {}
        if raw_map:
            try:
                parsed = json.loads(str(raw_map))
                if isinstance(parsed, dict):
                    map_stats = parsed
                    for dk in DEEP_TELEMETRY_METRICS:
                        if dk in parsed and parsed[dk] is not None:
                            metrics[dk] = float(parsed[dk])
            except Exception:
                map_stats = {}
        self.verified_stats.setdefault(pid, []).append(
            PlayerStatsRecord(
                source_name=str(row.get("source_name") or "unknown"),
                rating_version=str(row.get("rating_version") or "unknown"),
                window_label=str(row.get("window_label") or "recent_90d"),
                maps_played=int(row.get("maps_played") or 0),
                published_at_utc=pub,
                metrics=metrics,
                map_stats=map_stats,
            )
        )

    def update_from_map(
        self,
        *,
        dt: datetime,
        map_name: str,
        lineup1: list[str],
        lineup2: list[str],
        score1_mov: float,
        won1: bool,
        rdiff1: float,
        exp1: float,
        opp1_mu: float,
        opp2_mu: float,
        ct1_wr: float,
        t1_wr: float,
        ct2_wr: float,
        t2_wr: float,
        lan_flag: bool,
        tier_weight: float,
    ) -> None:
        dt_utc = ensure_utc(dt)
        if not lineup1 or not lineup2 or tier_weight <= 0.0:
            return

        # 1. Update Plackett-Luce with continuous Margin-of-Victory score & inactivity sigma inflation
        t1_r = []
        for pid in lineup1:
            if pid in self.last_match_dt:
                gap = max(0.0, (dt_utc - self.last_match_dt[pid]).total_seconds() / 86400.0)
                self.prev_gap_days[pid] = gap
            t1_r.append(self.get_pl_rating(pid, dt_utc))
        t2_r = []
        for pid in lineup2:
            if pid in self.last_match_dt:
                gap = max(0.0, (dt_utc - self.last_match_dt[pid]).total_seconds() / 86400.0)
                self.prev_gap_days[pid] = gap
            t2_r.append(self.get_pl_rating(pid, dt_utc))

        updated = self.pl_model.rate([t1_r, t2_r], scores=[float(score1_mov), float(1.0 - score1_mov)])
        for pid, r in zip(lineup1, updated[0], strict=True):
            self.pl_ratings[pid] = r
            self.last_match_dt[pid] = dt_utc
        for pid, r in zip(lineup2, updated[1], strict=True):
            self.pl_ratings[pid] = r
            self.last_match_dt[pid] = dt_utc

        # 2. Record per-player observations & O(1) incremental decayed accumulators
        res1 = (1.0 if won1 else 0.0) - float(exp1)
        res2 = -res1

        def _update_inc(pid: str, res_v: float, ct_wr_v: float, t_wr_v: float) -> None:
            st = self._inc.get(pid)
            if st is None:
                st = [dt_utc, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                self._inc[pid] = st
            else:
                delta_d = max(0.0, (dt_utc - st[0]).total_seconds() / 86400.0)
                if delta_d > 1e-4:
                    f21 = math.pow(2.0, -delta_d / self.cfg.decay.recent_firepower_days)
                    f30 = math.pow(2.0, -delta_d / self.cfg.decay.player_form_days)
                    f180 = math.pow(2.0, -delta_d / self.cfg.decay.long_term_player_days)
                    st[1] *= f21
                    st[2] *= f21
                    st[3] *= f30
                    st[4] *= f30
                    st[5] *= f180
                    st[6] *= f180
                    st[7] *= f180
                    st[8] *= f180
                    st[9] *= f180
                    st[10] *= f180
                    st[11] *= f180
                    st[12] *= f180
                    st[13] *= f180
                    st[14] *= f180
                    st[0] = dt_utc
            w_t = float(tier_weight)
            st[1] += w_t * res_v
            st[2] += w_t
            st[3] += w_t * res_v
            st[4] += w_t
            st[5] += w_t * res_v
            st[6] += w_t
            if lan_flag:
                st[7] += w_t * res_v
                st[8] += w_t
            else:
                st[9] += w_t * res_v
                st[10] += w_t
            if math.isfinite(ct_wr_v):
                st[11] += ct_wr_v - 0.52
                st[12] += 1.0
            if math.isfinite(t_wr_v):
                st[13] += t_wr_v - 0.48
                st[14] += 1.0

            mk = (pid, map_name)
            mst = self._map_inc.get(mk)
            if mst is None:
                self._map_inc[mk] = [dt_utc, res_v, 1.0, 1]
            else:
                md = max(0.0, (dt_utc - mst[0]).total_seconds() / 86400.0)
                if md > 1e-4:
                    fm = math.pow(2.0, -md / self.cfg.decay.map_skill_days)
                    mst[1] *= fm
                    mst[2] *= fm
                    mst[0] = dt_utc
                mst[1] += res_v
                mst[2] += 1.0
                mst[3] += 1

        dt_days_v = dt_utc.timestamp() / 86400.0
        for pid in lineup1:
            self.obs.setdefault(pid, []).append(
                PlayerMatchObs(
                    dt=dt_utc,
                    map_name=map_name,
                    won=won1,
                    rdiff=float(rdiff1),
                    opp_expected=float(exp1),
                    opp_strength=float(opp2_mu),
                    ct_wr=float(ct1_wr),
                    t_wr=float(t1_wr),
                    lan_flag=lan_flag,
                    tier_weight=float(tier_weight),
                    residual=res1,
                    dt_days=dt_days_v,
                )
            )
            _update_inc(pid, res1, float(ct1_wr), float(t1_wr))
        for pid in lineup2:
            self.obs.setdefault(pid, []).append(
                PlayerMatchObs(
                    dt=dt_utc,
                    map_name=map_name,
                    won=not won1,
                    rdiff=float(-rdiff1),
                    opp_expected=float(1.0 - exp1),
                    opp_strength=float(opp1_mu),
                    ct_wr=float(ct2_wr),
                    t_wr=float(t2_wr),
                    lan_flag=lan_flag,
                    tier_weight=float(tier_weight),
                    residual=res2,
                    dt_days=dt_days_v,
                )
            )
            _update_inc(pid, res2, float(ct2_wr), float(t2_wr))

        # 3. Incremental decayed RAPM update: target blends clipped round margin & map win residual
        self._decay_rapm_to(dt_utc)
        target_y = 0.65 * max(-1.0, min(1.0, float(rdiff1) / 13.0)) + 0.35 * (1.0 if won1 else -1.0)
        w_row = max(0.15, float(tier_weight)) * (5.0 / max(1.0, 0.5 * (len(lineup1) + len(lineup2))))
        idxs1 = [self._ensure_player_idx(pid) for pid in lineup1]
        idxs2 = [self._ensure_player_idx(pid) for pid in lineup2]
        # Rank-1 update A += w * x * x^T, b += w * x * target_y (x=+1 on T1, -1 on T2)
        for i in idxs1:
            self._b[i] += w_row * target_y
            for j in idxs1:
                self._A[i, j] += w_row
            for j in idxs2:
                self._A[i, j] -= w_row
        for i in idxs2:
            self._b[i] -= w_row * target_y
            for j in idxs2:
                self._A[i, j] += w_row
            for j in idxs1:
                self._A[i, j] -= w_row
        self._rapm_dirty = True
        self._rapm_updates_since_solve += 1
        if self._rapm_updates_since_solve >= self.cfg.rapm_refresh_every:
            self.solve_rapm(dt_utc)

    def role_replacement_baselines(
        self,
        as_of_utc: datetime,
        role_lookup: dict[str, str] | None = None,
    ) -> dict[str, float]:
        """Compute empirical 25th-percentile active-player replacement level per role (PIT)."""
        self.solve_rapm(as_of_utc)
        cutoff = ensure_utc(as_of_utc).timestamp() - 180.0 * 86400.0
        by_role: dict[str, list[float]] = {}
        all_vals: list[float] = []
        for pid, last_dt in self.last_match_dt.items():
            if last_dt.timestamp() < cutoff or len(self.obs.get(pid, ())) < 5:
                continue
            pl = self.get_pl_rating(pid, as_of_utc)
            rapm = self._rapm_mu.get(pid, 0.0)
            raw_val = 0.06 * (pl.mu - 25.0) + 1.4 * rapm
            all_vals.append(raw_val)
            rname = (role_lookup or {}).get(pid, "unknown")
            by_role.setdefault(rname, []).append(raw_val)
        global_rep = float(np.percentile(all_vals, 25)) if len(all_vals) >= 8 else -0.15
        out: dict[str, float] = {"unknown": global_rep, "global": global_rep}
        for rname, vals in by_role.items():
            out[rname] = float(np.percentile(vals, 25)) if len(vals) >= 6 else global_rep
        return out

    def assess_player(
        self,
        player_id: str,
        as_of_utc: datetime,
        *,
        role_hint: str = "unknown",
        replacement_baselines: dict[str, float] | None = None,
        target_map: str | None = None,
        fast_mode: bool = False,
    ) -> PlayerValueAssessment:
        as_of = ensure_utc(as_of_utc)
        if not fast_mode:
            self.solve_rapm(as_of)
        pl = self.get_pl_rating(player_id, as_of)
        pl_ord = float(pl.mu - 3.0 * pl.sigma)
        rapm_mu = float(self._rapm_mu.get(player_id, 0.0))
        rapm_sig = float(self._rapm_sigma.get(player_id, 0.25 / math.sqrt(self.cfg.rapm_ridge_lambda)))

        obs_list = self.obs.get(player_id, [])
        n_maps = len(obs_list)
        last_dt = self.last_match_dt.get(player_id)
        as_of_days = as_of.timestamp() / 86400.0
        days_since = (
            max(0.0, as_of_days - (last_dt.timestamp() / 86400.0)) if last_dt is not None else None
        )
        prev_gap = self.prev_gap_days.get(player_id, 0.0)
        recent_post_gap_maps = (
            sum(
                1
                for o in obs_list[-6:]
                if last_dt and (as_of_days - (o.dt_days if o.dt_days != 0.0 else o.dt.timestamp() / 86400.0)) <= 30.0
            )
            if prev_gap >= self.cfg.comeback_layoff_days
            else 99
        )
        is_comeback = bool(
            (days_since is not None and days_since >= self.cfg.comeback_layoff_days)
            or (prev_gap >= self.cfg.comeback_layoff_days and recent_post_gap_maps < 6)
        )
        rust_pen = 0.0
        if days_since is not None and days_since > 21.0:
            rust_pen = min(0.18, 0.0025 * (days_since - 21.0))
        elif is_comeback:
            rust_pen = 0.06

        # O(1) exponentially-decayed accumulators shifted to `as_of`
        inc = self._inc.get(player_id)
        if inc is not None:
            dt_gap = max(0.0, as_of_days - (inc[0].timestamp() / 86400.0))
            d21 = math.pow(2.0, -dt_gap / self.cfg.decay.recent_firepower_days)
            d30 = math.pow(2.0, -dt_gap / self.cfg.decay.player_form_days)
            d180 = math.pow(2.0, -dt_gap / self.cfg.decay.long_term_player_days)
            f_21 = (inc[1] * d21) / (inc[2] * d21 + 6.0)
            f_30 = (inc[3] * d30) / (inc[4] * d30 + 6.0)
            w_180 = inc[6] * d180
            f_180 = (inc[5] * d180) / (w_180 + 6.0)
            f_lan = (inc[7] * d180) / (inc[8] * d180 + 6.0)
            f_onl = (inc[9] * d180) / (inc[10] * d180 + 6.0)
            ct_res = (inc[11] * d180) / (inc[12] * d180 + 8.0)
            t_res = (inc[13] * d180) / (inc[14] * d180 + 8.0)
        else:
            f_21 = f_30 = f_180 = w_180 = f_lan = f_onl = ct_res = t_res = 0.0

        recent_obs = obs_list[-24:]
        recent_pts: list[tuple[float, float]] = []
        recent_res: list[float] = []
        for o in recent_obs:
            o_days = o.dt_days if o.dt_days != 0.0 else (o.dt.timestamp() / 86400.0)
            age_d = as_of_days - o_days
            if age_d <= 180.0:
                recent_res.append(o.residual)
                recent_pts.append((age_d, o.residual))
        if len(recent_res) >= 3:
            mean_r = sum(recent_res) / len(recent_res)
            cons_std = math.sqrt(sum((x - mean_r) ** 2 for x in recent_res) / len(recent_res))
            sorted_r = sorted(recent_res)
            floor_p10 = sorted_r[max(0, int(0.1 * (len(sorted_r) - 1)))]
        else:
            cons_std = 0.35
            floor_p10 = -0.35

        slope = 0.0
        if len(recent_pts) >= 8:
            n_pts = len(recent_pts)
            mean_t = sum(-p[0] / 90.0 for p in recent_pts) / n_pts
            mean_y = sum(p[1] for p in recent_pts) / n_pts
            num_s = sum(((-p[0] / 90.0) - mean_t) * (p[1] - mean_y) for p in recent_pts)
            den_s = sum(((-p[0] / 90.0) - mean_t) ** 2 for p in recent_pts)
            if den_s > 1e-6:
                slope = max(-0.4, min(0.4, num_s / den_s))

        map_residuals: dict[str, dict[str, float]] = {}
        if fast_mode and target_map:
            mst = self._map_inc.get((player_id, target_map))
            if mst is not None:
                mgap = max(0.0, as_of_days - (mst[0].timestamp() / 86400.0))
                fm = math.pow(2.0, -mgap / self.cfg.decay.map_skill_days)
                m_w = mst[2] * fm
                map_residuals[target_map] = {
                    "residual": round((mst[1] * fm) / (m_w + 6.0), 4),
                    "eff_samples": round(m_w, 2),
                    "maps": float(mst[3]),
                }
        elif not fast_mode:
            for (pid_k, mname), mst in self._map_inc.items():
                if pid_k != player_id:
                    continue
                mgap = max(0.0, as_of_days - (mst[0].timestamp() / 86400.0))
                fm = math.pow(2.0, -mgap / self.cfg.decay.map_skill_days)
                m_w = mst[2] * fm
                map_residuals[mname] = {
                    "residual": round((mst[1] * fm) / (m_w + 6.0), 4),
                    "eff_samples": round(m_w, 2),
                    "maps": float(mst[3]),
                }

        # Verified micro-stats (never fabricated!)
        v_list = self.verified_stats.get(player_id, ())
        latest_stat: PlayerStatsRecord | None = None
        if v_list:
            for r in reversed(v_list):
                if r.published_at_utc <= as_of:
                    latest_stat = r
                    break
        if fast_mode and latest_stat is None:
            micro = {}
            avail = []
            missing = []
            data_tier = "outcome_rapm_only" if n_maps >= 5 else "cold_start"
        else:
            micro = {}
            avail = []
            missing = []
            for k in BOXSCORE_METRICS + DEEP_TELEMETRY_METRICS:
                v = latest_stat.metrics.get(k) if latest_stat else None
                micro[k] = v
                if v is not None:
                    avail.append(k)
                else:
                    missing.append(k)

            if any(micro.get(k) is not None for k in ("wpa", "utility_score", "trade_rate")):
                data_tier = "full_telemetry"
            elif any(micro.get(k) is not None for k in ("rating", "adr", "kast")):
                data_tier = "boxscore_verified"
            elif n_maps >= 5:
                data_tier = "outcome_rapm_only"
            else:
                data_tier = "cold_start"

        # Composite PVI logit & VORP
        raw_val = 0.06 * (pl.mu - 25.0) + 1.4 * rapm_mu
        baselines = replacement_baselines or {"unknown": -0.15, "global": -0.15}
        rep = baselines.get(role_hint, baselines.get("global", -0.15))
        vorp = raw_val - rep

        # Optional verified boxscore adjustment (version-aware & bounded, never cross-version mixed)
        micro_adj = 0.0
        if latest_stat and micro.get("rating") is not None:
            r_val = float(micro["rating"] or 0.0)
            ver = latest_stat.rating_version.lower()
            if ver.startswith("leetify"):
                # Leetify rating is centered at 0.0 (stored either as [-0.15, +0.15] decimal or [-15, +15] percentage pts)
                r_rel = max(-0.3, min(0.3, r_val / 15.0)) if abs(r_val) > 0.25 else max(-0.3, min(0.3, r_val * 6.5))
            else:
                r_rel = max(-0.3, min(0.3, r_val - 1.0))
            micro_adj = 0.35 * r_rel

        pvi_logit = max(-1.5, min(1.5, raw_val + 0.5 * f_30 + 0.25 * f_180 + micro_adj - rust_pen))
        pvi_score = max(5.0, min(99.0, 50.0 + 28.0 * pvi_logit))
        conf = min(1.0, (w_180 / (w_180 + 8.0)) * (1.0 - 0.15 * float(data_tier == "cold_start")))

        return PlayerValueAssessment(
            player_id=player_id,
            pvi_score=pvi_score,
            pvi_logit=pvi_logit,
            openskill_mu=float(pl.mu),
            openskill_sigma=float(pl.sigma),
            openskill_ordinal=pl_ord,
            rapm_mu=rapm_mu,
            rapm_sigma=rapm_sig,
            vorp=vorp,
            replacement_baseline=rep,
            recent_form_21d=f_21,
            medium_form_30d=f_30,
            long_term_180d=f_180,
            consistency_std=cons_std,
            floor_p10=floor_p10,
            career_slope_180d=slope,
            lan_vs_online_delta=f_lan - f_onl,
            ct_residual=ct_res,
            t_residual=t_res,
            map_residuals=map_residuals,
            maps_played=n_maps,
            days_since_last_match=days_since,
            is_comeback=is_comeback,
            comeback_rust_penalty=rust_pen,
            data_tier=data_tier,
            rating_version=latest_stat.rating_version if latest_stat else None,
            verified_micro_stats=micro,
            available_metrics=avail,
            missing_metrics=missing,
            confidence=conf,
        )


__all__ = [
    "BOXSCORE_METRICS",
    "DEEP_TELEMETRY_METRICS",
    "PlayerMatchObs",
    "PlayerStatsRecord",
    "PlayerValueAssessment",
    "PlayerValueTracker",
]
