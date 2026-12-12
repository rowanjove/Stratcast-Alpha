"""Margin-of-Victory Glicko-2 rating engine (global core + empirical Bayes map ratings)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

GLICKO_SCALE = 173.7178
DEFAULT_MU = 1500.0
DEFAULT_PHI = 220.0
DEFAULT_SIGMA = 0.06
SYSTEM_TAU = 0.5


def mov_score(rounds_a: int, rounds_b: int, winner_slot: int | None = None) -> float:
    """Convert CS2 map round differential into continuous Margin-of-Victory score in (0, 1)."""
    diff = max(-13, min(13, int(rounds_a) - int(rounds_b)))
    s = 1.0 / (1.0 + math.exp(-0.16 * diff))
    if winner_slot == 1:
        return max(0.53, s)
    if winner_slot == 2:
        return min(0.47, s)
    return s


@dataclass(slots=True)
class GlickoState:
    mu: float = DEFAULT_MU
    phi: float = DEFAULT_PHI
    sigma: float = DEFAULT_SIGMA
    last_match_utc: datetime | None = None

    def copy(self) -> GlickoState:
        return GlickoState(
            mu=self.mu,
            phi=self.phi,
            sigma=self.sigma,
            last_match_utc=self.last_match_utc,
        )

    def inflate_for_inactivity(self, current_utc: datetime, idle_phi_per_day: float = 3.5) -> float:
        """Return effective rating deviation after time-elapsed inactivity inflation."""
        if self.last_match_utc is None:
            return self.phi
        days = max(0.0, (current_utc - self.last_match_utc).total_seconds() / 86400.0)
        return min(350.0, math.sqrt(self.phi * self.phi + days * idle_phi_per_day * idle_phi_per_day))


def _g(phi_scaled: float) -> float:
    return 1.0 / math.sqrt(1.0 + 3.0 * (phi_scaled * phi_scaled) / (math.pi * math.pi))


def _E(mu_s: float, mu_opp_s: float, phi_opp_s: float) -> float:
    return 1.0 / (1.0 + math.exp(-_g(phi_opp_s) * (mu_s - mu_opp_s)))


def update_glicko2_pair(
    state_a: GlickoState,
    state_b: GlickoState,
    score_a: float,
    match_utc: datetime,
    *,
    event_weight: float = 1.0,
) -> tuple[GlickoState, GlickoState]:
    """Update a pair of Glicko-2 states from a single match/map observation."""
    if event_weight <= 0.0:
        return state_a.copy(), state_b.copy()

    phi_a_eff = state_a.inflate_for_inactivity(match_utc)
    phi_b_eff = state_b.inflate_for_inactivity(match_utc)

    new_a = _single_update(state_a.mu, phi_a_eff, state_a.sigma, state_b.mu, phi_b_eff, score_a, event_weight, match_utc)
    new_b = _single_update(state_b.mu, phi_b_eff, state_b.sigma, state_a.mu, phi_a_eff, 1.0 - score_a, event_weight, match_utc)
    return new_a, new_b


def _single_update(
    mu: float,
    phi: float,
    sigma: float,
    opp_mu: float,
    opp_phi: float,
    score: float,
    weight: float,
    match_utc: datetime,
) -> GlickoState:
    mu_s = (mu - DEFAULT_MU) / GLICKO_SCALE
    phi_s = phi / GLICKO_SCALE
    opp_mu_s = (opp_mu - DEFAULT_MU) / GLICKO_SCALE
    opp_phi_s = opp_phi / GLICKO_SCALE

    g_opp = _g(opp_phi_s)
    e_val = _E(mu_s, opp_mu_s, opp_phi_s)
    w_eff = max(0.05, min(2.0, weight))

    v_inv = w_eff * (g_opp * g_opp) * e_val * (1.0 - e_val)
    v = 1.0 / max(1e-9, v_inv)
    delta = v * w_eff * g_opp * (score - e_val)

    # Volatility update (Illinois algorithm)
    a = math.log(sigma * sigma)
    tau2 = SYSTEM_TAU * SYSTEM_TAU

    def f_vol(x: float) -> float:
        ex = math.exp(x)
        num = ex * (delta * delta - phi_s * phi_s - v - ex)
        den = 2.0 * (phi_s * phi_s + v + ex) ** 2
        return (num / den) - ((x - a) / tau2)

    A = a
    if delta * delta > phi_s * phi_s + v:
        B = math.log(delta * delta - phi_s * phi_s - v)
    else:
        k = 1
        while f_vol(a - k * SYSTEM_TAU) < 0 and k < 30:
            k += 1
        B = a - k * SYSTEM_TAU

    fA = f_vol(A)
    fB = f_vol(B)
    for _ in range(30):
        if abs(B - A) <= 1e-6:
            break
        C = A + (A - B) * fA / (fB - fA) if abs(fB - fA) > 1e-12 else 0.5 * (A + B)
        fC = f_vol(C)
        if fC * fB <= 0.0:
            A = B
            fA = fB
        else:
            fA /= 2.0
        B = C
        fB = fC

    new_sigma = max(0.02, min(0.15, math.exp(A / 2.0)))
    phi_star = math.sqrt(phi_s * phi_s + new_sigma * new_sigma)
    new_phi_s = 1.0 / math.sqrt(1.0 / (phi_star * phi_star) + 1.0 / v)
    new_mu_s = mu_s + new_phi_s * new_phi_s * w_eff * g_opp * (score - e_val)

    return GlickoState(
        mu=new_mu_s * GLICKO_SCALE + DEFAULT_MU,
        phi=max(45.0, min(350.0, new_phi_s * GLICKO_SCALE)),
        sigma=new_sigma,
        last_match_utc=match_utc,
    )


class MapGlickoTracker:
    """Tracks per-core, per-map Glicko-2 ratings with 90-day half-life shrinkage."""

    def __init__(self, kappa_map: float = 6.0, half_life_days: float = 90.0) -> None:
        self.kappa_map = kappa_map
        self.half_life_days = half_life_days
        self.raw_ratings: dict[tuple[str, str], GlickoState] = {}
        self.map_history: dict[tuple[str, str], list[datetime]] = {}
        self.series_counts: dict[str, int] = {}

    def record_series_appearance(self, core_id: str) -> None:
        self.series_counts[core_id] = self.series_counts.get(core_id, 0) + 1

    def update_map(
        self,
        core_a: str,
        core_b: str,
        map_name: str,
        score_a: float,
        match_utc: datetime,
        *,
        event_weight: float = 1.0,
    ) -> None:
        if event_weight <= 0.0:
            return
        sa = self.raw_ratings.get((core_a, map_name), GlickoState())
        sb = self.raw_ratings.get((core_b, map_name), GlickoState())
        new_a, new_b = update_glicko2_pair(sa, sb, score_a, match_utc, event_weight=event_weight)
        self.raw_ratings[(core_a, map_name)] = new_a
        self.raw_ratings[(core_b, map_name)] = new_b
        self.map_history.setdefault((core_a, map_name), []).append(match_utc)
        self.map_history.setdefault((core_b, map_name), []).append(match_utc)

    def effective_sample_size(self, core_id: str, map_name: str, as_of_utc: datetime) -> float:
        dates = self.map_history.get((core_id, map_name))
        if not dates:
            return 0.0
        decay = math.log(2.0) / self.half_life_days
        total = 0.0
        for dt in dates:
            days = max(0.0, (as_of_utc - dt).total_seconds() / 86400.0)
            if days <= 540.0:
                total += math.exp(-days * decay)
        return total

    def shrunk_map_rating(
        self,
        core_id: str,
        map_name: str,
        global_state: GlickoState,
        as_of_utc: datetime,
    ) -> tuple[float, float, float]:
        """Return `(shrunk_mu, effective_phi, effective_n)` guarding 0-sample perma-bans."""
        n_eff = self.effective_sample_size(core_id, map_name, as_of_utc)
        n_series = self.series_counts.get(core_id, 0)
        raw = self.raw_ratings.get((core_id, map_name))

        # Explicit unfamiliarity penalty if team played >=6 series and never played this map
        delta_unfamiliar = 45.0 if (n_series >= 6 and n_eff < 0.25) else 0.0
        prior_mu = global_state.mu - delta_unfamiliar

        if raw is None or n_eff <= 0.0:
            return prior_mu, 280.0, 0.0

        w = n_eff / (n_eff + self.kappa_map)
        shrunk_mu = w * raw.mu + (1.0 - w) * prior_mu
        raw_phi = raw.inflate_for_inactivity(as_of_utc)
        eff_phi = math.sqrt(w * raw_phi * raw_phi + (1.0 - w) * (260.0 * 260.0))
        return shrunk_mu, eff_phi, n_eff
