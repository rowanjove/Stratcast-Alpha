"""Multi-factor historical match weighting: w_total = w_time * w_roster * w_map * w_patch * w_context."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime

from stratcast.core.map_pools import MAP_POOL_ERAS, get_map_pool_era
from stratcast.features.decay import WeightingConfig, age_days, exp_decay_weight

_ERA_INDEX_BY_ID: dict[str, int] = {era.era_id: idx for idx, era in enumerate(MAP_POOL_ERAS)}
_REWORKED_MAPS: frozenset[str] = frozenset({"Dust2", "Inferno", "Overpass", "Train", "Cache"})
_TIER_IMPORTANCE: dict[str, float] = {"S": 1.0, "A": 0.85, "B": 0.65, "C": 0.45, "Q": 0.60}


@dataclass(frozen=True, slots=True)
class MatchWeightBreakdown:
    """Transparent decomposition of a historical match's relevance weight."""

    age_days: float
    w_time: float
    w_roster: float
    w_map: float
    w_patch: float
    w_context: float
    w_total: float
    roster_sim_a: float
    roster_sim_b: float
    igl_changed_a: bool
    igl_changed_b: bool
    same_era: bool


def _team_roster_retention(
    cur_lineup: Collection[str],
    hist_lineup: Collection[str],
    cur_igl: Collection[str],
    cfg: WeightingConfig,
    core_shares: dict[str, float] | None = None,
) -> tuple[float, float, bool]:
    """Return `(factor, raw_similarity, igl_changed)` for a single team without double-penalizing."""
    if not cur_lineup or not hist_lineup:
        return cfg.missing_roster_weight**0.5, 0.5, False
    cur_set = set(cur_lineup)
    hist_set = set(hist_lineup)
    shared = cur_set & hist_set
    overlap = len(shared)
    denom = float(max(5, len(cur_set), len(hist_set)))
    sim = min(1.0, overlap / denom)

    if overlap == 0:
        return cfg.zero_overlap_floor**0.5, 0.0, bool(cur_igl)

    if cfg.roster_mode == "roster_intelligence" and core_shares:
        tot_w = sum(core_shares.get(p, 0.2) for p in cur_set)
        ret_w = sum(core_shares.get(p, 0.2) for p in shared)
        sim = min(1.0, ret_w / max(1e-6, tot_w))

    factor = sim
    igl_changed = bool(cur_igl) and not bool(set(cur_igl) & hist_set)

    if cfg.roster_mode == "role_core_weighted":
        if overlap < 3:
            factor *= cfg.core_break_factor
        if igl_changed:
            factor *= cfg.igl_change_factor
        if len(cur_set) < 5 or len(hist_set) < 5:
            factor *= cfg.standin_factor
    elif cfg.roster_mode == "roster_intelligence":
        # Non-redundant bounded adjustments anchored on core-value retention
        if overlap < 3:
            factor = 0.70 * factor + 0.30 * (factor * cfg.core_break_factor)
        if igl_changed:
            factor *= 0.5 * (1.0 + cfg.igl_change_factor)
        if len(cur_set) < 5 or len(hist_set) < 5:
            factor *= cfg.standin_factor

    return max(cfg.zero_overlap_floor**0.5, factor), sim, igl_changed


def compute_roster_weight(
    *,
    cur_lineup_a: Collection[str],
    cur_lineup_b: Collection[str],
    hist_lineup_a: Collection[str],
    hist_lineup_b: Collection[str],
    cur_igl_a: Collection[str] = (),
    cur_igl_b: Collection[str] = (),
    core_shares_a: dict[str, float] | None = None,
    core_shares_b: dict[str, float] | None = None,
    cfg: WeightingConfig | None = None,
) -> tuple[float, float, float, bool, bool]:
    """Compute joint two-team roster continuity weight and per-team retention diagnostics."""
    wcfg = cfg or WeightingConfig()
    fa, sim_a, igl_a = _team_roster_retention(cur_lineup_a, hist_lineup_a, cur_igl_a, wcfg, core_shares_a)
    fb, sim_b, igl_b = _team_roster_retention(cur_lineup_b, hist_lineup_b, cur_igl_b, wcfg, core_shares_b)
    if not cur_lineup_a or not hist_lineup_a or not cur_lineup_b or not hist_lineup_b:
        w_ros = max(wcfg.zero_overlap_floor, fa * fb)
    elif sim_a == 0.0 or sim_b == 0.0:
        w_ros = wcfg.zero_overlap_floor
    else:
        w_ros = max(wcfg.zero_overlap_floor, min(1.0, fa * fb))
    return float(w_ros), float(sim_a), float(sim_b), igl_a, igl_b


def compute_map_weight(
    *,
    hist_map: str | None,
    target_map: str | None,
    active_maps_as_of: Collection[str],
    same_era: bool,
    cfg: WeightingConfig | None = None,
) -> float:
    """Compute map relevance weight: exact match for map-level, or pool/rework relevance for global."""
    wcfg = cfg or WeightingConfig()
    if target_map is not None:
        if hist_map != target_map:
            return 0.0
        return 1.0 if same_era or target_map not in _REWORKED_MAPS else wcfg.map_rework_factor
    if not hist_map:
        return 1.0
    w = 1.0 if hist_map in active_maps_as_of else wcfg.inactive_map_weight
    if not same_era and hist_map in _REWORKED_MAPS:
        w *= wcfg.map_rework_factor
    return float(w)


def compute_patch_weight(
    *,
    hist_era_id: str | None,
    target_era_id: str | None,
    cfg: WeightingConfig | None = None,
) -> tuple[float, bool]:
    """Compute patch / Active Duty era weight."""
    wcfg = cfg or WeightingConfig()
    if not hist_era_id or not target_era_id:
        return 1.0, True
    same = hist_era_id == target_era_id
    if not wcfg.enable_patch_weight or same:
        return 1.0, same
    idx_h = _ERA_INDEX_BY_ID.get(hist_era_id)
    idx_t = _ERA_INDEX_BY_ID.get(target_era_id)
    if idx_h is None or idx_t is None:
        return wcfg.prev_era_factor, False
    dist = abs(idx_t - idx_h)
    if dist <= 1:
        return wcfg.prev_era_factor, False
    return wcfg.older_era_factor, False


def compute_context_weight(
    *,
    hist_lan: bool,
    target_lan: bool,
    hist_bo: int,
    target_bo: int,
    hist_tier: str = "S",
    cfg: WeightingConfig | None = None,
) -> float:
    """Compute match context alignment weight across LAN/Online, BO format, and event tier."""
    wcfg = cfg or WeightingConfig()
    w_surf = 1.0 if hist_lan == target_lan else wcfg.cross_surface_weight
    same_bo_bucket = (hist_bo == 1 and target_bo == 1) or (hist_bo >= 3 and target_bo >= 3)
    w_bo = 1.0 if same_bo_bucket else wcfg.cross_bo_weight
    w_tier = _TIER_IMPORTANCE.get(str(hist_tier or "S").upper(), 0.70)
    return float(w_surf * w_bo * w_tier)


def resolve_era_id(dt: datetime) -> str | None:
    try:
        return get_map_pool_era(dt).era_id
    except Exception:
        return None


def compute_match_weight(
    *,
    event_dt: datetime,
    as_of_utc: datetime,
    half_life_days: float,
    cur_lineup_a: Collection[str],
    cur_lineup_b: Collection[str],
    hist_lineup_a: Collection[str],
    hist_lineup_b: Collection[str],
    cur_igl_a: Collection[str] = (),
    cur_igl_b: Collection[str] = (),
    hist_map: str | None = None,
    target_map: str | None = None,
    active_maps_as_of: Collection[str] = (),
    hist_era_id: str | None = None,
    target_era_id: str | None = None,
    hist_lan: bool = True,
    target_lan: bool = True,
    hist_bo: int = 3,
    target_bo: int = 3,
    hist_tier: str = "S",
    cfg: WeightingConfig | None = None,
) -> MatchWeightBreakdown:
    """Compute full decomposed multi-factor relevance weight for one historical observation."""
    wcfg = cfg or WeightingConfig()
    age = age_days(event_dt, as_of_utc)
    w_time = exp_decay_weight(age, half_life_days)
    w_roster, sim_a, sim_b, igl_a, igl_b = compute_roster_weight(
        cur_lineup_a=cur_lineup_a,
        cur_lineup_b=cur_lineup_b,
        hist_lineup_a=hist_lineup_a,
        hist_lineup_b=hist_lineup_b,
        cur_igl_a=cur_igl_a,
        cur_igl_b=cur_igl_b,
        cfg=wcfg,
    )
    w_patch, same_era = compute_patch_weight(
        hist_era_id=hist_era_id,
        target_era_id=target_era_id,
        cfg=wcfg,
    )
    w_map = compute_map_weight(
        hist_map=hist_map,
        target_map=target_map,
        active_maps_as_of=active_maps_as_of,
        same_era=same_era,
        cfg=wcfg,
    )
    w_ctx = compute_context_weight(
        hist_lan=hist_lan,
        target_lan=target_lan,
        hist_bo=hist_bo,
        target_bo=target_bo,
        hist_tier=hist_tier,
        cfg=wcfg,
    )
    w_tot = w_time * w_roster * w_map * w_patch * w_ctx
    return MatchWeightBreakdown(
        age_days=round(age, 3),
        w_time=w_time,
        w_roster=w_roster,
        w_map=w_map,
        w_patch=w_patch,
        w_context=w_ctx,
        w_total=w_tot,
        roster_sim_a=sim_a,
        roster_sim_b=sim_b,
        igl_changed_a=igl_a,
        igl_changed_b=igl_b,
        same_era=same_era,
    )


__all__ = [
    "MatchWeightBreakdown",
    "compute_context_weight",
    "compute_map_weight",
    "compute_match_weight",
    "compute_patch_weight",
    "compute_roster_weight",
    "resolve_era_id",
]
