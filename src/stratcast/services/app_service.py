"""Unified application service layer powering Typer CLI, FastAPI, and Agent Skill."""

from __future__ import annotations

import json
import math
import re
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from stratcast.assets import AssetManager, LiquipediaMediaSyncer
from stratcast.backtest.engine import BacktestEngine
from stratcast.backtest.metrics import compute_classification_metrics
from stratcast.backtest.splitting import EvaluationSplitter
from stratcast.compute import ComputeCancelToken, DeviceManager, probe_hardware_capabilities
from stratcast.compute.device_manager import model_cuda_backend
from stratcast.core.clock import ensure_utc, format_utc, parse_utc, utc_now
from stratcast.core.config import StratcastConfig, load_config
from stratcast.core.errors import ErrorCode, StratcastError
from stratcast.core.map_pools import get_active_map_pool, get_map_pool_era, normalize_map_name
from stratcast.core.models import FreshnessStatus
from stratcast.features import (
    FEATURE_NAMES,
    FeatureEngine,
    compute_vif,
)
from stratcast.features.registry import (
    FEATURE_NAMES_V3,
    FEATURE_REGISTRY,
    FEATURE_SET_VERSION,
    H2H_FEATURE_NAMES,
    mask_features_to_neutral,
)
from stratcast.features.store import FeatureStore
from stratcast.ingest import (
    IngestPipeline,
    LiquipediaAdapter,
    TokenBucketLimiter,
    VrsGitAdapter,
    compute_freshness_status,
    import_local_json,
    normalize_entity_key,
)
from stratcast.ingest.agent_updater import AgentDataUpdater
from stratcast.ingest.disambiguate import reconcile_all_roster_tenures
from stratcast.intel import IntelAdjustmentService
from stratcast.live.engine import LiveIntelligenceEngine
from stratcast.models import (
    ModelArtifact,
    compute_time_decay_weights,
    create_model,
    fit_model_with_meta,
    load_artifact,
    save_artifact,
)
from stratcast.optimizer import optimize_pickem_saa, solve_playoff_128_trees
from stratcast.rules import (
    DoubleElimStageConfig,
    GslStageConfig,
    RoundRobinStageConfig,
    RuleOverrides,
    SingleElimStageConfig,
    SwissStageConfig,
    load_rule_preset,
)
from stratcast.rules.graph import build_stage_engine
from stratcast.rules.schema import StageConfig
from stratcast.services.bracket_service import BracketService
from stratcast.services.custom_tournament_service import CustomTournamentService
from stratcast.services.knowledge_service import KnowledgeService
from stratcast.services.model_lab_service import ModelLabService
from stratcast.services.pickem_service import PickemService
from stratcast.services.roster_service import RosterService
from stratcast.simulation import SimulationLockSpec, TournamentSimulator
from stratcast.storage.db import Database
from stratcast.storage.repository import StratcastRepository
from stratcast.storage.snapshots import export_parquet_snapshots
from stratcast.veto import (
    compute_ban_pick_logits,
    compute_sequential_veto_logits,
    compute_veto_map_distribution,
    fit_veto_choice_weights,
    get_veto_steps,
    mr12_round_score_distribution,
    predict_series_outcomes,
)

MODEL_ALIASES: dict[str, str] = {
    "CHAMPION": "CHAMPION",
    "M0": "M0_Random",
    "M0_RANDOM": "M0_Random",
    "M1": "M1_VRS",
    "M1_VRS": "M1_VRS",
    "M2": "M2_GlobalGlicko2",
    "M2_GLICKO": "M2_GlobalGlicko2",
    "M2_GLOBALGLICKO2": "M2_GlobalGlicko2",
    "M2B": "M2b_DynamicBradleyTerry",
    "M2B_DYNAMICBRADLEYTERRY": "M2b_DynamicBradleyTerry",
    "M3": "M3_RecentForm",
    "M3_RECENTFORM": "M3_RecentForm",
    "M4": "M4_MapContextGlicko",
    "M4_MAP": "M4_MapContextGlicko",
    "M4_MAPCONTEXTGLICKO": "M4_MapContextGlicko",
    "M4B": "M4b_JointTeamPlayerRating",
    "M4B_JOINTTEAMPLAYERRATING": "M4b_JointTeamPlayerRating",
    "M4C": "M4c_RosterInteractionBayesian",
    "M4C_ROSTERINTERACTIONBAYESIAN": "M4c_RosterInteractionBayesian",
    "M5": "M5_SymLogit",
    "M5_SYMLOGIT": "M5_SymLogit",
    "M5B": "M5b_ElasticNetLogit",
    "M5B_ELASTICNETLOGIT": "M5b_ElasticNetLogit",
    "M5C": "M5c_BayesianHierarchicalLogit",
    "M5C_BAYESIANHIERARCHICALLOGIT": "M5c_BayesianHierarchicalLogit",
    "M6": "M6_LightGBM",
    "M6_LIGHTGBM": "M6_LightGBM",
    "M7": "M7_DynamicEnsemble",
    "M7_DYNAMICENSEMBLE": "M7_DynamicEnsemble",
    "M8": "M8_XGBoost",
    "M8_XGBOOST": "M8_XGBoost",
    "M9": "M9_CatBoost",
    "M9_CATBOOST": "M9_CatBoost",
    "M10": "M10_TabM",
    "M10_TABM": "M10_TabM",
    "M11": "M11_RealMLP",
    "M11_REALMLP": "M11_RealMLP",
    "M12": "M12_StackedEnsemble",
    "M12_STACKEDENSEMBLE": "M12_StackedEnsemble",
}

LEGACY_MODELS = frozenset({
    "M0_Random", "M1_VRS", "M2_GlobalGlicko2", "M3_RecentForm", "M4_MapContextGlicko",
    "M5_SymLogit", "M6_LightGBM", "M7_DynamicEnsemble",
})
FEATURE_CONTRACT = "pit-v2"


CAL_ALIASES: dict[str, str] = {
    "beta": "symmetric_beta",
    "symmetric_beta": "symmetric_beta",
    "temperature": "temperature",
    "temp": "temperature",
    "platt": "platt",
    "isotonic": "isotonic",
    "symmetric_spline": "symmetric_spline",
    "sym_spline": "symmetric_spline",
    "spline": "symmetric_spline",
    "context_temp": "context_temp",
    "context_temperature": "context_temp",
    "hetero_temp": "context_temp",
    "shrunk_isotonic": "shrunk_isotonic",
    "blend_isotonic": "shrunk_isotonic",
    "auto_fine": "auto_fine",
    "auto_calibrated": "auto_fine",
    "fine": "auto_fine",
}


def resolve_model_id(raw: str) -> str:
    key = raw.strip().upper()
    if key in MODEL_ALIASES:
        return MODEL_ALIASES[key]
    for v in MODEL_ALIASES.values():
        if v.lower() == raw.strip().lower():
            return v
    raise StratcastError(ErrorCode.INVALID_RULE_PRESET, f"Unknown model_id: {raw}")


def resolve_calibrator_kind(raw: str) -> str:
    k = CAL_ALIASES.get(raw.strip().lower())
    if not k:
        raise StratcastError(ErrorCode.INVALID_RULE_PRESET, f"Unknown calibrator: {raw}")
    return k


def make_envelope(
    command: str,
    data: Any,
    *,
    meta: dict[str, Any] | None = None,
    error: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "ok": error is None,
        "command": command,
        "generated_at_utc": format_utc(utc_now()),
        "meta": meta or {},
        "data": None if error is not None else data,
        "error": error,
    }


def error_hint_for_code(code: str) -> str:
    hints = {
        "E1001": "Check network connection or pass --offline to query cached local SQLite data.",
        "E2001": "Verify spelling or inspect available entities via `stratcast events` or teams API.",
        "E3001": "Check configs/rules/*.yaml or pass valid rule preset identifier.",
        "E3002": "Inspect conflicting match locks or reset manual bracket overrides.",
        "E4001": "Run `stratcast train --model M5 --json` to train and save the model artifact.",
        "E4003": "Insufficient historical maps in database; sync more events first.",
        "E5001": "Ensure at most 2 teams locked in 3-0, 2 in 0-3, and 6 in Advance without duplicates.",
    }
    return hints.get(code, "Run `stratcast doctor --json` to inspect database and model diagnostics.")


class StratcastService:
    """Thread-safe stateless facade backed by SQLite + Parquet + Numba engines."""

    def __init__(
        self,
        config: StratcastConfig | None = None,
        db_path: Path | str | None = None,
    ) -> None:
        cfg = config or load_config()
        resolved_db = Path(db_path) if db_path is not None else cfg.db_path
        if resolved_db.resolve() != cfg.db_path.resolve():
            # A database override is an isolated profile, including all writable artifacts.
            cfg = cfg.model_copy(update={
                "data_dir": resolved_db.parent,
                "db_path": resolved_db,
                "snapshots_dir": resolved_db.parent / "snapshots",
                "external_dir": resolved_db.parent / "external",
                "models_dir": resolved_db.parent / "models",
                "cache_dir": resolved_db.parent / "cache",
                "runtime_dir": resolved_db.parent / "runtime",
            })
        self.config = cfg
        self.db = Database(resolved_db)
        self.db.init_schema()
        self.models_dir = self.config.models_dir
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir = self.config.cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.runtime_dir = self.config.runtime_dir
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self._pit_lock = threading.Lock()
        self._pairwise_build_lock = threading.Lock()
        self._pairwise_inflight: dict[tuple[Any, ...], threading.Event] = {}
        self._pairwise_stats: dict[str, int] = {"hits": 0, "misses": 0, "builds": 0}
        self._v1_state_cache: OrderedDict[tuple[Any, ...], tuple[float, Any]] = OrderedDict()
        self._artifact_cache: OrderedDict[tuple[Path, int, int], ModelArtifact] = OrderedDict()
        self._pit_cache: OrderedDict[tuple[Any, ...], tuple[float, Any, ModelArtifact | None, Any]] = OrderedDict()
        self._v2_cache: OrderedDict[tuple[Any, ...], tuple[float, Any]] = OrderedDict()
        self._pairwise_cache: OrderedDict[tuple[Any, ...], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = OrderedDict()
        self._veto_weights_cache: OrderedDict[tuple[Any, ...], dict[str, float]] = OrderedDict()
        self.assets = AssetManager(self.db, self.cache_dir)
        self.liquipedia_limiter = TokenBucketLimiter(self.config.ingest.liquipedia_min_interval_sec)
        self.media_syncer = LiquipediaMediaSyncer(self.db, self.assets)
        self.media_syncer.limiter = self.liquipedia_limiter
        self.custom_tournaments = CustomTournamentService(self.db, app_service=self)
        self.model_lab = ModelLabService(self.db, models_dir=self.models_dir)
        self.agent_updater = AgentDataUpdater(
            self.db,
            aliases_override_path=self.config.aliases_override_path,
            snapshots_dir=self.config.snapshots_dir,
            on_change_callback=lambda doms: self.invalidate_prediction_caches(
                f"agent_batch:{','.join(sorted(doms))}"
            ),
        )
        self.knowledge = KnowledgeService(self)
        self.bracket = BracketService(self)
        self.pickem_svc = PickemService(self)
        self.roster = RosterService(self)
        self.live = LiveIntelligenceEngine(self)

    def invalidate_prediction_caches(self, reason: str = "") -> None:
        """Clear in-memory PIT feature & pairwise caches after confirmed results or pool changes."""
        with self._pit_lock:
            self._pit_cache.clear()
            self._v2_cache.clear()
            self._v1_state_cache.clear()
            self._pairwise_cache.clear()
            self._veto_weights_cache.clear()
            self._pairwise_inflight.clear()

    def sync_media(
        self,
        *,
        teams_limit: int = 80,
        players_limit: int = 240,
        team_ids: list[str] | None = None,
        player_ids: list[str] | None = None,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Fetch latest official team logos (dark/light) and player portraits via Liquipedia API."""
        if not self.config.ingest.liquipedia_mediawiki_authorized:
            raise StratcastError(
                ErrorCode.UPSTREAM_TIMEOUT, "Liquipedia MediaWiki use is disabled pending provider authorization",
                recoverable=True,
            )
        team_res = (
            self.media_syncer.sync_team_logos(
                team_ids=team_ids, limit=teams_limit, force_refresh=force_refresh
            )
            if teams_limit > 0 or team_ids
            else {"requested": 0, "synced": 0, "failed": 0, "skipped_cached": True}
        )
        player_res = (
            self.media_syncer.sync_player_avatars(
                player_ids=player_ids,
                team_ids=team_ids,
                limit=players_limit,
                force_refresh=force_refresh,
            )
            if players_limit > 0 or player_ids
            else {"requested": 0, "synced": 0, "failed": 0, "skipped_cached": True}
        )
        return {"teams": team_res, "players": player_res}

    def resolve_effective_model_id(self, raw_model: str = "CHAMPION") -> str:
        norm = resolve_model_id(raw_model)
        if norm == "CHAMPION":
            champ = self.model_lab.get_champion_entry()
            metrics = (champ or {}).get("oos_metrics") or {}
            if champ and metrics.get("holdout_ids") and metrics.get("evaluation_scope") == "map_conditional_bp_after":
                return str(champ["model_id"])
            return "M5_SymLogit"
        return norm

    def _fit_veto_weights_cached(self, as_of_utc: datetime) -> dict[str, float]:
        key = (self._db_fingerprint(), int(as_of_utc.timestamp() // 3600))
        with self._pit_lock:
            hit = self._veto_weights_cache.get(key)
            if hit is not None:
                self._veto_weights_cache.move_to_end(key)
                return hit
        weights = fit_veto_choice_weights(self.db, as_of_utc)
        with self._pit_lock:
            self._veto_weights_cache[key] = weights
            while len(self._veto_weights_cache) > 16:
                self._veto_weights_cache.popitem(last=False)
        return weights

    def check_prediction_data_health(
        self,
        team_ids: list[str] | None = None,
        as_of_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Pre-prediction freshness, VRS lag, disbanded/roster completeness & conflict check."""
        now = ensure_utc(as_of_utc) if as_of_utc else utc_now()
        freshness, cutoff = compute_freshness_status(
            self.db,
            now_utc=now,
            fresh_max_hours=self.config.ingest.fresh_max_hours,
            stale_max_hours=self.config.ingest.stale_max_hours,
        )
        warnings: list[str] = []
        roster_issues: list[dict[str, Any]] = []
        vrs_age_days: float | None = None
        open_conflicts = 0
        ledger: list[dict[str, Any]] = []

        with self.db.connect() as conn:
            latest_vrs = conn.execute(
                "SELECT MAX(published_at_utc) FROM vrs_snapshots WHERE scope='global' AND superseded_at_utc IS NULL"
            ).fetchone()[0]
            if latest_vrs:
                vrs_age_days = round(max(0.0, (now - parse_utc(str(latest_vrs))).total_seconds() / 86400.0), 1)
                if vrs_age_days > 35.0:
                    warnings.append(f"Valve VRS snapshot is {vrs_age_days} days old.")
            ledger = [
                dict(r)
                for r in conn.execute("SELECT * FROM data_freshness_ledger ORDER BY domain ASC").fetchall()
            ]
            open_conflicts = int(
                conn.execute("SELECT COUNT(*) FROM data_conflicts WHERE status = 'open'").fetchone()[0]
            )
            if team_ids:
                ph = ",".join("?" for _ in team_ids)
                trows = conn.execute(
                    f"""
                    SELECT t.team_id, t.canonical_name, COALESCE(tp.status, 'active') AS org_status,
                           (
                               SELECT COUNT(DISTINCT rt.player_id) FROM roster_tenures rt
                               WHERE rt.team_id = t.team_id AND rt.superseded_at_utc IS NULL
                                 AND rt.effective_to_utc IS NULL AND rt.role IN ('starter', 'igl')
                           ) AS open_starters
                    FROM teams t
                    LEFT JOIN team_profiles tp ON tp.team_id = t.team_id
                    WHERE t.team_id IN ({ph})
                    """,
                    tuple(team_ids),
                ).fetchall()
                for tr in trows:
                    st = str(tr["org_status"])
                    cnt = int(tr["open_starters"])
                    if st in ("disbanded", "inactive"):
                        msg = f"{tr['canonical_name']} status is '{st}'"
                        warnings.append(msg)
                        roster_issues.append({"team_id": tr["team_id"], "issue": st, "detail": msg})
                    elif cnt < 5:
                        msg = f"{tr['canonical_name']} has only {cnt} verified open starters"
                        warnings.append(msg)
                        roster_issues.append({"team_id": tr["team_id"], "issue": "incomplete_roster", "detail": msg})

                c_rows = conn.execute(
                    f"SELECT entity_id, domain, severity FROM data_conflicts WHERE status='open' AND entity_id IN ({ph})",
                    tuple(team_ids),
                ).fetchall()
                for cr in c_rows:
                    warnings.append(f"Open {cr['domain']} conflict on {cr['entity_id']} ({cr['severity']}).")

        if freshness != FreshnessStatus.FRESH:
            warnings.append(f"Database freshness status is {freshness.value}.")

        return {
            "freshness_status": freshness.value,
            "data_cutoff_utc": format_utc(cutoff) if cutoff else None,
            "vrs_age_days": vrs_age_days,
            "roster_status": "warning" if roster_issues else "ok",
            "roster_issues": roster_issues,
            "open_conflicts": open_conflicts,
            "warnings": warnings,
            "ledger": ledger,
        }

    def _db_fingerprint(self) -> str:
        return self.db.revision_key()

    def _resolve_model_exec_meta(
        self, model_id: str, as_of_utc: datetime, *, artifact: ModelArtifact | None = None
    ) -> tuple[str, str]:
        if artifact is not None:
            return str(artifact.model_version), str(artifact.calibrator_kind)
        registered = self._registered_inference_entry(model_id, as_of_utc)
        if registered is not None:
            return str(registered["model_version"]), str(registered["calibrator_kind"])
        art_path = self.models_dir / f"{model_id}.pkl"
        if art_path.is_file():
            try:
                art = self._load_cached_artifact(art_path)
                if art and art.metadata.get("feature_contract") == FEATURE_CONTRACT:
                    return str(art.model_version), str(art.calibrator_kind)
            except Exception:
                pass
        return "on-the-fly", "symmetric_beta"

    def build_meta(
        self,
        *,
        as_of_utc: datetime | None = None,
        model_id: str = "M5_SymLogit",
        model_version: str | None = None,
        calibrator: str = "symmetric_beta",
        offline_mode: bool = False,
        warnings: list[str] | None = None,
    ) -> dict[str, Any]:
        ref = ensure_utc(as_of_utc) if as_of_utc else utc_now()
        freshness, cutoff = compute_freshness_status(
            self.db,
            now_utc=utc_now(),
            fresh_max_hours=self.config.ingest.fresh_max_hours,
            stale_max_hours=self.config.ingest.stale_max_hours,
        )
        eff_fresh = FreshnessStatus.OFFLINE_DEGRADED if offline_mode else freshness
        ver = model_version
        if ver is None:
            ver, calibrator = self._resolve_model_exec_meta(model_id, ref)
        return {
            "as_of_utc": format_utc(ref),
            "model_id": model_id,
            "model_version": ver,
            "calibrator": calibrator,
            "freshness": eff_fresh.value,
            "data_cutoff_utc": format_utc(cutoff) if cutoff else None,
            "offline_mode": offline_mode,
            "warnings": list(warnings or []),
        }

    # ------------------------------------------------------------------
    # Entity resolution helpers
    # ------------------------------------------------------------------

    def resolve_team(self, query: str) -> dict[str, Any]:
        q = query.strip()
        if not q:
            raise StratcastError(ErrorCode.UNKNOWN_ENTITY, "Empty team query", recoverable=True)
        norm = normalize_entity_key(q)
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM teams WHERE team_id = ? OR LOWER(canonical_name) = LOWER(?)",
                (q, q),
            ).fetchone()
            if row is not None:
                return dict(row)

            row_alias = conn.execute(
                """
                SELECT t.* FROM teams t
                JOIN team_aliases a ON t.team_id = a.team_id
                WHERE a.normalized_key = ?
                LIMIT 1
                """,
                (norm,),
            ).fetchone()
            if row_alias is not None:
                return dict(row_alias)

            matches = conn.execute(
                "SELECT * FROM teams WHERE LOWER(canonical_name) LIKE LOWER(?) LIMIT 5",
                (f"%{q}%",),
            ).fetchall()
            if len(matches) == 1:
                return dict(matches[0])
            if len(matches) > 1:
                # Prefer prefix match if unique
                prefix = [m for m in matches if str(m["canonical_name"]).lower().startswith(q.lower())]
                if len(prefix) == 1:
                    return dict(prefix[0])
                names = [str(m["canonical_name"]) for m in matches]
                raise StratcastError(
                    ErrorCode.UNKNOWN_ENTITY,
                    f"Ambiguous team '{q}'; candidates: {', '.join(names)}",
                    recoverable=True,
                )
        raise StratcastError(ErrorCode.UNKNOWN_ENTITY, f"Team '{q}' not found in database", recoverable=True)

    def resolve_event(self, query: str) -> dict[str, Any]:
        q = query.strip()
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM tournaments WHERE tournament_id = ? OR LOWER(name) = LOWER(?)",
                (q, q),
            ).fetchone()
            if row is not None:
                return dict(row)
            # Support tokens like austin_2025 or cologne_2026
            tokens = [tok for tok in q.replace("_", " ").replace("-", " ").split() if tok]
            all_rows = conn.execute(
                "SELECT * FROM tournaments ORDER BY start_date_utc DESC"
            ).fetchall()
            candidates = [
                dict(r)
                for r in all_rows
                if all(
                    t.lower() in str(r["tournament_id"]).lower()
                    or t.lower() in str(r["name"]).lower()
                    for t in tokens
                )
            ]
            if len(candidates) == 1:
                return candidates[0]
            if candidates:
                return candidates[0]
        raise StratcastError(ErrorCode.UNKNOWN_ENTITY, f"Tournament '{q}' not found", recoverable=True)

    # ------------------------------------------------------------------
    # Doctor & Sync
    # ------------------------------------------------------------------

    def doctor(self, *, offline: bool = False) -> dict[str, Any]:
        tables_expected = [
            "teams",
            "team_aliases",
            "players",
            "player_aliases",
            "competitive_cores",
            "roster_tenures",
            "tournaments",
            "tournament_stages",
            "series",
            "maps",
            "map_vetos",
            "map_pool_eras",
            "vrs_snapshots",
            "prediction_snapshots",
            "intel_adjustments",
            "ingest_runs",
        ]
        counts: dict[str, int] = {}
        with self.db.connect() as conn:
            jm = conn.execute("PRAGMA journal_mode").fetchone()[0]
            fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
            existing = {
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            }
            for tbl in tables_expected:
                counts[tbl] = (
                    int(conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
                    if tbl in existing
                    else -1
                )
            latest_vrs = conn.execute("SELECT MAX(snapshot_date) FROM vrs_snapshots").fetchone()[0]
            unresolved_conflicts = int(
                conn.execute("SELECT COUNT(*) FROM series WHERE conflict_flagged = 1").fetchone()[0]
            )
            open_data_conflicts = int(
                conn.execute("SELECT COUNT(*) FROM data_conflicts WHERE status = 'open'").fetchone()[0]
            )

        missing_tables = [t for t, c in counts.items() if c < 0]
        freshness, cutoff = compute_freshness_status(
            self.db,
            fresh_max_hours=self.config.ingest.fresh_max_hours,
            stale_max_hours=self.config.ingest.stale_max_hours,
        )
        artifacts = sorted(p.stem for p in self.models_dir.glob("*.pkl"))

        try:
            import numba  # noqa: F401
            numba_ok = True
        except Exception:
            numba_ok = False

        db_size_mb = (
            round(self.db.db_path.stat().st_size / (1024.0 * 1024.0), 3)
            if self.db.db_path.exists()
            else 0.0
        )

        return {
            "db_path": str(self.db.db_path),
            "db_size_mb": db_size_mb,
            "journal_mode": str(jm),
            "foreign_keys": int(fk) == 1,
            "missing_tables": missing_tables,
            "table_counts": counts,
            "freshness": FreshnessStatus.OFFLINE_DEGRADED.value if offline else freshness.value,
            "data_cutoff_utc": format_utc(cutoff) if cutoff else None,
            "latest_vrs_date": latest_vrs,
            "unresolved_conflicts": unresolved_conflicts,
            "open_data_conflicts": open_data_conflicts,
            "numba_available": numba_ok,
            "saved_models": artifacts,
            "champion_model": self.model_lab.get_champion_entry(),
            "hardware": probe_hardware_capabilities(),
            "active_map_pool": list(get_active_map_pool(utc_now())),
        }

    def sync(
        self,
        *,
        source: str = "all",
        since: str | None = None,
        import_file: str | None = None,
        offline: bool = False,
        progress_cb: Any | None = None,
        include_rosters: bool = True,
    ) -> dict[str, Any]:
        if import_file:
            p = Path(import_file)
            if not p.is_file():
                raise StratcastError(ErrorCode.UNKNOWN_ENTITY, f"Import file not found: {p}", recoverable=True)
            stats = import_local_json(self.db, p, aliases_override_path=self.config.aliases_override_path)
            export_parquet_snapshots(self.db, self.config.snapshots_dir)
            return {"mode": "local_import", "file": str(p), "stats": stats}

        if offline:
            raise StratcastError(
                ErrorCode.UPSTREAM_TIMEOUT,
                "Cannot fetch remote sources while --offline is enabled",
                recoverable=True,
            )

        since_dt = parse_utc(f"{since}T00:00:00Z") if since and len(since) == 10 else (parse_utc(since) if since else None)
        pipe = IngestPipeline(self.db, aliases_override_path=self.config.aliases_override_path)
        summary: dict[str, Any] = {"vrs": None, "liquipedia": None}

        if source in ("all", "vrs_git"):
            if progress_cb:
                progress_cb(15, "Syncing Valve VRS snapshots...")
            vrs_ad = VrsGitAdapter(self.config.external_dir / "vrs")
            # Try local clone or shallow clone/pull; fallback to targeted HTTP snapshots for current month
            recs: list[Any] = []
            try:
                if (self.config.external_dir / "vrs" / ".git").exists():
                    vrs_ad.sync_repo()
                    recs = list(vrs_ad.fetch_incremental(since_dt, TokenBucketLimiter(0.1)))
                else:
                    specs = vrs_ad.discover_latest_snapshot_specs_http(
                        list_types=("live", "invitation"), max_per_list_type=1, lookback_days=45
                    )
                    if not specs:
                        now = utc_now()
                        for back in range(0, 3):
                            dt = now - timedelta(days=30 * back)
                            specs.append((str(dt.year), "invitation", dt.strftime("%Y-%m-%d")))
                            specs.append((str(dt.year), "live", dt.strftime("%Y-%m-%d")))
                    recs = vrs_ad.fetch_vrs_snapshots_http(
                        specs, scope="global", fetch_details_top_n=40, max_workers=12
                    )
                    # Also pull regional scopes for the newest live snapshot
                    live_specs = [s for s in specs if s[1] == "live"]
                    if live_specs:
                        newest_live = [max(live_specs, key=lambda x: x[2])]
                        for reg_scope in ("europe", "americas", "asia"):
                            recs.extend(vrs_ad.fetch_vrs_snapshots_http(newest_live, scope=reg_scope))
            except Exception as exc:
                summary["vrs"] = {"status": "warning", "detail": str(exc)}
            if recs:
                summary["vrs"] = pipe.ingest_vrs_records(recs)
            elif summary["vrs"] is None:
                summary["vrs"] = {"upserted": 0}

        if source in ("all", "liquipedia") and not self.config.ingest.liquipedia_mediawiki_authorized:
            summary["liquipedia"] = {
                "status": "authorization_required", "freshness": FreshnessStatus.OFFLINE_DEGRADED.value,
                "detail": "Use an authorized provider or a verified structured import.",
            }
        elif source in ("all", "liquipedia"):
            if progress_cb:
                progress_cb(55, "Refreshing cached Liquipedia tournament pages...")
            liq_ad = LiquipediaAdapter(
                api_url=self.config.ingest.liquipedia_api_url,
                user_agent=self.config.ingest.liquipedia_user_agent,
                batch_size=self.config.ingest.liquipedia_batch_size,
                cache_path=self.cache_dir / "liquipedia_cache.json",
            )
            limiter = self.liquipedia_limiter
            titles = liq_ad.discover_s_tier_tournaments(limiter, limit=200, min_year=2025)
            # Ensure active Major pages & subpages plus existing cached pages are refreshed
            major_roots = [t for t in titles if "Major" in t or t == "PGL/2026/Singapore"]
            if "PGL/2026/Singapore" not in major_roots:
                major_roots.append("PGL/2026/Singapore")
            major_subpages = [
                f"{root}/{sub}"
                for root in major_roots
                for sub in ("Stage 1", "Stage 2", "Stage 3", "Playoffs")
            ]
            cache_file = self.cache_dir / "liquipedia_cache.json"
            cached_titles = list(json.loads(cache_file.read_text(encoding="utf-8")).keys()) if cache_file.is_file() else []
            # Priority-ordered deduplication so active Majors (e.g. PGL/2026/Singapore) are never truncated alphabetically
            prioritized: list[str] = []
            seen_t: set[str] = set()
            for grp in (major_roots, major_subpages, titles[:24], cached_titles[:30]):
                for t_title in grp:
                    if t_title and t_title not in seen_t:
                        seen_t.add(t_title)
                        prioritized.append(t_title)
            target_titles = prioritized[:60]
            if target_titles:
                fetched = liq_ad.fetch_pages_cached(target_titles, limiter)
                roots = [t for t in fetched if not t.endswith(("/Stage 1", "/Stage 2", "/Stage 3", "/Playoffs"))]
                liq_stats = {"tournaments": 0, "upserted": 0}
                for root in roots:
                    bundle = {
                        k: v
                        for k, v in fetched.items()
                        if k == root or k.startswith(f"{root}/")
                    }
                    is_major = "Major" in root or "Singapore" in root
                    fam = "major" if is_major else (root.split("/")[0] if "/" in root else "Other")
                    preset = (
                        "valve_major_2026_bo3s3"
                        if is_major and "2026" in root
                        else ("valve_major_2025_austin" if is_major else "iem_masters_16t")
                    )
                    res = pipe.ingest_liquipedia_bundle(
                        bundle,
                        tournament_page_title=root,
                        series_family=fam,
                        rule_preset_id=preset,
                    )
                    liq_stats["tournaments"] += 1
                    liq_stats["upserted"] += res.get("upserted", 0)
                if include_rosters:
                    if progress_cb:
                        progress_cb(75, "Refreshing active team rosters & profiles...")
                    try:
                        summary["rosters"] = self.live._sync_teams_and_rosters()
                    except Exception as exc:
                        summary["rosters"] = {"status": "warning", "detail": str(exc)}
                else:
                    reconcile_all_roster_tenures(self.db)
                summary["liquipedia"] = liq_stats
            else:
                summary["liquipedia"] = {"tournaments": 0, "upserted": 0}

        if progress_cb:
            progress_cb(90, "Rebuilding search index & exporting Parquet snapshots...")
        summary["search_indexed"] = self.db.rebuild_search_index()
        snap_paths = export_parquet_snapshots(self.db, self.config.snapshots_dir)
        summary["parquet_exported"] = sorted(snap_paths.keys())
        self.invalidate_prediction_caches(reason=f"sync:{source}")
        return summary

    # ------------------------------------------------------------------
    # Events & Teams queries
    # ------------------------------------------------------------------

    def list_events(
        self,
        *,
        status: str | None = None,
        tier: str | None = None,
        series_family: str | None = None,
    ) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            t_rows = conn.execute(
                "SELECT * FROM tournaments ORDER BY start_date_utc DESC"
            ).fetchall()
            st_rows = conn.execute(
                """
                SELECT st.*, COUNT(sr.series_id) AS series_count,
                       SUM(CASE WHEN sr.status = 'finished' THEN 1 ELSE 0 END) AS finished_count
                FROM tournament_stages st
                LEFT JOIN series sr ON st.stage_id = sr.stage_id
                GROUP BY st.stage_id
                ORDER BY st.stage_order ASC
                """
            ).fetchall()

        stages_by_t: dict[str, list[dict[str, Any]]] = {}
        for sr in st_rows:
            d = dict(sr)
            d["seeds_count"] = len(json.loads(d["seeds_json"]))
            if (
                d["stage_type"] == "single_elim"
                and "playoff" not in str(d.get("stage_name") or "").lower()
                and "playoff" in str(d.get("stage_id") or "").lower()
            ):
                d["stage_name"] = f"{d['stage_name']}: Playoffs"
            del d["seeds_json"]
            stages_by_t.setdefault(d["tournament_id"], []).append(d)

        events: list[dict[str, Any]] = []
        for tr in t_rows:
            d = dict(tr)
            if tier and d["tier"].upper() != tier.upper():
                continue
            if series_family and series_family.lower() not in d["series_family"].lower() and series_family.lower() not in d["name"].lower():
                continue
            st_list = stages_by_t.get(d["tournament_id"], [])
            if st_list and all(s["status"] == "completed" for s in st_list):
                ev_status = "completed"
            elif any(s["status"] == "ongoing" for s in st_list) or st_list and any(s["status"] == "completed" for s in st_list) and any(s["status"] == "upcoming" for s in st_list):
                ev_status = "ongoing"
            elif not st_list and d.get("end_date_utc") and parse_utc(str(d["end_date_utc"])) < utc_now():
                ev_status = "completed"
            elif d.get("start_date_utc") and parse_utc(str(d["start_date_utc"])) > utc_now():
                ev_status = "upcoming"
            else:
                ev_status = "upcoming"
            if status and ev_status != status.lower():
                continue
            d["status"] = ev_status
            d["can_predict"] = ev_status in ("upcoming", "ongoing")
            d["is_historical"] = ev_status == "completed"
            d["stages"] = st_list
            events.append(d)
        return events

    def get_event_detail(self, event_query: str, *, include_series: bool = True) -> dict[str, Any]:
        tourney = self.resolve_event(event_query)
        tid = tourney["tournament_id"]
        with self.db.connect() as conn:
            teams_map = {
                r["team_id"]: r["canonical_name"]
                for r in conn.execute("SELECT team_id, canonical_name FROM teams").fetchall()
            }
            stages = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM tournament_stages WHERE tournament_id = ? ORDER BY stage_order ASC",
                    (tid,),
                ).fetchall()
            ]
            for st in stages:
                raw_seeds = json.loads(st["seeds_json"])
                st["seeds"] = [
                    {
                        "seed": s["seed"],
                        "team_id": s["team_id"],
                        "team_name": teams_map.get(s["team_id"], s["team_id"]),
                    }
                    for s in raw_seeds
                ]
                del st["seeds_json"]
            if not include_series:
                return {"tournament": tourney, "stages": stages, "series": []}

            series_rows = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT sr.* FROM series sr
                    JOIN tournament_stages st ON sr.stage_id = st.stage_id
                    WHERE st.tournament_id = ? AND sr.superseded_at_utc IS NULL
                    ORDER BY sr.scheduled_at_utc ASC, sr.series_id ASC
                    """,
                    (tid,),
                ).fetchall()
            ]
            for sr in series_rows:
                sr["team1_name"] = teams_map.get(sr["team1_id"], sr["team1_id"])
                sr["team2_name"] = teams_map.get(sr["team2_id"], sr["team2_id"])
                sr["winner_name"] = teams_map.get(sr["winner_team_id"], sr["winner_team_id"])
        return {"tournament": tourney, "stages": stages, "series": series_rows}

    def list_teams(self, *, query: str | None = None, limit: int = 80) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            latest_date = conn.execute("SELECT MAX(snapshot_date) FROM vrs_snapshots WHERE scope='global' AND list_type='live' AND superseded_at_utc IS NULL").fetchone()[0]
            sql = """
                SELECT t.team_id, t.canonical_name, t.region, t.country_code,
                       v.rank_pos AS vrs_rank, v.vrs_points, v.snapshot_date AS vrs_date,
                       v.roster_handles_json
                FROM teams t
                LEFT JOIN vrs_snapshots v
                  ON t.team_id = v.team_id AND v.scope = 'global' AND v.list_type = 'live'
                 AND v.snapshot_date = ? AND v.superseded_at_utc IS NULL
            """
            params: list[Any] = [latest_date]
            if query:
                sql += " WHERE LOWER(t.canonical_name) LIKE LOWER(?)"
                params.append(f"%{query}%")
            sql += " ORDER BY COALESCE(v.rank_pos, 9999) ASC, t.canonical_name ASC LIMIT ?"
            params.append(limit)
            rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
        for r in rows:
            r["roster_handles"] = json.loads(r.pop("roster_handles_json") or "[]")
        return rows

    def get_team_profile(
        self, team_query: str, *, as_of_utc: datetime | None = None
    ) -> dict[str, Any]:
        team = self.resolve_team(team_query)
        tid = team["team_id"]
        ref = ensure_utc(as_of_utc) if as_of_utc else utc_now()
        fe = FeatureEngine(self.db, vrs_safety_lag_hours=self.config.ingest.vrs_safety_lag_hours)
        state = self._get_v1_state_cached(ref, live_latest=as_of_utc is None)
        radar = fe.compute_team_radar(tid, ref, state=state)

        with self.db.connect() as conn:
            vrs_hist = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT snapshot_date, rank_pos, vrs_points, list_type
                    FROM vrs_snapshots
                    WHERE team_id = ? AND scope = 'global' AND published_at_utc <= ?
                    ORDER BY snapshot_date ASC
                    """,
                    (tid, format_utc(ref)),
                ).fetchall()
            ]
            # Player names + OpenSkill stats
            pids = radar.get("lineup", [])
            player_rows = []
            for pid in pids:
                pr = state.openskill.get_player(pid)
                db_p = conn.execute(
                    "SELECT canonical_handle, primary_role FROM players WHERE player_id = ?",
                    (pid,),
                ).fetchone()
                player_rows.append(
                    {
                        "player_id": pid,
                        "handle": db_p["canonical_handle"] if db_p else pid,
                        "role": db_p["primary_role"] if db_p else "unknown",
                        "openskill_mu": round(float(pr.mu), 2),
                        "openskill_sigma": round(float(pr.sigma), 2),
                        "conservative_rating": round(float(pr.mu - 3.0 * pr.sigma), 2),
                    }
                )
            # Recent matches
            recent_matches = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT sr.series_id, sr.round_label, sr.best_of, sr.team1_id, sr.team2_id,
                           t1.canonical_name AS team1_name, t2.canonical_name AS team2_name,
                           sr.team1_score, sr.team2_score, sr.winner_team_id,
                           sr.scheduled_at_utc, tr.name AS tournament_name
                    FROM series sr
                    JOIN tournament_stages st ON sr.stage_id = st.stage_id
                    JOIN tournaments tr ON st.tournament_id = tr.tournament_id
                    LEFT JOIN teams t1 ON sr.team1_id = t1.team_id
                    LEFT JOIN teams t2 ON sr.team2_id = t2.team_id
                    WHERE (sr.team1_id = ? OR sr.team2_id = ?)
                      AND sr.status = 'finished'
                      AND sr.published_at_utc <= ?
                    ORDER BY sr.scheduled_at_utc DESC
                    LIMIT 15
                    """,
                    (tid, tid, format_utc(ref)),
                ).fetchall()
            ]

        return {
            "team": team,
            "radar_summary": radar,
            "players": player_rows,
            "vrs_history": vrs_hist[-24:],
            "recent_matches": recent_matches,
        }

    # ------------------------------------------------------------------
    # Models helper
    # ------------------------------------------------------------------

    @staticmethod
    def _artifact_stamp(path: Path) -> tuple[Path, int, int] | None:
        try:
            stat = path.stat()
        except FileNotFoundError:
            return None
        return path, stat.st_mtime_ns, stat.st_size

    def _load_cached_artifact(self, path: Path) -> ModelArtifact | None:
        stamp = self._artifact_stamp(path)
        if stamp is None:
            return None
        with self._pit_lock:
            hit = self._artifact_cache.get(stamp)
            if hit is not None:
                self._artifact_cache.move_to_end(stamp)
                return hit
        artifact = load_artifact(path)
        with self._pit_lock:
            self._artifact_cache[stamp] = artifact
            while len(self._artifact_cache) > 6:
                self._artifact_cache.popitem(last=False)
        return artifact

    def _registered_inference_entry(
        self,
        model_id: str,
        as_of_utc: datetime,
        *,
        prefer_champion: bool = False,
    ) -> dict[str, Any] | None:
        cutoff = format_utc(as_of_utc)
        with self.db.connect() as conn:
            if prefer_champion:
                champ_row = conn.execute(
                    """SELECT * FROM model_registry
                       WHERE role = 'champion' AND feature_set = ?
                         AND is_active = 1 AND created_at_utc <= ?
                       ORDER BY promoted_at_utc DESC, created_at_utc DESC, rowid DESC LIMIT 1""",
                    (FEATURE_SET_VERSION, cutoff),
                ).fetchone()
                if champ_row is not None and Path(str(champ_row["artifact_path"])).is_file():
                    return dict(champ_row)
            rows = conn.execute(
                """SELECT * FROM model_registry
                   WHERE model_id = ? AND feature_set = ?
                     AND is_active = 1 AND created_at_utc <= ?
                     AND (model_id <> 'M5_SymLogit' OR
                          json_extract(oos_metrics_json, '$.evaluation_scope') = 'map_conditional_bp_after')
                   ORDER BY (role = 'champion') DESC, created_at_utc DESC, rowid DESC LIMIT 4""",
                (model_id, FEATURE_SET_VERSION, cutoff),
            ).fetchall()
        for row in rows:
            if Path(str(row["artifact_path"])).is_file():
                return dict(row)
        return None

    def _model_cache_token(self, model_id: str, as_of_utc: datetime) -> tuple[Any, ...]:
        registered = self._registered_inference_entry(model_id, as_of_utc)
        if registered is not None:
            stamp = self._artifact_stamp(Path(registered["artifact_path"]))
            return model_id, registered["entry_id"], registered["model_version"], stamp
        return model_id, self._artifact_stamp(self.models_dir / f"{model_id}.pkl")

    def _get_v1_state_cached(self, as_of_utc: datetime, *, live_latest: bool) -> Any:
        key = (self._db_fingerprint(), "live" if live_latest else format_utc(as_of_utc))
        now = time.monotonic()
        with self._pit_lock:
            entry = self._v1_state_cache.get(key)
            if entry is not None and (not live_latest or (now - entry[0]) < 300.0):
                self._v1_state_cache.move_to_end(key)
                return entry[1]
        features = FeatureEngine(self.db, vrs_safety_lag_hours=self.config.ingest.vrs_safety_lag_hours)
        state = features.build_state(as_of_utc)
        with self._pit_lock:
            self._v1_state_cache[key] = (now, state)
            while len(self._v1_state_cache) > 4:
                self._v1_state_cache.popitem(last=False)
        return state

    def _inference_model(
        self, model_id: str, as_of_utc: datetime, *, live_latest: bool
    ) -> tuple[Any, ModelArtifact | None, Any, Any | None]:
        entry = self._registered_inference_entry(model_id, as_of_utc)
        if entry is not None:
            artifact = self._load_cached_artifact(Path(entry["artifact_path"]))
            if artifact is not None and parse_utc(artifact.cutoff_utc) <= as_of_utc:
                return (
                    artifact.model_obj,
                    artifact,
                    self._get_v1_state_cached(as_of_utc, live_latest=live_latest),
                    self._get_v2_state_cached(as_of_utc, live_latest=live_latest),
                )
        if model_id not in LEGACY_MODELS:
            raise StratcastError(
                ErrorCode.MODEL_ARTIFACT_MISSING,
                f"{model_id} has no usable artifact at {format_utc(as_of_utc)}",
                recoverable=True,
            )
        model, artifact, state = self._get_or_fit_model(model_id, as_of_utc, live_latest=live_latest)
        return model, artifact, state, None

    def _get_v2_state_cached(self, as_of_utc: datetime, *, live_latest: bool = False) -> Any:
        fp = self._db_fingerprint()
        key = (fp, "live" if live_latest else format_utc(as_of_utc))
        now_mono = time.monotonic()
        with self._pit_lock:
            hit = self._v2_cache.get(key)
            if hit is not None:
                ts, st = hit
                if not live_latest or (now_mono - ts) < 300.0:
                    self._v2_cache.move_to_end(key)
                    return st
                self._v2_cache.pop(key, None)
        st = FeatureStore(self.db, vrs_safety_lag_hours=self.config.ingest.vrs_safety_lag_hours).build_state(as_of_utc)
        with self._pit_lock:
            self._v2_cache[key] = (now_mono, st)
            if len(self._v2_cache) > 4:
                self._v2_cache.popitem(last=False)
        return st

    @staticmethod
    def _legacy_training_indices(rows: list[dict[str, Any]], as_of_utc: datetime) -> tuple[np.ndarray, np.ndarray]:
        split = EvaluationSplitter(min_train_rows=40, min_calibration_rows=1).single_oos(
            rows, as_of_utc=as_of_utc,
        )
        if split.n_train < 40:
            # For small historical snapshots the model can fit a baseline on
            # all already-visible series, with calibration explicitly omitted.
            visible = [i for i, row in enumerate(rows) if row["published_at_utc"] <= as_of_utc]
            return np.asarray(visible, dtype=np.intp), np.empty(0, dtype=np.intp)
        return np.asarray(split.train_idx, dtype=np.intp), np.asarray(split.calibration_idx, dtype=np.intp)

    def _get_or_fit_model(
        self,
        model_id: str,
        as_of_utc: datetime,
        *,
        calibrator_kind: str = "symmetric_beta",
        fe: FeatureEngine | None = None,
        live_latest: bool = False,
    ) -> tuple[Any, ModelArtifact | None, Any]:
        """Return `(model_obj, artifact_or_none, engine_state)` strictly bounded at `as_of_utc`."""
        fp = self._db_fingerprint()
        ts_bucket = "LATEST" if live_latest else format_utc(as_of_utc)
        art_path = self.models_dir / f"{model_id}.pkl"
        cache_key = (model_id, calibrator_kind, ts_bucket, fp, self._artifact_stamp(art_path))
        now_mono = time.monotonic()

        with self._pit_lock:
            hit = self._pit_cache.get(cache_key)
            if hit is not None:
                cached_at, m_obj, art_obj, st_obj = hit
                if not live_latest or (now_mono - cached_at) < 300.0:
                    self._pit_cache.move_to_end(cache_key)
                    return m_obj, art_obj, st_obj
                self._pit_cache.pop(cache_key, None)

        art = self._load_cached_artifact(art_path)
        if art is not None and art.metadata.get("feature_contract") == FEATURE_CONTRACT and parse_utc(art.cutoff_utc) <= as_of_utc:
            state = self._get_v1_state_cached(as_of_utc, live_latest=live_latest)
            with self._pit_lock:
                self._pit_cache[cache_key] = (now_mono, art.model_obj, art, state)
                while len(self._pit_cache) > 6:
                    self._pit_cache.popitem(last=False)
            return art.model_obj, art, state
        if model_id == "M0_Random":
            state = self._get_v1_state_cached(as_of_utc, live_latest=live_latest)
            model = create_model(model_id)
            art = ModelArtifact(
                model_id=model.model_id,
                model_version=model.model_version,
                calibrator_kind="none",
                trained_at_utc=format_utc(as_of_utc),
                cutoff_utc=format_utc(as_of_utc),
                train_samples=0,
                cal_samples=0,
                model_obj=model,
            )
            with self._pit_lock:
                self._pit_cache[cache_key] = (now_mono, model, art, state)
                if len(self._pit_cache) > 6:
                    self._pit_cache.popitem(last=False)
            return model, art, state
        engine = fe or FeatureEngine(self.db, vrs_safety_lag_hours=self.config.ingest.vrs_safety_lag_hours)
        rows, state = engine.build_dataset_and_state(as_of_utc)
        if len(rows) < 40:
            raise StratcastError(
                ErrorCode.INSUFFICIENT_SAMPLE,
                f"Need at least 40 historical maps prior to {format_utc(as_of_utc)}, found {len(rows)}",
                recoverable=True,
            )
        X = np.vstack([r["x"] for r in rows]).astype(np.float64)
        y = np.array([r["y"] for r in rows], dtype=np.int64)
        tau = np.array([r["tau_ab"] for r in rows], dtype=np.float64)
        w = compute_time_decay_weights([r["scheduled_at_utc"] for r in rows], as_of_utc, 365.0)
        tr, cal = self._legacy_training_indices(rows, as_of_utc)
        model = create_model(
            model_id,
            calibrator_kind=calibrator_kind,
            max_workers=min(4, self.config.compute.max_workers),
        )
        art = fit_model_with_meta(
            model,
            X[tr], y[tr], tau[tr], w[tr],
            X[cal] if cal.size else None, y[cal] if cal.size else None, tau[cal] if cal.size else None,
            train_meta=[rows[int(i)] for i in tr],
        )
        with self._pit_lock:
            self._pit_cache[cache_key] = (now_mono, model, art, state)
            if len(self._pit_cache) > 6:
                self._pit_cache.popitem(last=False)
        return model, art, state

    def train_model(
        self,
        *,
        model_id: str = "M5_SymLogit",
        cutoff_utc: datetime | None = None,
        calibrator: str = "symmetric_beta",
    ) -> dict[str, Any]:
        targets = (
            ["M5_SymLogit", "M6_LightGBM", "M7_DynamicEnsemble"]
            if model_id.strip().lower() == "all"
            else [resolve_model_id(model_id)]
        )
        cal = resolve_calibrator_kind(calibrator)
        ref = ensure_utc(cutoff_utc) if cutoff_utc else utc_now()
        fe = FeatureEngine(self.db, vrs_safety_lag_hours=self.config.ingest.vrs_safety_lag_hours)
        rows, _ = fe.build_dataset_and_state(ref)
        if len(rows) < 40:
            raise StratcastError(
                ErrorCode.INSUFFICIENT_SAMPLE,
                f"Only {len(rows)} map samples available before {format_utc(ref)}",
                recoverable=True,
            )

        X = np.vstack([r["x"] for r in rows]).astype(np.float64)
        y = np.array([r["y"] for r in rows], dtype=np.int64)
        tau = np.array([r["tau_ab"] for r in rows], dtype=np.float64)
        w = compute_time_decay_weights([r["scheduled_at_utc"] for r in rows], ref, 365.0)
        tr, cal_idx = self._legacy_training_indices(rows, ref)
        saved: list[dict[str, Any]] = []
        for mid in targets:
            model = create_model(mid, calibrator_kind=cal, max_workers=min(4, self.config.compute.max_workers))
            art = fit_model_with_meta(
                model,
                X[tr], y[tr], tau[tr], w[tr],
                X[cal_idx] if cal_idx.size else None, y[cal_idx] if cal_idx.size else None,
                tau[cal_idx] if cal_idx.size else None,
                train_meta=[rows[int(i)] for i in tr],
            )
            art.cutoff_utc = format_utc(ref)
            art.metadata["feature_contract"] = FEATURE_CONTRACT
            out_path = save_artifact(art, self.models_dir / f"{mid}.pkl")
            saved.append(
                {
                    "model_id": mid,
                    "model_version": art.model_version,
                    "calibrator": art.calibrator_kind,
                    "train_samples": art.train_samples,
                    "cal_samples": art.cal_samples,
                    "artifact_path": str(out_path),
                    "metadata": art.metadata,
                }
            )
        vifs = compute_vif(X)
        return {"trained": saved, "vifs": {k: round(v, 3) for k, v in vifs.items()}}

    def list_models(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        all_ids = [
            "M0_Random",
            "M1_VRS",
            "M2_GlobalGlicko2",
            "M2b_DynamicBradleyTerry",
            "M3_RecentForm",
            "M4_MapContextGlicko",
            "M4b_JointTeamPlayerRating",
            "M4c_RosterInteractionBayesian",
            "M5_SymLogit",
            "M5b_ElasticNetLogit",
            "M5c_BayesianHierarchicalLogit",
            "M6_LightGBM",
            "M7_DynamicEnsemble",
            "M8_XGBoost",
            "M9_CatBoost",
            "M10_TabM",
            "M11_RealMLP",
            "M12_StackedEnsemble",
        ]
        for mid in all_ids:
            p = self.models_dir / f"{mid}.pkl"
            info: dict[str, Any] = {
                "model_id": mid,
                "is_production_default": mid == "M5_SymLogit",
                "artifact_saved": p.is_file(),
            }
            if p.is_file():
                try:
                    art = load_artifact(p)
                    info.update(
                        {
                            "model_version": art.model_version,
                            "calibrator": art.calibrator_kind,
                            "trained_at_utc": art.trained_at_utc,
                            "cutoff_utc": art.cutoff_utc,
                            "train_samples": art.train_samples,
                            "cal_samples": art.cal_samples,
                            "metadata": art.metadata,
                        }
                    )
                except Exception as exc:
                    info["error"] = str(exc)
            out.append(info)
        return out

    # ------------------------------------------------------------------
    # Prediction engine
    # ------------------------------------------------------------------

    def _parse_known_veto(
        self,
        known_veto: str | list[str] | None,
        active_maps: tuple[str, ...],
        steps: list[tuple[int, str]],
    ) -> list[tuple[str, int]]:
        if not known_veto:
            return []
        tokens = (
            [t.strip() for t in known_veto.split(",") if t.strip()]
            if isinstance(known_veto, str)
            else [str(t).strip() for t in known_veto if str(t).strip()]
        )
        map_idx_by_name = {m.lower(): i for i, m in enumerate(active_maps)}
        parsed: list[tuple[str, int]] = []
        for idx, tok in enumerate(tokens):
            if idx >= len(steps):
                break
            expected_action = steps[idx][1]
            if ":" in tok:
                act_raw, m_raw = tok.split(":", 1)
                act = act_raw.strip().upper()
            else:
                act = expected_action
                m_raw = tok
            norm_m = normalize_map_name(m_raw).lower()
            if norm_m not in map_idx_by_name:
                raise StratcastError(
                    ErrorCode.INVALID_LOCKED_STATE,
                    f"Map '{m_raw}' not in current active pool {active_maps}",
                    recoverable=True,
                )
            parsed.append((act, map_idx_by_name[norm_m]))
        return parsed

    def predict_match(
        self,
        team_a_query: str,
        team_b_query: str,
        *,
        best_of: int = 3,
        event_query: str | None = None,
        known_veto: str | list[str] | None = None,
        model_id: str = "M5_SymLogit",
        as_of_utc: datetime | None = None,
        with_intel: bool = False,
        lan_flag: bool = True,
        veto_mode: str = "statistical",
        veto_inference: str = "pruned_dp",
        wb_winner_map_advantage: int = 0,
        quality_mode: str = "standard",
        device: str = "auto",
        scenario: str = "baseline",
        series_id: str | None = None,
        research_replay: bool = False,
    ) -> dict[str, Any]:
        if best_of not in (1, 3, 5, 7):
            raise StratcastError(ErrorCode.INVALID_RULE_PRESET, f"best_of must be 1, 3, 5, or 7, got {best_of}")

        if series_id:
            with self.db.connect() as conn:
                sr = conn.execute(
                    """SELECT series.*, live_match_states.live_status AS tracker_status
                       FROM series LEFT JOIN live_match_states USING(series_id)
                       WHERE series.series_id = ?""", (series_id,)
                ).fetchone()
            if sr is None:
                raise StratcastError(ErrorCode.UNKNOWN_ENTITY, f"Series '{series_id}' not found")
            series_meta = dict(sr)
            st_val = str(series_meta.get("status") or "")
            if st_val == "finished" and not research_replay and as_of_utc is None:
                raise StratcastError(
                    ErrorCode.INVALID_LOCKED_STATE,
                    "Completed match cannot be predicted as an upcoming fixture; inspect saved pre-match snapshot or enable PIT research replay.",
                )
            if st_val == "ongoing" or series_meta.get("tracker_status") in {"live", "paused", "map_break"}:
                return {
                    "series_id": series_id,
                    "is_ongoing": True,
                    "live_in_play_supported": False,
                    "prediction_mode": "blocked_live_inplay",
                    "message": "Ongoing match without verified live telemetry: live win probability is disabled to prevent fabricated odds.",
                    "data_health": self.check_prediction_data_health(
                        [x for x in (series_meta.get("team1_id"), series_meta.get("team2_id")) if x]
                    ),
                }

        ta = self.resolve_team(team_a_query)
        tb = self.resolve_team(team_b_query)
        if ta["team_id"] == tb["team_id"]:
            raise StratcastError(ErrorCode.INVALID_LOCKED_STATE, "Team A and Team B cannot be identical")

        ref = ensure_utc(as_of_utc) if as_of_utc else utc_now()
        latest = as_of_utc is None and not research_replay
        if series_id and {ta["team_id"], tb["team_id"]} != {series_meta["team1_id"], series_meta["team2_id"]}:
            raise StratcastError(ErrorCode.INVALID_LOCKED_STATE, "The selected teams do not match the series")
        mid = self.resolve_effective_model_id(model_id) if latest or resolve_model_id(model_id) != "CHAMPION" else "M5_SymLogit"
        ml_backend = model_cuda_backend(mid)
        if ml_backend != "cpu":
            dev_res = DeviceManager.resolve(device, backend=ml_backend)
        else:
            dev_res = DeviceManager.for_workload(
                device,
                supports_cuda=False,
                workload=f"Match prediction with {mid} (select M8..M12 for CUDA GPU)",
            )
        tier = "S"
        resolved_event_id: str | None = None
        rule_preset_id: str | None = None
        rule_version: str | None = None
        if event_query:
            ev = self.resolve_event(event_query)
            resolved_event_id = str(ev["tournament_id"])
            tier = str(ev.get("tier") or "S")
            lan_flag = ev.get("environment") != "Online"
            raw_preset = ev.get("rule_preset_id")
            if raw_preset and (self.config.rules_dir / f"{raw_preset}.yaml").is_file():
                preset = load_rule_preset(str(raw_preset), rules_dir=self.config.rules_dir)
                rule_preset_id = preset.preset_id
                rule_version = preset.version

        fe = FeatureEngine(self.db, vrs_safety_lag_hours=self.config.ingest.vrs_safety_lag_hours)
        model, art, state, v2_state = self._inference_model(mid, ref, live_latest=latest)
        model_version, calibrator_kind = self._resolve_model_exec_meta(mid, ref, artifact=art)
        active_maps, era_id = self._resolve_map_pool_era(ref)

        feats = [
            fe.extract_matchup_at(
                team1_id=ta["team_id"],
                team2_id=tb["team_id"],
                map_name=m,
                best_of=best_of,
                lan_flag=lan_flag,
                tier=tier,
                as_of_utc=ref,
                state=state,
            )
            for m in active_maps
        ]
        X = np.vstack([f.x for f in feats]).astype(np.float64)
        tau = np.array([f.tau_ab for f in feats], dtype=np.float64)

        if v2_state is not None:
            v2_vecs = []
            v2_taus = []
            neutral_map_order = max(1, (best_of + 1) // 2)
            for m in active_maps:
                vx, vt = v2_state.extract_matchup(
                    team1_id=ta["team_id"],
                    team2_id=tb["team_id"],
                    map_name=m,
                    as_of_utc=ref,
                    best_of=best_of,
                    lan_flag=lan_flag,
                    tier=tier,
                    map_order=neutral_map_order,
                )
                v2_vecs.append(vx)
                v2_taus.append(vt)
            pred_x = np.vstack(v2_vecs).astype(np.float32)
            pred_tau = np.asarray(v2_taus, dtype=np.float32)
        else:
            pred_x = X.copy()
            pred_tau = tau.copy()
        self._apply_scenario(pred_x, pred_tau, scenario, v2=v2_state is not None)
        pred_maps = model.predict_map_proba(pred_x, pred_tau)

        rad_a = fe.compute_team_radar(ta["team_id"], ref, state=state)
        rad_b = fe.compute_team_radar(tb["team_id"], ref, state=state)
        if veto_mode in ("statistical", "ml_sequential"):
            ban_l, pick_l = compute_sequential_veto_logits(
                rad_a["map_pool"],
                rad_b["map_pool"],
                active_maps,
                veto_mode="ml_sequential" if veto_mode == "ml_sequential" else "statistical",
            )
        else:
            ban_l, pick_l = compute_ban_pick_logits(
                active_maps,
                rad_a["map_pool"],
                rad_b["map_pool"],
                rad_a["glicko_mu"],
                rad_b["glicko_mu"],
            )
        steps = get_veto_steps(best_of)
        veto_prefix = self._parse_known_veto(known_veto, active_maps, steps)
        veto_dist = compute_veto_map_distribution(
            steps,
            ban_l,
            pick_l,
            known_prefix=veto_prefix or None,
            inference_mode=veto_inference if best_of < 7 else "monte_carlo",
        )
        ser = predict_series_outcomes(
            active_maps,
            pred_maps.p_cal,
            best_of,
            veto_dist,
            wb_winner_map_advantage=wb_winner_map_advantage,
        )

        # Apply bounded situational intel if requested
        base_prob_a = float(ser.win_prob_a)
        eff_prob_a = base_prob_a
        applied_intel: list[dict[str, Any]] = []
        if with_intel:
            intel_svc = IntelAdjustmentService(self.db)
            eff_prob_a, applied_intel = intel_svc.apply_to_probability(
                base_prob_a,
                team_a_id=ta["team_id"],
                team_b_id=tb["team_id"],
                tournament_id=resolved_event_id,
                series_id=series_id,
                as_of_utc=ref,
            )

        mean_ep = float(np.mean(pred_maps.std_epistemic))
        ci_lo = max(0.0, eff_prob_a - 1.96 * mean_ep)
        ci_hi = min(1.0, eff_prob_a + 1.96 * mean_ep)

        # Softmax Ban probabilities on Step 0 / Step 1 for visual display
        ban_exps_a = np.exp(ban_l[0] - np.max(ban_l[0]))
        ban_probs_a = ban_exps_a / np.sum(ban_exps_a)
        ban_exps_b = np.exp(ban_l[1] - np.max(ban_l[1]))
        ban_probs_b = ban_exps_b / np.sum(ban_exps_b)

        map_matrix: list[dict[str, Any]] = []
        for idx, mname in enumerate(active_maps):
            sa = rad_a["map_pool"].get(mname, {})
            sb = rad_b["map_pool"].get(mname, {})
            raw_a = int(sa.get("raw_played", 0.0))
            tot_a = int(sa.get("team_series_total", 0.0))
            raw_b = int(sb.get("raw_played", 0.0))
            tot_b = int(sb.get("team_series_total", 0.0))
            map_matrix.append(
                {
                    "map_name": mname,
                    "p_win_a": round(float(pred_maps.p_cal[idx]), 4),
                    "p_win_b": round(1.0 - float(pred_maps.p_cal[idx]), 4),
                    "p_play": round(float(ser.map_play_probs.get(mname, 0.0)), 4),
                    "ban_prob_a": round(float(ban_probs_a[idx]), 4),
                    "ban_prob_b": round(float(ban_probs_b[idx]), 4),
                    "team_a_played": raw_a,
                    "team_a_series": tot_a,
                    "team_a_perma_ban": raw_a == 0 and tot_a >= 4,
                    "team_a_mu": sa.get("shrunk_mu", rad_a["glicko_mu"]),
                    "team_b_played": raw_b,
                    "team_b_series": tot_b,
                    "team_b_perma_ban": raw_b == 0 and tot_b >= 4,
                    "team_b_mu": sb.get("shrunk_mu", rad_b["glicko_mu"]),
                }
            )

        # Feature waterfall averaged over map play probability weights
        play_w = np.array([ser.map_play_probs.get(m, 1.0 / len(active_maps)) for m in active_maps])
        if np.sum(play_w) <= 0:
            play_w = np.ones(len(active_maps)) / len(active_maps)
        else:
            play_w = play_w / np.sum(play_w)

        def _logit_vec(p_arr: np.ndarray) -> np.ndarray:
            pc = np.clip(p_arr.astype(np.float64), 1e-5, 1.0 - 1e-5)
            return np.log(pc / (1.0 - pc))

        if v2_state is not None:
            if pred_maps.attributions is not None and pred_maps.attributions.shape[1] == len(FEATURE_NAMES_V3):
                avg_attr = np.sum(pred_maps.attributions * play_w[:, None], axis=0)
                top_idx = sorted(
                    range(len(FEATURE_NAMES_V3)),
                    key=lambda idx_f: abs(float(avg_attr[idx_f])),
                    reverse=True,
                )[:12]
                waterfall = [
                    {
                        "feature": FEATURE_NAMES_V3[i],
                        "logit_contribution": round(float(avg_attr[i]), 4),
                        "raw_diff": round(
                            float(np.sum(np.nan_to_num(pred_x[:, i], nan=0.0) * play_w)), 4
                        ),
                    }
                    for i in top_idx
                ]
            else:
                # Grouped counterfactual logit attribution for GBDT / Neural / Ensemble models
                base_logits = _logit_vec(pred_maps.p_cal)
                group_names = (
                    "core_ratings",
                    "vrs_factors",
                    "recency_form",
                    "map_strength_bp",
                    "tactical_sides_economy",
                    "roster_stability",
                    "schedule_fatigue",
                    "h2h_shrinkage",
                    "sos_indirect",
                    "match_context",
                    "roster_player_value",
                    "roster_core_leadership",
                    "roster_synergy_transition",
                    "roster_uncertainty",
                )
                pert_batches = [
                    mask_features_to_neutral(
                        pred_x,
                        [s.name for s in FEATURE_REGISTRY if s.group == grp],
                    )
                    for grp in group_names
                ]
                X_pert = np.vstack(pert_batches).astype(np.float32)
                tau_pert = np.tile(pred_tau, len(group_names))
                p_pert = model.predict_map_proba(X_pert, tau_pert).p_cal
                m_cnt = len(active_maps)
                waterfall = []
                for g_i, grp in enumerate(group_names):
                    gl = _logit_vec(p_pert[g_i * m_cnt : (g_i + 1) * m_cnt])
                    delta_l = float(np.sum((base_logits - gl) * play_w))
                    waterfall.append(
                        {
                            "feature": f"group:{grp}",
                            "logit_contribution": round(delta_l, 4),
                            "raw_diff": 0.0,
                        }
                    )
                waterfall.sort(key=lambda r: -abs(float(r["logit_contribution"])))
        elif pred_maps.attributions is not None:
            avg_attr = np.sum(pred_maps.attributions * play_w[:, None], axis=0)
            waterfall = [
                {
                    "feature": FEATURE_NAMES[i],
                    "logit_contribution": round(float(avg_attr[i]), 4),
                    "raw_diff": round(float(np.sum(X[:, i] * play_w)), 4),
                }
                for i in range(len(FEATURE_NAMES))
            ]
        else:
            waterfall = [
                {
                    "feature": FEATURE_NAMES[i],
                    "logit_contribution": 0.0,
                    "raw_diff": round(float(np.sum(X[:, i] * play_w)), 4),
                }
                for i in range(len(FEATURE_NAMES))
            ]

        # Counterfactual no-H2H series probability & rich H2H analysis report
        if v2_state is not None:
            cf_x = mask_features_to_neutral(pred_x, H2H_FEATURE_NAMES)
        else:
            cf_x = pred_x.copy()
            if cf_x.shape[1] > 5:
                cf_x[:, 5] = 0.0
        cf_map_probs = model.predict_map_proba(cf_x, pred_tau).p_cal
        cf_ser = predict_series_outcomes(
            active_maps,
            cf_map_probs,
            best_of,
            veto_dist,
            wb_winner_map_advantage=wb_winner_map_advantage,
        )
        cf_prob_a = float(cf_ser.win_prob_a)
        h2h_prob_delta = base_prob_a - cf_prob_a
        h2h_direction = (
            "favors_team_a"
            if h2h_prob_delta > 0.0015
            else ("favors_team_b" if h2h_prob_delta < -0.0015 else "neutral")
        )
        h2h_state = v2_state if v2_state is not None else self._get_v2_state_cached(ref, live_latest=latest)
        with self.db.connect() as conn:
            p_lookup = {
                str(r["player_id"]): str(r["canonical_handle"])
                for r in conn.execute("SELECT player_id, canonical_handle FROM players").fetchall()
            }
        h2h_report = h2h_state.build_h2h_report(
            team_a_id=ta["team_id"],
            team_a_name=ta["canonical_name"],
            team_b_id=tb["team_id"],
            team_b_name=tb["canonical_name"],
            as_of_utc=ref,
            best_of=best_of,
            lan_flag=lan_flag,
            player_name_lookup=p_lookup,
        )
        h2h_report["model_impact"] = {
            "current_model_prob_a": round(base_prob_a, 4),
            "counterfactual_no_h2h_prob_a": round(cf_prob_a, 4),
            "h2h_prob_delta": round(h2h_prob_delta, 4),
            "impact_direction": h2h_direction,
        }

        # Multi-model comparison if registered V4 entries / artifacts / fast fits exist
        model_comparison: list[dict[str, Any]] = []
        for cmp_id in ("M1_VRS", "M2_GlobalGlicko2", "M5_SymLogit", "M6_LightGBM", "M12_StackedEnsemble"):
            if cmp_id == mid:
                model_comparison.append(
                    {"model_id": cmp_id, "win_prob_a": round(base_prob_a, 4)}
                )
                continue
            try:
                reg_cmp = self._registered_inference_entry(cmp_id, ref)
                if reg_cmp is not None and v2_state is not None:
                    cm_obj = self._load_cached_artifact(Path(reg_cmp["artifact_path"])).model_obj
                    cm_x, cm_tau = pred_x, pred_tau
                else:
                    cm_path = self.models_dir / f"{cmp_id}.pkl"
                    if cm_path.is_file():
                        cm_obj = self._load_cached_artifact(cm_path).model_obj
                        cm_x, cm_tau = X, tau
                    elif cmp_id in ("M1_VRS", "M2_GlobalGlicko2"):
                        cm_obj = create_model(cmp_id)
                        cm_x, cm_tau = X, tau
                    else:
                        continue
                cm_p = cm_obj.predict_map_proba(cm_x, cm_tau).p_cal
                cm_ser = predict_series_outcomes(active_maps, cm_p, best_of, veto_dist)
                model_comparison.append(
                    {"model_id": cmp_id, "win_prob_a": round(float(cm_ser.win_prob_a), 4)}
                )
            except Exception:
                continue

        # Representative MR12 round score distribution on the highest-play-probability map
        top_map_idx = int(np.argmax(play_w))
        p_top = float(pred_maps.p_cal[top_map_idx])
        q_est = 0.5 + 0.14 * max(-2.5, min(2.5, math.log(max(1e-4, p_top) / max(1e-4, 1.0 - p_top))))
        mr12_sample = mr12_round_score_distribution(q_est, q_est)

        veto_timeline = [
            {
                "step": idx + 1,
                "actor": "team_a" if actor == 0 else "team_b",
                "action": action,
                "locked_map": active_maps[veto_prefix[idx][1]] if idx < len(veto_prefix) else None,
            }
            for idx, (actor, action) in enumerate(steps)
        ]

        n_veto_obs = int(self._fit_veto_weights_cached(ref)["total_obs"])
        return {
            "team_a": {
                "team_id": ta["team_id"],
                "name": ta["canonical_name"],
                "core_id": rad_a["core_id"],
                "vrs_points": rad_a["vrs_points"],
                "glicko_mu": rad_a["glicko_mu"],
                "low_sample": rad_a["low_sample"],
                "radar": rad_a["radar"],
            },
            "team_b": {
                "team_id": tb["team_id"],
                "name": tb["canonical_name"],
                "core_id": rad_b["core_id"],
                "vrs_points": rad_b["vrs_points"],
                "glicko_mu": rad_b["glicko_mu"],
                "low_sample": rad_b["low_sample"],
                "radar": rad_b["radar"],
            },
            "best_of": best_of,
            "model_id": mid,
            "model_version": model_version,
            "calibrator": calibrator_kind,
            "rule_preset_id": rule_preset_id,
            "rule_version": rule_version,
            "map_pool_era": era_id,
            "win_prob_a": round(eff_prob_a, 4),
            "win_prob_b": round(1.0 - eff_prob_a, 4),
            "base_win_prob_a": round(base_prob_a, 4),
            "epistemic_ci_95": [round(ci_lo, 4), round(ci_hi, 4)],
            "score_distribution": {k: round(v, 4) for k, v in ser.score_distribution.items()},
            "map_matrix": map_matrix,
            "veto_timeline": veto_timeline,
            "feature_waterfall": waterfall,
            "h2h_analysis": h2h_report,
            "model_comparison": model_comparison,
            "mr12_top_map": {"map_name": active_maps[top_map_idx], **mr12_sample},
            "intel_applied": bool(applied_intel),
            "applied_intel": applied_intel,
            "prediction_mode": "pit_research_replay" if (research_replay or as_of_utc is not None) else "live_future",
            "quality_mode": quality_mode,
            "device": device,
            "device_actual": dev_res.resolved_device,
            "device_fallback_reason": dev_res.fallback_reason,
            "scenario": scenario,
            "veto_mode": veto_mode,
            "veto_evidence": {
                "observed_veto_steps": n_veto_obs,
                "basis": "observed_veto_corpus" if n_veto_obs > 0 else "map_pool_heuristic_prior_only",
            },
            "data_health": self.check_prediction_data_health([ta["team_id"], tb["team_id"]], ref),
        }

    # ------------------------------------------------------------------
    # Simulation & Pick'Em
    # ------------------------------------------------------------------

    def _resolve_map_pool_era(self, as_of_utc: datetime) -> tuple[tuple[str, ...], str]:
        ref_s = format_utc(ensure_utc(as_of_utc))
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT era_id, active_maps_json FROM map_pool_eras
                WHERE effective_from_utc <= ? AND (effective_to_utc IS NULL OR effective_to_utc > ?)
                ORDER BY effective_from_utc DESC LIMIT 1
                """,
                (ref_s, ref_s),
            ).fetchone()
        if row is not None:
            try:
                parsed = tuple(str(m) for m in json.loads(str(row["active_maps_json"])))
                if len(parsed) >= 5:
                    return parsed, str(row["era_id"])
            except Exception:
                pass
        era = get_map_pool_era(as_of_utc)
        return tuple(era.maps), era.era_id

    def _build_pairwise_matrices(
        self,
        team_ids: list[str],
        as_of_utc: datetime,
        *,
        model_id: str = "M5_SymLogit",
        include_bo5: bool = False,
        live_latest: bool = False,
        scenario: str = "baseline",
        rule_version: str | None = None,
        veto_mode: str = "legacy_dp",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        _ = include_bo5
        mid = self.resolve_effective_model_id(model_id)
        active_maps, era_id = self._resolve_map_pool_era(as_of_utc)
        key = (
            self._db_fingerprint(),
            tuple(team_ids),
            self._model_cache_token(mid, as_of_utc),
            str(rule_version or "default"),
            str(veto_mode),
            era_id,
            active_maps,
            scenario,
            int(as_of_utc.timestamp() // 300) if live_latest else format_utc(as_of_utc),
        )

        def cached() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
            with self._pit_lock:
                result = self._pairwise_cache.get(key)
                if result is None:
                    return None
                self._pairwise_cache.move_to_end(key)
                self._pairwise_stats["hits"] += 1
                return result[0].copy(), result[1].copy(), result[2].copy(), result[3].copy()

        hit = cached()
        if hit is not None:
            return hit

        while True:
            leader = False
            with self._pairwise_build_lock:
                hit = cached()
                if hit is not None:
                    return hit
                ev = self._pairwise_inflight.get(key)
                if ev is None:
                    ev = threading.Event()
                    self._pairwise_inflight[key] = ev
                    self._pairwise_stats["misses"] += 1
                    leader = True
            if not leader:
                ev.wait(timeout=120.0)
                hit = cached()
                if hit is not None:
                    return hit
                continue
            try:
                self._pairwise_stats["builds"] += 1
                matrices = self._calculate_pairwise_matrices(
                    team_ids,
                    as_of_utc,
                    model_id=mid,
                    include_bo5=True,
                    live_latest=live_latest,
                    scenario=scenario,
                    active_maps=active_maps,
                )
                with self._pit_lock:
                    self._pairwise_cache[key] = tuple(x.copy() for x in matrices)
                    while len(self._pairwise_cache) > 24:
                        self._pairwise_cache.popitem(last=False)
                return matrices[0].copy(), matrices[1].copy(), matrices[2].copy(), matrices[3].copy()
            finally:
                with self._pairwise_build_lock:
                    done = self._pairwise_inflight.pop(key, None)
                    if done is not None:
                        done.set()

    def _calculate_pairwise_matrices(
        self,
        team_ids: list[str],
        as_of_utc: datetime,
        *,
        model_id: str,
        include_bo5: bool,
        live_latest: bool,
        scenario: str,
        active_maps: tuple[str, ...] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        fe = FeatureEngine(self.db, vrs_safety_lag_hours=self.config.ingest.vrs_safety_lag_hours)
        model, _, state, v2_state = self._inference_model(model_id, as_of_utc, live_latest=live_latest)
        resolved_maps = active_maps if active_maps is not None else get_active_map_pool(as_of_utc)
        active_maps = resolved_maps
        n = len(team_ids)
        p_bo1 = np.full((n, n), 0.5, dtype=np.float64)
        p_bo3 = np.full((n, n), 0.5, dtype=np.float64)
        p_bo5 = np.full((n, n), 0.5, dtype=np.float64)
        snaps = [state.snapshot_team(tid, as_of_utc, active_maps) for tid in team_ids]
        if v2_state is not None:
            sig_vals: list[float] = []
            for idx, tid in enumerate(team_ids):
                base_phi = max(0.06, min(0.35, float(snaps[idx].glicko_global.phi) / 400.0))
                lineup = v2_state.get_lineup(tid, as_of_utc)
                if lineup:
                    ri_t = v2_state.roster_intel.assess_team(
                        team_id=tid,
                        lineup=lineup,
                        as_of_utc=as_of_utc,
                        team_glicko_mu=float(snaps[idx].glicko_global.mu),
                        team_glicko_phi=float(snaps[idx].glicko_global.phi),
                        fast_mode=True,
                    )
                    sig_vals.append(max(base_phi, min(0.45, 0.55 * ri_t.uncertainty.sigma_team_logit)))
                else:
                    sig_vals.append(base_phi)
            sigma_team = np.array(sig_vals, dtype=np.float32)
        else:
            sigma_team = np.array(
                [max(0.06, min(0.35, float(s.glicko_global.phi) / 400.0)) for s in snaps],
                dtype=np.float32,
            )

        # Vectorized feature extraction across all pairs x active maps (v2 Champion/Zoo if available, else v1)
        pair_feats: list[Any] = []
        v2_vecs: list[np.ndarray] = []
        v2_taus: list[float] = []

        pairs_ij: list[tuple[int, int]] = []
        for i in range(n):
            for j in range(i + 1, n):
                pairs_ij.append((i, j))
                for m in active_maps:
                    if v2_state is not None:
                        vx, vt = v2_state.extract_matchup(
                            team1_id=team_ids[i],
                            team2_id=team_ids[j],
                            map_name=m,
                            as_of_utc=as_of_utc,
                            best_of=3,
                            lan_flag=True,
                            map_order=2,
                        )
                        v2_vecs.append(vx)
                        v2_taus.append(vt)
                    else:
                        pair_feats.append(
                            fe.extract_matchup_at(
                                team1_id=team_ids[i],
                                team2_id=team_ids[j],
                                map_name=m,
                                best_of=3,
                                lan_flag=True,
                                as_of_utc=as_of_utc,
                                state=state,
                            )
                        )
        if pairs_ij:
            if v2_state is not None:
                features = np.vstack(v2_vecs).astype(np.float32)
                uncertainty = np.asarray(v2_taus, dtype=np.float32)
                self._apply_scenario(features, uncertainty, scenario, v2=True)
                p_all = model.predict_map_proba(features, uncertainty).p_cal
            else:
                X_all = np.vstack([f.x for f in pair_feats]).astype(np.float64)
                tau_all = np.array([f.tau_ab for f in pair_feats], dtype=np.float64)
                self._apply_scenario(X_all, tau_all, scenario, v2=False)
                p_all = model.predict_map_proba(X_all, tau_all).p_cal
            m_cnt = len(active_maps)
            steps1 = get_veto_steps(1)
            steps3 = get_veto_steps(3)
            steps5 = get_veto_steps(5) if include_bo5 else []
            for p_idx, (i, j) in enumerate(pairs_ij):
                p_maps = p_all[p_idx * m_cnt : (p_idx + 1) * m_cnt]
                ban_l, pick_l = compute_ban_pick_logits(
                    active_maps,
                    snaps[i].map_stats,
                    snaps[j].map_stats,
                    snaps[i].glicko_global.mu,
                    snaps[j].glicko_global.mu,
                )
                s1 = predict_series_outcomes(
                    active_maps, p_maps, 1, compute_veto_map_distribution(steps1, ban_l, pick_l)
                )
                s3 = predict_series_outcomes(
                    active_maps, p_maps, 3, compute_veto_map_distribution(steps3, ban_l, pick_l)
                )
                p_bo1[i, j], p_bo1[j, i] = s1.win_prob_a, s1.win_prob_b
                p_bo3[i, j], p_bo3[j, i] = s3.win_prob_a, s3.win_prob_b
                if include_bo5:
                    s5 = predict_series_outcomes(
                        active_maps, p_maps, 5, compute_veto_map_distribution(steps5, ban_l, pick_l)
                    )
                    p_bo5[i, j], p_bo5[j, i] = s5.win_prob_a, s5.win_prob_b

        return p_bo1, p_bo3, p_bo5, sigma_team

    @staticmethod
    def _apply_scenario(x: np.ndarray, tau: np.ndarray, scenario: str, *, v2: bool) -> None:
        if scenario == "conservative":
            tau *= 0.85
        elif scenario in ("recent_form", "lan_weighted"):
            from stratcast.features.registry import FEATURE_INDEX_BY_NAME

            if v2:
                name = "form_ewma_30d_diff" if scenario == "recent_form" else "lan_winrate_180d_diff"
                index = FEATURE_INDEX_BY_NAME[name]
            else:
                index = 4 if scenario == "recent_form" else 7
            x[:, index] *= 1.4

    def _parse_locked_matches(
        self, locks: list[str] | None, team_ids: list[str]
    ) -> dict[tuple[str, str], str]:
        out: dict[tuple[str, str], str] = {}
        if not locks:
            return out
        tset = set(team_ids)
        for item in locks:
            txt = item.strip()
            if not txt:
                continue
            if ">" in txt:
                w_raw, l_raw = txt.split(">", 1)
                wt = self.resolve_team(w_raw)["team_id"]
                lt = self.resolve_team(l_raw)["team_id"]
                if wt not in tset or lt not in tset:
                    raise StratcastError(ErrorCode.INVALID_LOCKED_STATE, f"Team in lock '{txt}' not in target stage")
                out[(wt, lt)] = wt
        return out

    def _resolve_stage(
        self, event_query: str, stage_query: str | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        detail = self.get_event_detail(event_query, include_series=False)
        stages = detail["stages"]
        if not stages:
            raise StratcastError(ErrorCode.INVALID_RULE_PRESET, f"No stages found for event {event_query}")
        chosen = stages[0]
        if stage_query:
            sq = stage_query.strip().lower()
            matched = [
                s
                for s in stages
                if s["stage_id"].lower() == sq or sq in s["stage_name"].lower() or sq in s["stage_id"].lower()
            ]
            if not matched:
                raise StratcastError(ErrorCode.UNKNOWN_ENTITY, f"Stage '{stage_query}' not found in {event_query}")
            chosen = matched[0]
        return detail["tournament"], chosen

    def _resolve_stage_rule_with_meta(
        self, tourney: dict[str, Any], stage: dict[str, Any]
    ) -> tuple[StageConfig, str | None, str | None]:
        format_name = stage["stage_type"]
        stage_id = str(stage["stage_id"])
        preset_id = tourney.get("rule_preset_id")
        if preset_id and (self.config.rules_dir / f"{preset_id}.yaml").is_file():
            raw_overrides = tourney.get("rule_overrides_json")
            overrides = RuleOverrides.model_validate_json(str(raw_overrides)) if raw_overrides else None
            preset = load_rule_preset(str(preset_id), rules_dir=self.config.rules_dir, overrides=overrides)
            candidates = [rule for rule in preset.stages if rule.type == format_name]
            stage_label = normalize_entity_key(str(stage["stage_name"]))
            for rule in candidates:
                if normalize_entity_key(rule.id.replace("_", " ")) == stage_label:
                    return rule, preset.preset_id, preset.version
            order = int(stage.get("stage_order", 0)) - 1
            if 0 <= order < len(preset.stages) and preset.stages[order].type == format_name:
                return preset.stages[order], preset.preset_id, preset.version
            if len(candidates) == 1:
                return candidates[0], preset.preset_id, preset.version
        team_count = int(stage["team_count"])
        if format_name == "swiss":
            return SwissStageConfig(id=stage_id, type="swiss", team_count=team_count), None, None
        if format_name == "single_elim":
            return SingleElimStageConfig(id=stage_id, type="single_elim", team_count=team_count), None, None
        if format_name == "double_elim":
            return DoubleElimStageConfig(id=stage_id, type="double_elim", team_count=team_count), None, None
        if format_name == "gsl":
            return GslStageConfig(id=stage_id, type="gsl", team_count=team_count), None, None
        if format_name == "round_robin":
            return RoundRobinStageConfig(id=stage_id, type="round_robin", team_count=team_count), None, None
        raise StratcastError(ErrorCode.INVALID_RULE_PRESET, f"Unsupported stage format '{format_name}'")

    def _stage_rule(self, tourney: dict[str, Any], stage: dict[str, Any]) -> StageConfig:
        cfg, _, _ = self._resolve_stage_rule_with_meta(tourney, stage)
        return cfg

    def _stage_series_at(
        self, stage_id: str, as_of_utc: datetime, *, include_maps: bool = True
    ) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            return StratcastRepository(conn).list_stage_series_as_of(stage_id, as_of_utc, include_maps=include_maps)

    def _extract_live_swiss_state(
        self,
        stage: dict[str, Any],
        stage_series: list[dict[str, Any]],
        team_ids: list[str],
        as_of_utc: datetime,
    ) -> tuple[dict[tuple[str, str], str], dict[int, list[tuple[str, str]]]]:
        """Use point-in-time fixtures and preserve confirmed results across formats."""
        tset = set(team_ids)
        live_locked: dict[tuple[str, str], str] = {}
        by_round: dict[int, list[tuple[str, str]]] = {}
        completed_by_round: dict[int, int] = {}
        for row in stage_series:
            a, b = row.get("team1_id"), row.get("team2_id")
            if a not in tset or b not in tset or a == b:
                continue
            if parse_utc(str(row["published_at_utc"])) > as_of_utc:
                continue
            ended = row.get("actual_end_utc")
            winner = row.get("winner_team_id")
            finished = row.get("status") == "finished" and winner in (a, b) and (
                not ended or parse_utc(str(ended)) <= as_of_utc
            )
            if finished:
                live_locked[(a, b)] = winner
            if stage.get("stage_type") != "swiss":
                continue
            match = re.search(r"(?:Round|R)\s*(\d+)", str(row.get("round_label") or ""), re.IGNORECASE)
            if match and 1 <= (round_no := int(match.group(1))) <= 5:
                by_round.setdefault(round_no, []).append((a, b))
                if finished:
                    completed_by_round[round_no] = completed_by_round.get(round_no, 0) + 1
        announced: dict[int, list[tuple[str, str]]] = {}
        if len(team_ids) == 16:
            for round_no, expected in enumerate((8, 8, 8, 6, 3), 1):
                if round_no in by_round:
                    announced[round_no] = by_round[round_no]
                # Only condition on later pairings once preceding outcomes are
                # all known, so the conditioning is compatible with every draw.
                if completed_by_round.get(round_no, 0) < expected:
                    break
        return live_locked, announced

    def _simulate_swiss_summaries(
        self, team_ids: list[str], p_bo1: np.ndarray, p_bo3: np.ndarray, sigma: np.ndarray,
        *, n_sims: int, seed: int, cfg: SwissStageConfig, locks: SimulationLockSpec,
        use_cuda: bool,
    ) -> list[dict[str, Any]]:
        kwargs = {
            "n_sims": n_sims, "seed": seed, "all_bo3": cfg.bo_policy == "all_bo3",
            "round1_pairing": cfg.round1_pairing,
        }
        if not use_cuda:
            cpu_locks = locks
            if cfg.round1_pairing == "custom_pairs" and 1 not in locks.announced_rounds:
                opening = build_stage_engine(cfg, team_ids).next_round()
                cpu_locks = SimulationLockSpec(
                    locked_winners=locks.locked_winners,
                    announced_rounds={**locks.announced_rounds, 1: [(m.team_a, m.team_b) for m in opening]},
                )
            return TournamentSimulator().simulate_swiss_stage(
                team_ids, p_bo1, p_bo3, sigma, locks=cpu_locks, **kwargs
            ).team_summaries
        from stratcast.simulation.gpu_kernel import simulate_swiss_batch_gpu

        indices = {t: i for i, t in enumerate(team_ids)}
        indexed = {(indices[a], indices[b]): indices[w] for (a, b), w in locks.locked_winners.items()}
        ann_idx: dict[int, list[tuple[int, int]]] = {
            int(rnd): [(indices[a], indices[b]) for a, b in pairs if a in indices and b in indices]
            for rnd, pairs in locks.announced_rounds.items()
        }
        if cfg.round1_pairing == "custom_pairs" and 1 not in ann_idx:
            opening = build_stage_engine(cfg, team_ids).next_round()
            ann_idx[1] = [(indices[m.team_a], indices[m.team_b]) for m in opening]
        result = simulate_swiss_batch_gpu(
            p_bo1,
            p_bo3,
            sigma_team=sigma,
            locked_winners=indexed,
            announced_rounds=ann_idx or None,
            device="cuda",
            **kwargs,
        )
        rows = []
        for i, tid in enumerate(team_ids):
            adv = float(result["advance_prob"][i])
            half_width = 1.2 * float(sigma[i]) * adv * (1.0 - adv)
            rows.append({
                "seed": i + 1, "team_id": tid, "p_advance": adv, "p_eliminate": 1.0 - adv,
                "mc_se": round(math.sqrt(adv * (1.0 - adv) / n_sims), 5),
                "epistemic_ci_95": [round(max(0.0, adv - half_width), 4), round(min(1.0, adv + half_width), 4)],
                **{key: float(result[key][i]) for key in ("p_3_0", "p_3_1", "p_3_2", "p_2_3", "p_1_3", "p_0_3")},
            })
        return rows

    def simulate_event(
        self,
        event_query: str,
        *,
        stage_query: str | None = None,
        n_sims: int = 50_000,
        seed: int = 42,
        locked_matches: list[str] | None = None,
        as_of_utc: datetime | None = None,
        model_id: str = "M5_SymLogit",
        research_replay: bool = False,
        precision_mode: str = "standard",
        device: str = "auto",
        scenario: str = "baseline",
    ) -> dict[str, Any]:
        tourney, stage = self._resolve_stage(event_query, stage_query)
        if stage.get("status") == "completed" and as_of_utc is None and not research_replay:
            raise StratcastError(
                ErrorCode.INVALID_LOCKED_STATE,
                f"Stage '{stage['stage_name']}' is already completed. Normal prediction/simulation is restricted to upcoming & ongoing events; use Backtest Center for historical research.",
            )
        requested_model = resolve_model_id(model_id)
        mid = "M5_SymLogit" if requested_model == "CHAMPION" and (research_replay or as_of_utc is not None) else self.resolve_effective_model_id(model_id)
        if as_of_utc is not None:
            ref = ensure_utc(as_of_utc)
        elif stage.get("status") == "completed" and research_replay:
            ref = parse_utc(str(tourney["start_date_utc"])) - timedelta(minutes=1)
        else:
            ref = utc_now()
        seeds = stage["seeds"]
        team_ids = [s["team_id"] for s in sorted(seeds, key=lambda x: x["seed"])]
        name_map = {s["team_id"]: s["team_name"] for s in seeds}

        stage_series = self._stage_series_at(stage["stage_id"], ref)
        if as_of_utc is not None:
            # Legacy seeds have no publication record. A historical cutoff can
            # only use entrants already visible in that snapshot.
            visible = {s[col] for s in stage_series for col in ("team1_id", "team2_id") if s[col]}
            team_ids = [tid for tid in team_ids if tid in visible]
            if len(team_ids) != len(seeds):
                raise StratcastError(
                    ErrorCode.INSUFFICIENT_SAMPLE, "Stage seed assignments are not available at this cutoff",
                    recoverable=True,
                )
        if not team_ids and stage_series:
            uniq: list[str] = []
            for s in stage_series:
                for col in ("team1_id", "team2_id"):
                    if s[col] and s[col] not in uniq:
                        uniq.append(s[col])
                        name_map.setdefault(s[col], s[col])
            team_ids = uniq

        user_locks = self._parse_locked_matches(locked_matches, team_ids)
        live_locked, announced_rounds = self._extract_live_swiss_state(
            stage, stage_series, team_ids, ref
        )
        official = {frozenset(pair): winner for pair, winner in live_locked.items()}
        for pair, winner in user_locks.items():
            if frozenset(pair) in official and official[frozenset(pair)] != winner:
                raise StratcastError(ErrorCode.INVALID_LOCKED_STATE, "A confirmed result cannot be changed in a forecast")
        effective_locks = {**live_locked, **user_locks}
        for sr in stage_series:
            sr["team1_name"] = name_map.get(sr["team1_id"], sr["team1_id"])
            sr["team2_name"] = name_map.get(sr["team2_id"], sr["team2_id"])

        cfg, rule_preset_id, rule_version = self._resolve_stage_rule_with_meta(tourney, stage)
        st_type = cfg.type
        n = len(team_ids)
        standard_swiss = isinstance(cfg, SwissStageConfig) and n == 16 and (
            cfg.wins_to_advance == 3 and cfg.losses_to_eliminate == 3
        )
        se_gpu_eligible = (
            isinstance(cfg, SingleElimStageConfig)
            and n >= 2
            and (n & (n - 1)) == 0
            and not cfg.has_third_place
            and not cfg.bye_seeds
            and not live_locked
            and not user_locks
        )
        dev_res = DeviceManager.for_workload(
            device,
            supports_cuda=(standard_swiss and cfg.round1_pairing in ("fold", "half_split", "custom_pairs"))
            or se_gpu_eligible,
            workload=f"{st_type} simulation with the selected rules and fixtures",
        )
        latest = as_of_utc is None and not research_replay
        model_version, calibrator_kind = self._resolve_model_exec_meta(mid, ref)
        if standard_swiss and isinstance(cfg, SwissStageConfig):
            p_bo1, p_bo3, _, sig = self._build_pairwise_matrices(
                team_ids, ref, model_id=mid, live_latest=latest, scenario=scenario,
                rule_version=rule_version,
            )
            base = self._simulate_swiss_summaries(
                team_ids, p_bo1, p_bo3, sig, n_sims=n_sims, seed=seed, cfg=cfg,
                locks=SimulationLockSpec(live_locked, announced_rounds), use_cuda=dev_res.use_gpu,
            )
            current = base if not user_locks else self._simulate_swiss_summaries(
                team_ids, p_bo1, p_bo3, sig, n_sims=n_sims, seed=seed, cfg=cfg,
                locks=SimulationLockSpec(effective_locks, announced_rounds), use_cuda=dev_res.use_gpu,
            )
            base_by_tid = {d["team_id"]: d["p_advance"] for d in base}
            rows_out = []
            for d in current:
                tid = d["team_id"]
                rows_out.append(
                    {
                        **d,
                        "team_name": name_map.get(tid, tid),
                        "delta_advance": round(d["p_advance"] - base_by_tid[tid], 4),
                    }
                )
            return {
                "tournament_id": tourney["tournament_id"],
                "tournament_name": tourney["name"],
                "stage_id": stage["stage_id"],
                "stage_name": stage["stage_name"],
                "stage_status": stage["status"],
                "stage_type": st_type,
                "rule_preset_id": rule_preset_id,
                "rule_version": rule_version,
                "n_sims": n_sims,
                "seed": seed,
                "locks_count": len(user_locks),
                "live_finished_count": len(live_locked),
                "team_standings": rows_out,
                "bracket_series": stage_series,
                "is_backtest": bool(research_replay or as_of_utc is not None),
                "prediction_mode": "pit_research_replay" if (research_replay or as_of_utc is not None) else "live_future",
                "precision_mode": precision_mode,
                "device": device,
                "device_actual": dev_res.resolved_device,
                "device_fallback_reason": dev_res.fallback_reason,
                "scenario": scenario,
                "model_id": mid,
                "model_version": model_version,
                "calibrator": calibrator_kind,
                "data_health": self.check_prediction_data_health(team_ids, ref),
            }

        # GPU fast path for unstarted power-of-2 Single Elimination brackets
        if se_gpu_eligible and dev_res.use_gpu and isinstance(cfg, SingleElimStageConfig):
            from stratcast.simulation.gpu_kernel import simulate_single_elim_batch_gpu

            p_bo1, p_bo3, p_bo5, _ = self._build_pairwise_matrices(
                team_ids, ref, model_id=mid, include_bo5=True, live_latest=latest, scenario=scenario,
                rule_version=rule_version,
            )
            p_by_bo = {1: p_bo1, 3: p_bo3, 5: p_bo5}
            se_gpu = simulate_single_elim_batch_gpu(
                p_by_bo[cfg.default_best_of],
                final_p_mat=p_by_bo[cfg.final_best_of],
                n_sims=n_sims,
                seed=seed,
                device="cuda" if dev_res.use_gpu else "cpu",
            )
            rows_out = [
                {
                    "seed": idx + 1,
                    "team_id": tid,
                    "team_name": name_map.get(tid, tid),
                    "p_champion": round(float(se_gpu["champion_prob"][idx]), 4),
                    "p_top2": round(float(se_gpu["final_prob"][idx]), 4),
                    "p_advance": round(float(se_gpu["top4_prob"][idx]), 4),
                    "delta_advance": 0.0,
                }
                for idx, tid in enumerate(team_ids)
            ]
            rows_out.sort(key=lambda r: (-r["p_champion"], -r["p_top2"], r["seed"]))
            return {
                "tournament_id": tourney["tournament_id"],
                "tournament_name": tourney["name"],
                "stage_id": stage["stage_id"],
                "stage_name": stage["stage_name"],
                "stage_type": st_type,
                "rule_preset_id": rule_preset_id,
                "rule_version": rule_version,
                "n_sims": n_sims,
                "seed": seed,
                "locks_count": len(user_locks),
                "team_standings": rows_out,
                "bracket_series": stage_series,
                "is_backtest": bool(research_replay or as_of_utc is not None),
                "prediction_mode": "pit_research_replay" if (research_replay or as_of_utc is not None) else "live_future",
                "precision_mode": precision_mode,
                "device": device,
                "device_actual": dev_res.resolved_device,
                "device_fallback_reason": dev_res.fallback_reason,
                "model_id": mid,
                "model_version": model_version,
                "calibrator": calibrator_kind,
                "scenario": scenario,
                "data_health": self.check_prediction_data_health(team_ids, ref),
            }

        # General elimination / GSL / Round Robin Monte Carlo simulation
        if n < 2:
            raise StratcastError(ErrorCode.INSUFFICIENT_SAMPLE, "Stage has fewer than 2 teams")
        p_bo1, p_bo3, p_bo5, sig = self._build_pairwise_matrices(
            team_ids, ref, model_id=mid, include_bo5=True, live_latest=latest, scenario=scenario,
            rule_version=rule_version,
        )
        n_bracket_sims = min(n_sims, 5_000)
        rng = np.random.default_rng(seed)
        idx_map = {t: i for i, t in enumerate(team_ids)}
        champ_counts = dict.fromkeys(team_ids, 0)
        top2_counts = dict.fromkeys(team_ids, 0)
        top4_counts = dict.fromkeys(team_ids, 0)

        series_by_pair: dict[frozenset[str], list[dict[str, Any]]] = {}
        for row in stage_series:
            if row["team1_id"] in idx_map and row["team2_id"] in idx_map:
                series_by_pair.setdefault(frozenset((row["team1_id"], row["team2_id"])), []).append(row)
        picks_by_pair = {frozenset(pair): winner for pair, winner in user_locks.items()}
        probabilities = {1: p_bo1, 3: p_bo3, 5: p_bo5}
        for _ in range(n_bracket_sims):
            eng = build_stage_engine(cfg, team_ids)
            seen: dict[frozenset[str], int] = {}
            while not eng.is_finished():
                round_no = eng.round_number + 1
                matches = eng.next_round(announced_rounds.get(round_no)) if isinstance(cfg, SwissStageConfig) else eng.next_round()
                if not matches:
                    if eng.is_finished():
                        break
                    raise StratcastError(ErrorCode.INVALID_LOCKED_STATE, "The selected format could not progress")
                for match in matches:
                    a, b = match.team_a, match.team_b
                    ia, ib = idx_map[a], idx_map[b]
                    pair = frozenset((a, b))
                    occurrence = seen.get(pair, 0)
                    official_rows = series_by_pair.get(pair, [])
                    real = official_rows[occurrence] if occurrence < len(official_rows) else None
                    seen[pair] = occurrence + 1
                    bo = int(real["best_of"]) if real and real.get("best_of") in probabilities else match.best_of
                    winner = real.get("winner_team_id") if real and real.get("status") == "finished" else None
                    if winner not in (a, b):
                        winner = picks_by_pair.get(pair)
                    if winner is None:
                        winner = a if rng.random() < probabilities[bo][ia, ib] else b
                    eng.report_result(a, b, winner)
            ranked = eng.final_rankings()
            ranks = [r.team_id for r in ranked] if isinstance(cfg, SwissStageConfig) else ranked
            champ_counts[ranks[0]] += 1
            if len(ranks) >= 2:
                top2_counts[ranks[0]] += 1
                top2_counts[ranks[1]] += 1
            for t in ranks[:4]:
                top4_counts[t] += 1

        rows_out = [
            {
                "seed": idx + 1,
                "team_id": tid,
                "team_name": name_map.get(tid, tid),
                "p_champion": round(champ_counts[tid] / n_bracket_sims, 4),
                "p_top2": round(top2_counts[tid] / n_bracket_sims, 4),
                "p_advance": round(top4_counts[tid] / n_bracket_sims, 4),
                "delta_advance": 0.0,
            }
            for idx, tid in enumerate(team_ids)
        ]
        rows_out.sort(key=lambda r: (-r["p_champion"], -r["p_top2"], r["seed"]))
        return {
            "tournament_id": tourney["tournament_id"],
            "tournament_name": tourney["name"],
            "stage_id": stage["stage_id"],
            "stage_name": stage["stage_name"],
            "stage_type": st_type,
            "rule_preset_id": rule_preset_id,
            "rule_version": rule_version,
            "n_sims": n_bracket_sims,
            "seed": seed,
            "locks_count": len(user_locks),
            "team_standings": rows_out,
            "bracket_series": stage_series,
            "is_backtest": bool(research_replay or as_of_utc is not None),
            "prediction_mode": "pit_research_replay" if (research_replay or as_of_utc is not None) else "live_future",
            "precision_mode": precision_mode,
            "device": device,
            "device_actual": dev_res.resolved_device,
            "device_fallback_reason": dev_res.fallback_reason,
            "model_id": mid,
            "model_version": model_version,
            "calibrator": calibrator_kind,
            "scenario": scenario,
            "data_health": self.check_prediction_data_health(team_ids, ref),
        }

    def optimize_pickem(
        self,
        event_query: str,
        *,
        stage_query: str | None = None,
        goal: str = "pass",
        n_sims: int = 50_000,
        seed: int = 42,
        lock_30: list[str] | None = None,
        lock_03: list[str] | None = None,
        lock_adv: list[str] | None = None,
        as_of_utc: datetime | None = None,
        model_id: str = "M5_SymLogit",
        exact: bool = False,
        device: str = "auto",
        scenario_locks: list[str] | None = None,
        projected_team_ids: list[str] | None = None,
        cancel_token: ComputeCancelToken | None = None,
    ) -> dict[str, Any]:
        if goal not in ("pass", "expected", "gold", "diamond"):
            raise StratcastError(ErrorCode.PICKEM_CONSTRAINT_CONFLICT, f"Unknown Pick'Em goal '{goal}'")
        tourney, stage = self._resolve_stage(event_query, stage_query)
        if stage["status"] == "completed" and as_of_utc is None:
            raise StratcastError(ErrorCode.INVALID_LOCKED_STATE, "Completed Pick'Em stages require an explicit research cutoff")
        swiss_pickem_cuda = stage.get("stage_type") == "swiss" and len(stage.get("seeds") or []) <= 16
        dev_res = DeviceManager.for_workload(
            device,
            supports_cuda=swiss_pickem_cuda,
            workload="Pick'Em optimization",
        )
        if cancel_token is not None:
            cancel_token.check()
        team_ids = [item["team_id"] for item in stage["seeds"]]
        _, rule_preset_id, rule_version = self._resolve_stage_rule_with_meta(tourney, stage)
        extra = self._parse_locked_matches(scenario_locks, team_ids) if team_ids else {}
        if extra:
            ref = ensure_utc(as_of_utc) if as_of_utc else utc_now()
            official, _ = self._extract_live_swiss_state(
                stage, self._stage_series_at(stage["stage_id"], ref, include_maps=False), team_ids, ref,
            )
            confirmed = {frozenset(pair): winner for pair, winner in official.items()}
            if any(confirmed.get(frozenset(pair), winner) != winner for pair, winner in extra.items()):
                raise StratcastError(ErrorCode.INVALID_LOCKED_STATE, "A forecast cannot override an official result")
        bundle, _, _, _, _ = self.pickem_svc.get_or_build_bundle(
            tourney["tournament_id"], stage_query=stage["stage_id"],
            model_id=model_id, n_sims=n_sims, seed=seed, as_of_utc=as_of_utc, extra_locks=extra,
            projected_team_ids=projected_team_ids,
        )
        model_ref = parse_utc(bundle.as_of_utc)
        _, calibrator_kind = self._resolve_model_exec_meta(bundle.model_id, model_ref)
        base = {
            "tournament_id": tourney["tournament_id"],
            "tournament_name": tourney["name"],
            "stage_id": stage["stage_id"],
            "stage_name": stage["stage_name"],
            "goal": goal,
            "model_id": bundle.model_id,
            "model_version": bundle.model_version,
            "calibrator": calibrator_kind,
            "rule_preset_id": rule_preset_id,
            "rule_version": rule_version,
            "device": device,
            "device_actual": dev_res.resolved_device,
            "device_fallback_reason": dev_res.fallback_reason,
            "seed": seed,
            "team_names": bundle.team_names,
            "is_backtest": as_of_utc is not None,
            "prediction_mode": "pit_research_replay" if as_of_utc is not None else "live_future",
        }
        if bundle.mode == "playoffs_bracket":
            assert bundle.sim_qf is not None and bundle.sim_sf is not None and bundle.sim_ch is not None
            trees = solve_playoff_128_trees(
                bundle.qf_pairs, bundle.sim_qf, bundle.sim_sf, bundle.sim_ch, bundle.team_ids,
                goal_mode="diamond" if goal == "diamond" else "gold",
                opt_qf_winners=bundle.opt_sim_qf,
                opt_sf_winners=bundle.opt_sim_sf,
                opt_champions=bundle.opt_sim_ch,
            )
            return {
                **base,
                "mode": "playoffs_128_trees",
                "solver_used": "exhaustive_128_trees",
                "evaluation_protocol": "independent_holdout_trajectories",
                "trees": [asdict(t) for t in trees],
            }

        assert bundle.opt_wins is not None and bundle.opt_losses is not None
        assert bundle.eval_wins is not None and bundle.eval_losses is not None
        res = optimize_pickem_saa(
            bundle.team_ids, bundle.opt_wins, bundle.opt_losses, bundle.eval_wins, bundle.eval_losses,
            goal_hits=bundle.ruleset.swiss_goal_hits,
            objective="expected" if goal == "expected" else "pass",
            advance_includes_3_0=bundle.ruleset.advance_includes_3_0,
            locked_30_teams=[self.resolve_team(t)["team_id"] for t in (lock_30 or [])],
            locked_03_teams=[self.resolve_team(t)["team_id"] for t in (lock_03 or [])],
            locked_adv_teams=[self.resolve_team(t)["team_id"] for t in (lock_adv or [])],
            use_exact_bnb=exact, seed=seed, use_cuda=dev_res.use_gpu, cancel_token=cancel_token,
        )
        return {**base, "mode": "swiss_10_slots", "result": asdict(res), "team_marginals": bundle.team_marginals}

    # ------------------------------------------------------------------
    # Backtesting, Intel & Settings
    # ------------------------------------------------------------------

    def run_backtest(
        self,
        *,
        start: str | None = None,
        end: str | None = None,
        window_mode: str = "expanding",
        model_ids: list[str] | None = None,
        ablate_feature: str | None = None,
        calibrator: str = "symmetric_beta",
        include_pickem_replay: bool = False,
    ) -> dict[str, Any]:
        bt = BacktestEngine(self.db, vrs_safety_lag_hours=self.config.ingest.vrs_safety_lag_hours)
        s_dt = parse_utc(f"{start}T00:00:00Z") if start and len(start) == 10 else (parse_utc(start) if start else None)
        e_dt = parse_utc(f"{end}T23:59:59Z") if end and len(end) == 10 else (parse_utc(end) if end else None)
        mids = [resolve_model_id(m) for m in model_ids] if model_ids else None
        cal = resolve_calibrator_kind(calibrator)
        rep = bt.run_walk_forward(
            model_ids=mids,
            start_utc=s_dt,
            end_utc=e_dt,
            window_mode=window_mode,
            calibrator_kind=cal,
            ablate_feature=ablate_feature,
            save_snapshot=True,
        )
        out = asdict(rep)
        if include_pickem_replay:
            out["pickem_replay"] = bt.run_pickem_replay(model_id="M5_SymLogit", n_sims_split=10_000)
        return out

    def list_backtest_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT pred_id, model_id, model_version, as_of_utc, payload_json, created_at_utc
                FROM prediction_snapshots
                WHERE is_backtest = 1
                ORDER BY created_at_utc DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["payload"] = json.loads(d.pop("payload_json"))
            out.append(d)
        return out

    def freeze_upcoming_predictions(
        self,
        *,
        horizon_hours: int = 72,
        model_id: str = "CHAMPION",
    ) -> dict[str, Any]:
        """Freeze immutable pre-match predictions (`is_backtest=0`) for upcoming scheduled series."""
        now = utc_now()
        now_s = format_utc(now)
        cutoff_s = format_utc(now + timedelta(hours=int(horizon_hours)))
        with self.db.connect() as conn:
            upcoming = conn.execute(
                """
                SELECT series_id, team1_id, team2_id, best_of, scheduled_at_utc
                FROM series
                WHERE status = 'scheduled'
                  AND superseded_at_utc IS NULL
                  AND team1_id IS NOT NULL
                  AND team2_id IS NOT NULL
                  AND scheduled_at_utc > ?
                  AND scheduled_at_utc <= ?
                ORDER BY scheduled_at_utc ASC
                """,
                (now_s, cutoff_s),
            ).fetchall()

        frozen: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        already_frozen = 0
        for row in upcoming:
            sid = str(row["series_id"])
            t1 = str(row["team1_id"])
            t2 = str(row["team2_id"])
            bo = int(row["best_of"] or 3)
            sched_s = str(row["scheduled_at_utc"])
            try:
                pred = self.predict_match(t1, t2, best_of=bo, series_id=sid, model_id=model_id)
            except StratcastError as exc:
                skipped.append({"series_id": sid, "code": exc.code.value, "message": exc.message})
                continue
            if pred.get("prediction_mode") != "live_future":
                skipped.append(
                    {"series_id": sid, "code": "NON_LIVE_FUTURE", "prediction_mode": pred.get("prediction_mode")}
                )
                continue

            pred_mid = str(pred["model_id"])
            with self.db.connect() as conn:
                exists = conn.execute(
                    """
                    SELECT 1 FROM prediction_snapshots
                    WHERE target_type = 'series' AND target_id = ? AND is_backtest = 0 AND model_id = ?
                    LIMIT 1
                    """,
                    (sid, pred_mid),
                ).fetchone()
                if exists is not None:
                    already_frozen += 1
                    continue
                pred_id = f"pre_{uuid.uuid4().hex[:12]}"
                payload = {
                    "series_id": sid,
                    "team1_id": t1,
                    "team2_id": t2,
                    "best_of": bo,
                    "scheduled_at_utc": sched_s,
                    "win_prob_team1": float(pred["win_prob_a"]),
                    "epistemic_ci_95": pred["epistemic_ci_95"],
                    "score_distribution": pred["score_distribution"],
                    "rule_version": pred["rule_version"],
                    "map_pool_era": pred["map_pool_era"],
                    "data_health": pred["data_health"],
                }
                conn.execute(
                    """
                    INSERT INTO prediction_snapshots (
                        pred_id, target_type, target_id, model_id, model_version,
                        as_of_utc, is_backtest, payload_json, created_at_utc
                    )
                    VALUES (?, 'series', ?, ?, ?, ?, 0, ?, ?)
                    """,
                    (
                        pred_id,
                        sid,
                        pred_mid,
                        str(pred["model_version"]),
                        now_s,
                        json.dumps(payload, default=str),
                        format_utc(utc_now()),
                    ),
                )
            frozen.append(
                {
                    "pred_id": pred_id,
                    "series_id": sid,
                    "model_id": pred_mid,
                    "win_prob_team1": payload["win_prob_team1"],
                    "scheduled_at_utc": sched_s,
                }
            )
        return {
            "frozen": frozen,
            "already_frozen": already_frozen,
            "skipped": skipped,
            "horizon_hours": int(horizon_hours),
        }

    def prospective_track_record(self) -> dict[str, Any]:
        """Score frozen pre-match snapshots (`is_backtest=0`) against finished series outcomes."""
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT ps.model_id, ps.payload_json, s.status AS series_status, s.winner_team_id
                FROM prediction_snapshots ps
                LEFT JOIN series s ON s.series_id = ps.target_id AND s.superseded_at_utc IS NULL
                WHERE ps.is_backtest = 0 AND ps.target_type = 'series'
                ORDER BY ps.created_at_utc ASC
                """
            ).fetchall()
        grouped: dict[str, list[tuple[float, float]]] = {}
        pending = 0
        for r in rows:
            if str(r["series_status"] or "") == "finished" and r["winner_team_id"]:
                payload = json.loads(r["payload_json"])
                y_val = 1.0 if str(r["winner_team_id"]) == str(payload["team1_id"]) else 0.0
                grouped.setdefault(str(r["model_id"]), []).append((y_val, float(payload["win_prob_team1"])))
            else:
                pending += 1
        by_model: dict[str, Any] = {}
        for mid, pairs in grouped.items():
            if len(pairs) < 2:
                by_model[mid] = {"n": len(pairs)}
                continue
            y_arr = np.asarray([y for y, _ in pairs], dtype=np.float64)
            p_arr = np.asarray([p for _, p in pairs], dtype=np.float64)
            metrics = compute_classification_metrics(y_arr, p_arr)
            by_model[mid] = {"n": len(pairs), **{k: v for k, v in metrics.items() if k != "n"}}
        return {"by_model": by_model, "pending": pending}

    def compare_models(
        self,
        *,
        start: str | None = None,
        end: str | None = None,
        model_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        mids = model_ids or ["M1_VRS", "M2_GlobalGlicko2", "M5_SymLogit", "M6_LightGBM", "M7_DynamicEnsemble"]
        return self.run_backtest(start=start, end=end, model_ids=mids, include_pickem_replay=False)

    def list_intel(self, *, team_id: str | None = None, as_of_utc: datetime | None = None) -> list[dict[str, Any]]:
        svc = IntelAdjustmentService(self.db)
        rows = svc.list_active_adjustments(team_id=team_id, as_of_utc=as_of_utc)
        with self.db.connect() as conn:
            tmap = {r["team_id"]: r["canonical_name"] for r in conn.execute("SELECT team_id, canonical_name FROM teams").fetchall()}
        for r in rows:
            r["team_name"] = tmap.get(r["team_id"], r["team_id"])
        return rows

    def add_intel(
        self,
        *,
        team_query: str,
        event_type: str,
        logit_delta: float,
        reason: str,
        reliability: float = 0.8,
        source_url: str | None = None,
        ttl_days: int = 7,
    ) -> dict[str, Any]:
        team = self.resolve_team(team_query)
        svc = IntelAdjustmentService(self.db)
        now = utc_now()
        adj_id = svc.add_adjustment(
            team_id=team["team_id"],
            event_type=event_type,
            logit_delta=logit_delta,
            reason=reason,
            reliability=reliability,
            source_url=source_url,
            effective_from_utc=now,
            effective_to_utc=now + timedelta(days=max(1, ttl_days)),
        )
        return {"adj_id": adj_id, "team_id": team["team_id"], "team_name": team["canonical_name"]}

    def list_conflicts(self) -> list[dict[str, Any]]:
        with self.db.connect() as conn:
            return [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT sr.series_id, sr.round_label, sr.team1_id, sr.team2_id,
                           sr.team1_score, sr.team2_score, sr.winner_team_id, sr.source,
                           tr.name AS tournament_name
                    FROM series sr
                    JOIN tournament_stages st ON sr.stage_id = st.stage_id
                    JOIN tournaments tr ON st.tournament_id = tr.tournament_id
                    WHERE sr.conflict_flagged = 1
                    ORDER BY sr.scheduled_at_utc DESC
                    """
                ).fetchall()
            ]

    def resolve_conflict(self, series_id: str) -> dict[str, Any]:
        with self.db.connect() as conn:
            conn.execute(
                "UPDATE series SET conflict_flagged = 0 WHERE series_id = ?",
                (series_id,),
            )
        return {"series_id": series_id, "resolved": True}

    def import_json_payload(self, payload: dict[str, Any]) -> dict[str, int]:
        tmp_path = self.cache_dir / f"manual_import_{uuid.uuid4().hex[:8]}.json"
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        try:
            stats = import_local_json(self.db, tmp_path, aliases_override_path=self.config.aliases_override_path)
            export_parquet_snapshots(self.db, self.config.snapshots_dir)
            return stats
        finally:
            tmp_path.unlink(missing_ok=True)

    def get_settings(self) -> dict[str, Any]:
        return {
            "db_path": str(self.db.db_path),
            "snapshots_dir": str(self.config.snapshots_dir),
            "rules_dir": str(self.config.rules_dir),
            "compute": self.config.compute.model_dump(),
            "ingest": self.config.ingest.model_dump(),
        }
