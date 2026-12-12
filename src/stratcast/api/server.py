"""Local-only FastAPI REST + SSE server + compiled React SPA host."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from stratcast.compute import (
    ComputeCancelToken,
    probe_hardware_capabilities,
    refresh_hardware_capabilities,
)
from stratcast.compute.benchmark import run_cpu_vs_gpu_benchmark
from stratcast.core.clock import format_utc, parse_utc, utc_now
from stratcast.core.config import load_config
from stratcast.core.errors import ErrorCode, StratcastError
from stratcast.features.registry import group_counts, list_features_by_group
from stratcast.features.store import FeatureStore
from stratcast.services.app_service import StratcastService, make_envelope


class PredictRequest(BaseModel):
    team_a: str
    team_b: str
    best_of: int = Field(default=3, ge=1, le=7)
    event_id: str | None = None
    known_veto: str | list[str] | None = None
    model_id: str = "CHAMPION"
    as_of_utc: str | None = None
    with_intel: bool = False
    lan_flag: bool = True
    veto_mode: str = "statistical"
    veto_inference: str = "pruned_dp"
    wb_winner_map_advantage: int = Field(default=0, ge=0, le=1)
    quality_mode: str = "standard"
    device: str = "auto"
    scenario: str = "baseline"
    series_id: str | None = None
    research_replay: bool = False


class SimulateRequest(BaseModel):
    event_id: str
    stage_id: str | None = None
    n_sims: int = Field(default=50_000, ge=1_000, le=500_000)
    seed: int = 42
    locked_matches: list[str] | None = None
    as_of_utc: str | None = None
    model_id: str = "CHAMPION"
    research_replay: bool = False
    precision_mode: str = "standard"
    device: str = "auto"
    scenario: str = "baseline"


class PickemRequest(BaseModel):
    event_id: str
    stage_id: str | None = None
    goal: str = "pass"
    n_sims: int = Field(default=50_000, ge=2_000, le=200_000)
    seed: int = 42
    lock_30: list[str] | None = None
    lock_03: list[str] | None = None
    lock_adv: list[str] | None = None
    as_of_utc: str | None = None
    scenario_locks: list[str] | None = None
    projected_team_ids: list[str] | None = None
    model_id: str = "M5_SymLogit"
    device: str = "auto"


class SyncRequest(BaseModel):
    source: str = "all"
    since: str | None = None
    offline: bool = False


class TrainRequest(BaseModel):
    model_id: str = "M5_SymLogit"
    cutoff_utc: str | None = None
    calibrator: str = "symmetric_beta"


class BacktestRequest(BaseModel):
    start: str | None = None
    end: str | None = None
    window_mode: str = "expanding"
    model_ids: list[str] | None = None
    ablate_feature: str | None = None
    calibrator: str = "symmetric_beta"
    include_pickem_replay: bool = False


class IntelCreateRequest(BaseModel):
    team: str
    event_type: str = "standin"
    logit_delta: float = Field(ge=-1.2, le=1.2)
    reason: str
    reliability: float = Field(default=0.8, ge=0.0, le=1.0)
    source_url: str | None = None
    ttl_days: int = Field(default=7, ge=1, le=90)


class ImportPayloadRequest(BaseModel):
    payload: dict[str, Any]


class AssetSyncRequest(BaseModel):
    teams_limit: int = Field(default=80, ge=0, le=300)
    players_limit: int = Field(default=120, ge=0, le=500)
    team_ids: list[str] | None = None
    player_ids: list[str] | None = None
    force_refresh: bool = False


class FavoriteRequest(BaseModel):
    entity_type: str
    entity_id: str
    active: bool = True


class CompareTeamsRequest(BaseModel):
    team_a: str
    team_b: str
    model_id: str = "M5_SymLogit"
    as_of_utc: str | None = None


class ComparePlayersRequest(BaseModel):
    player_a: str
    player_b: str
    as_of_utc: str | None = None


class CompareRostersRequest(BaseModel):
    team_a: str | None = None
    players_a: list[str] | None = None
    team_b: str | None = None
    players_b: list[str] | None = None
    as_of_utc: str | None = None


class BracketEvaluateRequest(BaseModel):
    event_id: str
    stage_id: str | None = None
    picks: dict[str, str] | None = None
    mode: str = "standard"
    model_id: str = "M5_SymLogit"
    auto_fill: str | None = None
    n_sims: int = Field(default=20_000, ge=2_000, le=100_000)
    seed: int = 42
    as_of_utc: str | None = None
    include_mc: bool = True
    device: str = "auto"


class BracketScenarioSaveRequest(BaseModel):
    scenario_id: str | None = None
    name: str
    event_id: str
    stage_id: str
    model_id: str = "M5_SymLogit"
    mode: str = "standard"
    picks: dict[str, str] = Field(default_factory=dict)


class PickemPrepareRequest(BaseModel):
    event_id: str
    stage_id: str | None = None
    model_id: str = "M5_SymLogit"
    n_sims: int = Field(default=40_000, ge=2_000, le=200_000)
    seed: int = 42
    as_of_utc: str | None = None
    projected_team_ids: list[str] | None = None


class PickemEvaluateRequest(BaseModel):
    event_id: str
    stage_id: str | None = None
    picks_30: list[str] = Field(default_factory=list)
    picks_adv: list[str] = Field(default_factory=list)
    picks_03: list[str] = Field(default_factory=list)
    locked_30: list[str] = Field(default_factory=list)
    locked_adv: list[str] = Field(default_factory=list)
    locked_03: list[str] = Field(default_factory=list)
    qf_winners: list[str] = Field(default_factory=list)
    sf_winners: list[str] = Field(default_factory=list)
    champion: str | None = None
    goal: str = "gold"
    model_id: str = "M5_SymLogit"
    n_sims: int = Field(default=40_000, ge=2_000, le=200_000)
    seed: int = 42
    as_of_utc: str | None = None
    include_swaps: bool = True
    include_optimal_comparison: bool = False
    scenario_locks: list[str] | None = None
    projected_team_ids: list[str] | None = None


class PickemSheetSaveRequest(BaseModel):
    sheet_id: str | None = None
    name: str
    event_id: str
    stage_id: str
    picks: dict[str, Any]
    locked: dict[str, Any] = Field(default_factory=dict)
    model_id: str = "M5_SymLogit"
    is_submitted_snapshot: bool = False
    as_of_utc: str | None = None


class PickemTrackRequest(BaseModel):
    counterfactual_locks: list[str] | None = None
    model_id: str | None = None
    n_sims: int = Field(default=40_000, ge=2_000, le=200_000)


class RosterCounterfactualRequest(BaseModel):
    team_id: str
    remove_players: list[str] = Field(default_factory=list)
    add_players: list[str] = Field(default_factory=list)
    new_lineup: list[str] | None = None
    new_igl: str | None = None
    new_coach: str | None = None
    role_overrides: dict[str, Any] | None = None
    opponent_team_id: str | None = None
    best_of: int = Field(default=3, ge=1, le=7)
    is_standin: bool = False
    model_id: str = "CHAMPION"
    as_of_utc: str | None = None


def create_app(
    *,
    db_path: Path | str | None = None,
    web_dist_dir: Path | str | None = None,
    start_live_scheduler: bool = True,
) -> FastAPI:
    svc = StratcastService(config=load_config(), db_path=db_path)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
        scheduler_active = bool(start_live_scheduler and svc.config.start_live_scheduler)
        if scheduler_active:
            svc.live.start_scheduler()
        try:
            yield
        finally:
            if scheduler_active:
                svc.live.stop_scheduler()

    app = FastAPI(title="Stratcast Alpha Local API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173", "http://127.0.0.1:8420", "http://localhost:8420"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.stratcast_service = svc
    app.state.uvicorn_server = None
    app.state.uvicorn_exited = None
    app.state.shutdown_requested = False
    jobs: dict[str, dict[str, Any]] = {}
    cancel_tokens: dict[str, ComputeCancelToken] = {}
    jobs_lock = threading.Lock()

    def _spawn_job(kind: str, fn: Any) -> str:
        jid = f"job_{uuid.uuid4().hex[:10]}"
        tok = ComputeCancelToken()
        with jobs_lock:
            if kind == "pickem_exact" and any(v["kind"] == kind and v["status"] == "running" for v in jobs.values()):
                raise StratcastError(ErrorCode.CROSS_SOURCE_CONFLICT, "An exact Pick'Em job is already running", recoverable=True)
            # Evict oldest finished jobs so long-running local servers keep bounded memory
            if len(jobs) >= 100:
                finished_ids = [
                    k for k, v in jobs.items() if v.get("status") in ("completed", "failed", "cancelled")
                ]
                for old_id in finished_ids[: max(1, len(jobs) - 90)]:
                    jobs.pop(old_id, None)
                    cancel_tokens.pop(old_id, None)
            cancel_tokens[jid] = tok
            jobs[jid] = {
                "job_id": jid,
                "kind": kind,
                "status": "running",
                "progress": 5,
                "message": f"Started {kind} job",
                "result": None,
                "error": None,
            }

        def _worker() -> None:
            def _progress(pct: int, msg: str) -> None:
                with jobs_lock:
                    jobs[jid]["progress"] = pct
                    jobs[jid]["message"] = msg

            try:
                tok.check()
                res = fn(_progress, tok)
                tok.check()
                with jobs_lock:
                    jobs[jid]["status"] = "completed"
                    jobs[jid]["progress"] = 100
                    jobs[jid]["message"] = f"Completed {kind}"
                    jobs[jid]["result"] = res
            except Exception as exc:
                with jobs_lock:
                    jobs[jid]["status"] = "cancelled" if "cancelled" in str(exc).lower() else "failed"
                    jobs[jid]["error"] = str(exc)
                    jobs[jid]["message"] = str(exc)

        threading.Thread(target=_worker, daemon=True).start()
        return jid

    @app.exception_handler(StratcastError)
    async def stratcast_error_handler(_req: Any, exc: StratcastError) -> JSONResponse:
        status_code = 409 if exc.code == ErrorCode.CROSS_SOURCE_CONFLICT else (400 if exc.code.value.startswith(("E3", "E5")) else 422)
        return JSONResponse(
            status_code=status_code,
            content=make_envelope(
                "api",
                None,
                meta=svc.build_meta(),
                error={
                    "code": exc.code.value,
                    "message": exc.message,
                    "recoverable": exc.recoverable,
                    "details": exc.details,
                },
            ),
        )

    dist_dir = _resolve_web_dist_dir(web_dist_dir)
    assets_dir = dist_dir / "assets"

    @app.get("/api/v1/health")
    def health() -> dict[str, Any]:
        payload = svc.doctor()
        payload["pid"] = os.getpid()
        payload["web_dist_ready"] = (dist_dir / "index.html").is_file()
        return make_envelope("doctor", payload, meta=svc.build_meta())

    @app.post("/api/v1/sync")
    def start_sync(req: SyncRequest) -> dict[str, Any]:
        jid = _spawn_job(
            "sync",
            lambda cb, _token: svc.sync(source=req.source, since=req.since, offline=req.offline, progress_cb=cb),
        )
        return make_envelope("sync", {"job_id": jid}, meta=svc.build_meta())

    @app.get("/api/v1/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        with jobs_lock:
            job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
        return make_envelope("job", dict(job), meta=svc.build_meta())

    @app.get("/api/v1/jobs/{job_id}/stream")
    async def stream_job(job_id: str) -> StreamingResponse:
        with jobs_lock:
            if job_id not in jobs:
                raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

        async def _events() -> AsyncGenerator[str, None]:
            while True:
                with jobs_lock:
                    snap = dict(jobs[job_id])
                yield f"data: {json.dumps(snap, ensure_ascii=False)}\n\n"
                if snap["status"] in ("completed", "failed", "cancelled"):
                    break
                await asyncio.sleep(0.35)

        return StreamingResponse(_events(), media_type="text/event-stream")

    @app.get("/api/v1/events")
    def list_events(
        status: str | None = Query(default=None),
        tier: str | None = Query(default=None),
        series: str | None = Query(default=None),
    ) -> dict[str, Any]:
        evs = svc.list_events(status=status, tier=tier, series_family=series)
        return make_envelope("events", {"events": evs, "count": len(evs)}, meta=svc.build_meta())

    @app.get("/api/v1/events/{tournament_id:path}")
    def event_detail(tournament_id: str) -> dict[str, Any]:
        return make_envelope("event_detail", svc.knowledge.get_event_dossier(tournament_id), meta=svc.build_meta())

    @app.post("/api/v1/predict")
    def predict(req: PredictRequest) -> dict[str, Any]:
        as_of_dt = parse_utc(req.as_of_utc) if req.as_of_utc else None
        res = svc.predict_match(
            req.team_a,
            req.team_b,
            best_of=req.best_of,
            event_query=req.event_id,
            known_veto=req.known_veto,
            model_id=req.model_id,
            as_of_utc=as_of_dt,
            with_intel=req.with_intel,
            lan_flag=req.lan_flag,
            veto_mode=req.veto_mode,
            veto_inference=req.veto_inference,
            wb_winner_map_advantage=req.wb_winner_map_advantage,
            quality_mode=req.quality_mode,
            device=req.device,
            scenario=req.scenario,
            series_id=req.series_id,
            research_replay=req.research_replay,
        )
        return make_envelope(
            "predict",
            res,
            meta=svc.build_meta(
                as_of_utc=as_of_dt,
                model_id=res.get("model_id", req.model_id),
                model_version=res.get("model_version", "unknown"),
                calibrator=res.get("calibrator", "symmetric_beta"),
            ),
        )

    @app.post("/api/v1/simulate")
    def simulate(req: SimulateRequest) -> dict[str, Any]:
        as_of_dt = parse_utc(req.as_of_utc) if req.as_of_utc else None
        res = svc.simulate_event(
            req.event_id,
            stage_query=req.stage_id,
            n_sims=req.n_sims,
            seed=req.seed,
            locked_matches=req.locked_matches,
            as_of_utc=as_of_dt,
            model_id=req.model_id,
            research_replay=req.research_replay,
            precision_mode=req.precision_mode,
            device=req.device,
            scenario=req.scenario,
        )
        return make_envelope(
            "simulate",
            res,
            meta=svc.build_meta(
                as_of_utc=as_of_dt,
                model_id=res["model_id"],
                model_version=res.get("model_version"),
                calibrator=res.get("calibrator", "symmetric_beta"),
            ),
        )

    def _optimize_pickem(req: PickemRequest, *, token: ComputeCancelToken | None = None) -> dict[str, Any]:
        as_of_dt = parse_utc(req.as_of_utc) if req.as_of_utc else None
        return svc.optimize_pickem(
            req.event_id, stage_query=req.stage_id, goal=req.goal, n_sims=req.n_sims, seed=req.seed,
            lock_30=req.lock_30, lock_03=req.lock_03, lock_adv=req.lock_adv, as_of_utc=as_of_dt,
            model_id=req.model_id, exact=token is not None, device=req.device, cancel_token=token,
            scenario_locks=req.scenario_locks, projected_team_ids=req.projected_team_ids,
        )

    @app.post("/api/v1/pickem/optimize")
    def pickem_optimize(req: PickemRequest) -> dict[str, Any]:
        res = _optimize_pickem(req)
        return make_envelope("pickem", res, meta=svc.build_meta(
            as_of_utc=parse_utc(req.as_of_utc) if req.as_of_utc else None,
            model_id=res["model_id"], model_version=res["model_version"],
            calibrator=res.get("calibrator", "symmetric_beta"),
        ))

    @app.post("/api/v1/pickem/optimize/jobs", status_code=202)
    def pickem_optimize_exact(req: PickemRequest) -> dict[str, Any]:
        def run(progress: Any, token: ComputeCancelToken) -> dict[str, Any]:
            progress(10, "Preparing stage and solving exact Pick'Em")
            return _optimize_pickem(req, token=token)
        return make_envelope("pickem_exact", {"job_id": _spawn_job("pickem_exact", run)}, meta=svc.build_meta())

    @app.get("/api/v1/teams")
    def list_teams(
        q: str | None = Query(default=None),
        region: str | None = Query(default=None),
        min_rank: int | None = Query(default=None),
        max_rank: int | None = Query(default=None),
        min_glicko: float | None = Query(default=None),
        active_only: bool = Query(default=False),
        min_tier: str | None = Query(default=None),
        favorite_only: bool = Query(default=False),
        sort_by: str = Query(default="vrs_rank"),
        sort_dir: str = Query(default="asc"),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        res = svc.knowledge.list_teams_rich(
            query=q,
            region=region,
            min_rank=min_rank,
            max_rank=max_rank,
            min_glicko=min_glicko,
            active_only=active_only,
            min_tier=min_tier,
            favorite_only=favorite_only,
            sort_by=sort_by,
            sort_dir=sort_dir,
            limit=limit,
            offset=offset,
        )
        return make_envelope("teams", res, meta=svc.build_meta())

    @app.get("/api/v1/teams/{team_id:path}")
    def team_profile(team_id: str, as_of_utc: str | None = Query(default=None)) -> dict[str, Any]:
        dt = parse_utc(as_of_utc) if as_of_utc else None
        return make_envelope("team_profile", svc.knowledge.get_team_dossier(team_id, as_of_utc=dt), meta=svc.build_meta(as_of_utc=dt))

    # ------------------------------------------------------------------
    # Knowledge Base: Search, Previews, Favorites, Players, Maps, Matches, Assets, Compare
    # ------------------------------------------------------------------

    @app.get("/api/v1/search")
    def global_search(
        q: str = Query(default=""),
        types: str | None = Query(default=None),
        limit: int = Query(default=30, ge=1, le=100),
    ) -> dict[str, Any]:
        t_list = [x.strip() for x in types.split(",") if x.strip()] if types else None
        return make_envelope("search", svc.knowledge.global_search(q, types=t_list, limit=limit), meta=svc.build_meta())

    @app.get("/api/v1/preview/{entity_type}/{entity_id:path}")
    def quick_preview(entity_type: str, entity_id: str) -> dict[str, Any]:
        return make_envelope("preview", svc.knowledge.get_quick_preview(entity_type, entity_id), meta=svc.build_meta())

    @app.get("/api/v1/favorites")
    def get_favorites(entity_type: str | None = Query(default=None)) -> dict[str, Any]:
        rows = svc.knowledge.list_favorites(entity_type=entity_type)
        return make_envelope("favorites", {"favorites": rows, "count": len(rows)}, meta=svc.build_meta())

    @app.post("/api/v1/favorites")
    def set_favorite(req: FavoriteRequest) -> dict[str, Any]:
        return make_envelope("favorite_set", svc.knowledge.set_favorite(req.entity_type, req.entity_id, req.active), meta=svc.build_meta())

    @app.get("/api/v1/players")
    def list_players(
        q: str | None = Query(default=None),
        team_id: str | None = Query(default=None),
        historical_team_id: str | None = Query(default=None),
        country_code: str | None = Query(default=None),
        role: str | None = Query(default=None),
        active_only: bool = Query(default=False),
        favorite_only: bool = Query(default=False),
        sort_by: str = Query(default="rating"),
        sort_dir: str = Query(default="desc"),
        limit: int = Query(default=100, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        res = svc.knowledge.list_players_rich(
            query=q,
            team_id=team_id,
            historical_team_id=historical_team_id,
            country_code=country_code,
            role=role,
            active_only=active_only,
            favorite_only=favorite_only,
            sort_by=sort_by,
            sort_dir=sort_dir,
            limit=limit,
            offset=offset,
        )
        return make_envelope("players", res, meta=svc.build_meta())

    @app.get("/api/v1/players/{player_id:path}")
    def player_dossier(player_id: str, as_of_utc: str | None = Query(default=None)) -> dict[str, Any]:
        dt = parse_utc(as_of_utc) if as_of_utc else None
        return make_envelope("player_detail", svc.knowledge.get_player_dossier(player_id, as_of_utc=dt), meta=svc.build_meta(as_of_utc=dt))

    @app.get("/api/v1/maps/pool-history")
    def map_pool_history() -> dict[str, Any]:
        eras = svc.knowledge.get_map_pool_history()
        return make_envelope("map_pool_history", {"eras": eras, "count": len(eras)}, meta=svc.build_meta())

    @app.get("/api/v1/maps")
    def list_maps(
        category: str | None = Query(default=None),
        pool_status: str | None = Query(default=None),
    ) -> dict[str, Any]:
        return make_envelope("maps", svc.knowledge.list_maps_rich(category=category, pool_status=pool_status), meta=svc.build_meta())

    @app.get("/api/v1/maps/{map_id:path}")
    def map_dossier(
        map_id: str,
        window_days: int | None = Query(default=None),
        tier: str | None = Query(default=None),
    ) -> dict[str, Any]:
        return make_envelope("map_detail", svc.knowledge.get_map_dossier(map_id, window_days=window_days, tier=tier), meta=svc.build_meta())

    @app.get("/api/v1/matches")
    def list_matches(
        q: str | None = Query(default=None),
        event_id: str | None = Query(default=None),
        team_id: str | None = Query(default=None),
        player_id: str | None = Query(default=None),
        map_name: str | None = Query(default=None),
        best_of: int | None = Query(default=None),
        status: str | None = Query(default=None),
        limit: int = Query(default=60, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        res = svc.knowledge.list_matches_rich(
            query=q,
            event_id=event_id,
            team_id=team_id,
            player_id=player_id,
            map_name=map_name,
            best_of=best_of,
            status=status,
            limit=limit,
            offset=offset,
        )
        return make_envelope("matches", res, meta=svc.build_meta())

    @app.get("/api/v1/matches/{series_id:path}")
    def match_dossier(
        series_id: str,
        include_replay: bool = Query(default=False),
        model_id: str = Query(default="M5_SymLogit"),
    ) -> dict[str, Any]:
        return make_envelope(
            "match_detail",
            svc.knowledge.get_match_dossier(series_id, include_replay_prediction=include_replay, model_id=model_id),
            meta=svc.build_meta(model_id=model_id),
        )

    @app.get("/api/v1/assets/registry")
    def asset_registry(entity_type: str | None = Query(default=None), limit: int = Query(default=200, ge=1, le=1000)) -> dict[str, Any]:
        rows = svc.assets.list_asset_registry(entity_type=entity_type, limit=limit)
        return make_envelope("asset_registry", {"assets": rows, "count": len(rows)}, meta=svc.build_meta())

    @app.post("/api/v1/assets/sync")
    def asset_sync(req: AssetSyncRequest) -> dict[str, Any]:
        res = svc.sync_media(
            teams_limit=req.teams_limit,
            players_limit=req.players_limit,
            team_ids=req.team_ids,
            player_ids=req.player_ids,
            force_refresh=req.force_refresh,
        )
        return make_envelope("asset_sync", res, meta=svc.build_meta())

    @app.get("/api/v1/assets/{entity_type}/{entity_id:path}")
    def get_asset(
        request: Request,
        entity_type: str,
        entity_id: str,
        theme: str = Query(default="dark"),
        lang: str = Query(default="en"),
        as_of_utc: str | None = Query(default=None),
    ) -> Response:
        dt = parse_utc(as_of_utc) if as_of_utc else None
        payload, mime, meta = svc.assets.get_or_create_asset(
            entity_type, entity_id, theme=theme, as_of_utc=dt, lang=lang
        )
        etag = f'"{meta.get("sha256", "")}"' if meta.get("sha256") else None
        headers = {
            "Cache-Control": "no-cache",
            "X-Content-Type-Options": "nosniff",
        }
        if etag:
            headers["ETag"] = etag
            if request.headers.get("if-none-match") == etag:
                return Response(status_code=304, headers=headers)
        if mime.lower().startswith("image/svg"):
            headers["Content-Security-Policy"] = "default-src 'none'; style-src 'unsafe-inline'; sandbox"
        return Response(content=payload, media_type=mime, headers=headers)

    @app.post("/api/v1/compare/teams")
    def compare_teams(req: CompareTeamsRequest) -> dict[str, Any]:
        dt = parse_utc(req.as_of_utc) if req.as_of_utc else None
        return make_envelope(
            "compare_teams",
            svc.knowledge.compare_teams(req.team_a, req.team_b, as_of_utc=dt, model_id=req.model_id),
            meta=svc.build_meta(as_of_utc=dt, model_id=req.model_id),
        )

    @app.post("/api/v1/compare/players")
    def compare_players(req: ComparePlayersRequest) -> dict[str, Any]:
        dt = parse_utc(req.as_of_utc) if req.as_of_utc else None
        return make_envelope(
            "compare_players",
            svc.knowledge.compare_players(req.player_a, req.player_b, as_of_utc=dt),
            meta=svc.build_meta(as_of_utc=dt),
        )

    @app.post("/api/v1/compare/rosters")
    def compare_rosters(req: CompareRostersRequest) -> dict[str, Any]:
        dt = parse_utc(req.as_of_utc) if req.as_of_utc else None
        return make_envelope(
            "compare_rosters",
            svc.knowledge.compare_rosters(
                team_a_query=req.team_a,
                players_a=req.players_a,
                team_b_query=req.team_b,
                players_b=req.players_b,
                as_of_utc=dt,
            ),
            meta=svc.build_meta(as_of_utc=dt),
        )

    # ------------------------------------------------------------------
    # Visual Bracket Workbench & Interactive Pick'Em Editor
    # ------------------------------------------------------------------

    @app.post("/api/v1/bracket/evaluate")
    def bracket_evaluate(req: BracketEvaluateRequest) -> dict[str, Any]:
        dt = parse_utc(req.as_of_utc) if req.as_of_utc else None
        res = svc.bracket.evaluate_bracket(
            req.event_id,
            stage_query=req.stage_id,
            picks=req.picks,
            mode=req.mode,
            model_id=req.model_id,
            auto_fill=req.auto_fill,
            n_sims=req.n_sims,
            seed=req.seed,
            as_of_utc=dt,
            include_mc=req.include_mc,
            device=req.device,
        )
        return make_envelope(
            "bracket_evaluate",
            res,
            meta=svc.build_meta(
                as_of_utc=dt,
                model_id=res["model_id"],
                model_version=res.get("model_version"),
                calibrator=res.get("calibrator", "symmetric_beta"),
            ),
        )

    @app.get("/api/v1/bracket/scenarios")
    def list_bracket_scenarios(event_id: str | None = Query(default=None), stage_id: str | None = Query(default=None)) -> dict[str, Any]:
        rows = svc.bracket.list_scenarios(event_id=event_id, stage_id=stage_id)
        return make_envelope("bracket_scenarios", {"scenarios": rows, "count": len(rows)}, meta=svc.build_meta())

    @app.post("/api/v1/bracket/scenarios")
    def save_bracket_scenario(req: BracketScenarioSaveRequest) -> dict[str, Any]:
        row = svc.bracket.save_scenario(
            scenario_id=req.scenario_id,
            name=req.name,
            event_id=req.event_id,
            stage_id=req.stage_id,
            model_id=req.model_id,
            mode=req.mode,
            picks=req.picks,
        )
        return make_envelope("bracket_scenario_save", row, meta=svc.build_meta(model_id=req.model_id))

    @app.delete("/api/v1/bracket/scenarios/{scenario_id}")
    def delete_bracket_scenario(scenario_id: str) -> dict[str, Any]:
        return make_envelope("bracket_scenario_delete", svc.bracket.delete_scenario(scenario_id), meta=svc.build_meta())

    @app.post("/api/v1/pickem/prepare")
    def pickem_prepare(req: PickemPrepareRequest) -> dict[str, Any]:
        dt = parse_utc(req.as_of_utc) if req.as_of_utc else None
        res = svc.pickem_svc.prepare_stage_pickem(
            req.event_id,
            stage_query=req.stage_id,
            model_id=req.model_id,
            n_sims=req.n_sims,
            seed=req.seed,
            as_of_utc=dt,
            projected_team_ids=req.projected_team_ids,
        )
        return make_envelope(
            "pickem_prepare",
            res,
            meta=svc.build_meta(
                as_of_utc=dt,
                model_id=res["model_id"],
                model_version=res["model_version"],
                calibrator=res.get("calibrator", "symmetric_beta"),
            ),
        )

    @app.post("/api/v1/pickem/evaluate")
    def pickem_evaluate(req: PickemEvaluateRequest) -> dict[str, Any]:
        dt = parse_utc(req.as_of_utc) if req.as_of_utc else None
        res = svc.pickem_svc.evaluate_sheet(
            req.event_id,
            stage_query=req.stage_id,
            picks_30=req.picks_30,
            picks_adv=req.picks_adv,
            picks_03=req.picks_03,
            locked_30=req.locked_30,
            locked_adv=req.locked_adv,
            locked_03=req.locked_03,
            qf_winners=req.qf_winners,
            sf_winners=req.sf_winners,
            champion=req.champion,
            goal=req.goal,
            model_id=req.model_id,
            n_sims=req.n_sims,
            seed=req.seed,
            as_of_utc=dt,
            include_swaps=req.include_swaps,
            include_optimal_comparison=req.include_optimal_comparison,
            scenario_locks=req.scenario_locks,
            projected_team_ids=req.projected_team_ids,
        )
        return make_envelope(
            "pickem_evaluate",
            res,
            meta=svc.build_meta(
                as_of_utc=dt,
                model_id=res["model_id"],
                model_version=res["model_version"],
                calibrator=res.get("calibrator", "symmetric_beta"),
            ),
        )

    @app.get("/api/v1/pickem/sheets")
    def list_pickem_sheets(event_id: str | None = Query(default=None), stage_id: str | None = Query(default=None)) -> dict[str, Any]:
        rows = svc.pickem_svc.list_sheets(event_id=event_id, stage_id=stage_id)
        return make_envelope("pickem_sheets", {"sheets": rows, "count": len(rows)}, meta=svc.build_meta())

    @app.post("/api/v1/pickem/sheets")
    def save_pickem_sheet(req: PickemSheetSaveRequest) -> dict[str, Any]:
        dt = parse_utc(req.as_of_utc) if req.as_of_utc else None
        row = svc.pickem_svc.save_sheet(
            sheet_id=req.sheet_id,
            name=req.name,
            event_id=req.event_id,
            stage_id=req.stage_id,
            picks=req.picks,
            locked=req.locked,
            model_id=req.model_id,
            is_submitted_snapshot=req.is_submitted_snapshot,
            as_of_utc=dt,
        )
        return make_envelope("pickem_sheet_save", row, meta=svc.build_meta(as_of_utc=dt, model_id=req.model_id))

    @app.delete("/api/v1/pickem/sheets/{sheet_id}")
    def delete_pickem_sheet(sheet_id: str) -> dict[str, Any]:
        return make_envelope("pickem_sheet_delete", svc.pickem_svc.delete_sheet(sheet_id), meta=svc.build_meta())

    @app.post("/api/v1/pickem/sheets/{sheet_id}/track")
    def track_pickem_sheet(sheet_id: str, req: PickemTrackRequest | None = None) -> dict[str, Any]:
        body = req or PickemTrackRequest()
        res = svc.pickem_svc.track_sheet(
            sheet_id,
            counterfactual_locks=body.counterfactual_locks,
            model_id=body.model_id,
            n_sims=body.n_sims,
        )
        return make_envelope("pickem_track", res, meta=svc.build_meta())

    @app.get("/api/v1/models")
    def list_models() -> dict[str, Any]:
        return make_envelope("models", {"models": svc.list_models()}, meta=svc.build_meta())

    @app.post("/api/v1/models/train")
    def train_model(req: TrainRequest) -> dict[str, Any]:
        cutoff_dt = parse_utc(req.cutoff_utc) if req.cutoff_utc else None
        res = svc.train_model(model_id=req.model_id, cutoff_utc=cutoff_dt, calibrator=req.calibrator)
        return make_envelope("train", res, meta=svc.build_meta(as_of_utc=cutoff_dt, calibrator=req.calibrator))

    @app.post("/api/v1/backtest/run")
    def run_backtest(req: BacktestRequest) -> dict[str, Any]:
        res = svc.run_backtest(
            start=req.start,
            end=req.end,
            window_mode=req.window_mode,
            model_ids=req.model_ids,
            ablate_feature=req.ablate_feature,
            calibrator=req.calibrator,
            include_pickem_replay=req.include_pickem_replay,
        )
        return make_envelope("backtest", res, meta=svc.build_meta())

    @app.get("/api/v1/backtest/runs")
    def list_backtest_runs() -> dict[str, Any]:
        return make_envelope("backtest_runs", {"runs": svc.list_backtest_runs()}, meta=svc.build_meta())

    @app.post("/api/v1/backtest/compare")
    def compare_models(req: BacktestRequest) -> dict[str, Any]:
        res = svc.compare_models(start=req.start, end=req.end, model_ids=req.model_ids)
        return make_envelope("compare_models", res, meta=svc.build_meta())

    @app.get("/api/v1/intel/adjustments")
    def get_intel(team_id: str | None = Query(default=None)) -> dict[str, Any]:
        return make_envelope("intel", {"adjustments": svc.list_intel(team_id=team_id)}, meta=svc.build_meta())

    @app.post("/api/v1/intel/adjustments")
    def create_intel(req: IntelCreateRequest) -> dict[str, Any]:
        res = svc.add_intel(
            team_query=req.team,
            event_type=req.event_type,
            logit_delta=req.logit_delta,
            reason=req.reason,
            reliability=req.reliability,
            source_url=req.source_url,
            ttl_days=req.ttl_days,
        )
        return make_envelope("intel_add", res, meta=svc.build_meta())

    @app.get("/api/v1/conflicts")
    def get_conflicts() -> dict[str, Any]:
        return make_envelope("conflicts", {"conflicts": svc.list_conflicts()}, meta=svc.build_meta())

    @app.post("/api/v1/conflicts/{series_id:path}/resolve")
    def resolve_conflict(series_id: str) -> dict[str, Any]:
        return make_envelope("conflict_resolve", svc.resolve_conflict(series_id), meta=svc.build_meta())

    @app.post("/api/v1/import")
    def manual_import(req: ImportPayloadRequest) -> dict[str, Any]:
        return make_envelope("import", svc.import_json_payload(req.payload), meta=svc.build_meta())

    @app.get("/api/v1/settings")
    def get_settings() -> dict[str, Any]:
        return make_envelope("settings", svc.get_settings(), meta=svc.build_meta())

    @app.post("/api/v1/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, Any]:
        tok = cancel_tokens.get(job_id)
        if tok is None:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
        tok.cancel()
        return make_envelope("job_cancel", {"job_id": job_id, "cancelled": True}, meta=svc.build_meta())

    @app.get("/api/v1/tournaments/custom/templates")
    def list_custom_templates() -> dict[str, Any]:
        rows = svc.custom_tournaments.list_templates()
        return make_envelope("custom_templates", {"templates": rows, "count": len(rows)}, meta=svc.build_meta())

    @app.post("/api/v1/tournaments/custom/templates")
    def save_custom_template(payload: dict[str, Any]) -> dict[str, Any]:
        res = svc.custom_tournaments.save_template(
            name=str(payload.get("name", "Custom Template")),
            description=str(payload.get("description", "")),
            spec_dict=dict(payload.get("spec") or payload),
            template_id=payload.get("template_id"),
        )
        return make_envelope("custom_template_save", res, meta=svc.build_meta())

    @app.post("/api/v1/tournaments/custom/teams/select")
    def select_custom_teams(payload: dict[str, Any]) -> dict[str, Any]:
        locked_raw = payload.get("locked_slots") or {}
        locked = {int(k): str(v) for k, v in locked_raw.items()}
        res = svc.custom_tournaments.select_teams(
            mode=str(payload.get("mode", "top_vrs")),
            n=int(payload.get("n", 16)),
            region=payload.get("region"),
            team_ids=payload.get("team_ids"),
            seed_by=str(payload.get("seed_by", "vrs")),
            random_seed=int(payload.get("random_seed", 42)),
            locked_slots=locked or None,
            search_query=payload.get("query"),
        )
        return make_envelope("custom_team_select", res, meta=svc.build_meta())

    @app.post("/api/v1/tournaments/custom/validate")
    def validate_custom_spec(payload: dict[str, Any]) -> dict[str, Any]:
        return make_envelope("custom_validate", svc.custom_tournaments.validate_spec(payload), meta=svc.build_meta())

    @app.post("/api/v1/tournaments/custom/import")
    def import_custom_tournament(payload: dict[str, Any]) -> dict[str, Any]:
        raw_text = str(payload.get("raw") or "")
        return make_envelope("custom_import", svc.custom_tournaments.import_spec(raw_text), meta=svc.build_meta())

    @app.post("/api/v1/tournaments/custom/simulate")
    def simulate_custom_tournament(payload: dict[str, Any]) -> dict[str, Any]:
        target = payload.get("tournament_id") or payload.get("spec") or payload
        res = svc.custom_tournaments.simulate_tournament(
            target,
            n_sims=int(payload.get("n_sims", 5000)),
            adaptive_target_se=payload.get("adaptive_target_se"),
            seed=int(payload.get("seed", 42)),
            model_id=payload.get("model_id"),
            model_mode=str(payload.get("model_mode", "balanced")),
            precision_mode=str(payload.get("precision_mode", "standard")),
            device=str(payload.get("device", "auto")),
            what_if_locks=payload.get("what_if_locks"),
            label=str(payload.get("label", "Run")),
            scenario=str(payload.get("scenario", "baseline")),
        )
        return make_envelope(
            "custom_simulate",
            res,
            meta=svc.build_meta(
                model_id=res.get("model_id", "M5_SymLogit"),
                model_version=res.get("model_version"),
                calibrator=res.get("calibrator", "symmetric_beta"),
            ),
        )

    @app.post("/api/v1/tournaments/custom/runs/compare")
    def compare_custom_runs(payload: dict[str, Any]) -> dict[str, Any]:
        run_ids = [str(x) for x in (payload.get("run_ids") or [])]
        return make_envelope("custom_compare_runs", svc.custom_tournaments.compare_runs(run_ids), meta=svc.build_meta())

    @app.get("/api/v1/tournaments/custom")
    def list_custom_tournaments() -> dict[str, Any]:
        rows = svc.custom_tournaments.list_tournaments()
        return make_envelope("custom_list", {"tournaments": rows, "count": len(rows)}, meta=svc.build_meta())

    @app.post("/api/v1/tournaments/custom")
    def create_custom_tournament(payload: dict[str, Any]) -> dict[str, Any]:
        res = svc.custom_tournaments.create_or_save_tournament(payload)
        return make_envelope("custom_save", res, meta=svc.build_meta())

    @app.get("/api/v1/tournaments/custom/{tournament_id}/export")
    def export_custom_tournament(tournament_id: str, fmt: str = Query(default="yaml")) -> dict[str, Any]:
        content = svc.custom_tournaments.export_spec(tournament_id, fmt=fmt)
        return make_envelope("custom_export", {"tournament_id": tournament_id, "format": fmt, "content": content}, meta=svc.build_meta())

    @app.get("/api/v1/tournaments/custom/{tournament_id}")
    def get_custom_tournament(tournament_id: str) -> dict[str, Any]:
        return make_envelope("custom_detail", svc.custom_tournaments.get_tournament(tournament_id), meta=svc.build_meta())

    @app.delete("/api/v1/tournaments/custom/{tournament_id}")
    def delete_custom_tournament(tournament_id: str) -> dict[str, Any]:
        return make_envelope("custom_delete", svc.custom_tournaments.delete_tournament(tournament_id), meta=svc.build_meta())

    @app.get("/api/v1/models/catalog")
    def model_lab_catalog() -> dict[str, Any]:
        return make_envelope("models_catalog", {"models": svc.model_lab.list_catalog()}, meta=svc.build_meta())

    @app.get("/api/v1/models/registry")
    def model_lab_registry() -> dict[str, Any]:
        rows = svc.model_lab.list_registry()
        return make_envelope("models_registry", {"entries": rows, "champion": svc.model_lab.get_champion_entry()}, meta=svc.build_meta())

    @app.get("/api/v1/models/experiments")
    def model_lab_experiments(limit: int = Query(default=30, ge=1, le=200)) -> dict[str, Any]:
        return make_envelope("models_experiments", {"experiments": svc.model_lab.list_experiments(limit=limit)}, meta=svc.build_meta())

    @app.post("/api/v1/models/lab/train")
    def model_lab_train(payload: dict[str, Any]) -> dict[str, Any]:
        res = svc.model_lab.train_and_register(
            str(payload.get("model_id", "M8_XGBoost")),
            device=str(payload.get("device", "auto")),
            calibrator_kind=str(payload.get("calibrator_kind", "symmetric_beta")),
            hyperparams=payload.get("hyperparams"),
            promote_if_best=bool(payload.get("promote_if_best", False)),
        )
        return make_envelope("models_lab_train", res, meta=svc.build_meta(model_id=res["model_id"]))

    @app.post("/api/v1/models/lab/walk-forward")
    def model_lab_walk_forward(payload: dict[str, Any]) -> dict[str, Any]:
        res = svc.model_lab.run_walk_forward_benchmark(
            model_ids=payload.get("model_ids"),
            device=str(payload.get("device", "auto")),
            n_splits=int(payload.get("n_splits", 4)),
        )
        return make_envelope("models_lab_wf", res, meta=svc.build_meta())

    @app.post("/api/v1/models/lab/hpo")
    def model_lab_hpo(payload: dict[str, Any]) -> dict[str, Any]:
        res = svc.model_lab.optimize_hyperparams(
            str(payload.get("model_id", "M8_XGBoost")),
            n_trials=int(payload.get("n_trials", 8)),
            device=str(payload.get("device", "auto")),
        )
        return make_envelope("models_lab_hpo", res, meta=svc.build_meta())

    @app.post("/api/v1/models/lab/evaluate-locked")
    def model_lab_evaluate_locked(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = payload or {}
        mids = body.get("model_ids") or ("M1_VRS", "M2_GlobalGlicko2", "M5_SymLogit")
        res = svc.model_lab.evaluate_locked_holdout(
            tuple(str(m) for m in mids),
            include_incumbent=bool(body.get("include_incumbent", True)),
            device=str(body.get("device", "auto")),
            calibrator_kind=str(body.get("calibrator_kind", "symmetric_beta")),
            promote_winner=bool(body.get("promote_winner", False)),
            register_candidates=bool(body.get("register_candidates", True)),
        )
        return make_envelope("models_lab_evaluate_locked", res, meta=svc.build_meta())

    @app.post("/api/v1/models/registry/initialize-m5")
    def model_lab_initialize_m5(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = payload or {}
        res = svc.model_lab.initialize_m5_champion_baseline(
            device=str(body.get("device", "cpu")),
            calibrator_kind=str(body.get("calibrator_kind", "symmetric_beta")),
            confirm=bool(body.get("confirm", False)),
        )
        return make_envelope("models_initialize_m5", res, meta=svc.build_meta(model_id=res["model_id"]))

    @app.post("/api/v1/models/registry/{entry_id}/promote")
    def model_lab_promote(entry_id: str) -> dict[str, Any]:
        return make_envelope("models_promote", svc.model_lab.promote_champion(entry_id), meta=svc.build_meta())

    @app.post("/api/v1/models/registry/rollback")
    def model_lab_rollback() -> dict[str, Any]:
        return make_envelope("models_rollback", svc.model_lab.rollback_champion(), meta=svc.build_meta())

    @app.get("/api/v1/models/decay-config")
    def model_lab_decay_config() -> dict[str, Any]:
        return make_envelope("models_decay_config", svc.model_lab.get_official_decay_config(), meta=svc.build_meta())

    @app.post("/api/v1/models/lab/experiment-decay")
    def model_lab_experiment_decay(payload: dict[str, Any]) -> dict[str, Any]:
        res = svc.model_lab.run_decay_sandbox_experiment(
            model_id=str(payload.get("model_id", "M5_SymLogit")),
            device=str(payload.get("device", "auto")),
            decay_overrides=payload.get("decay_overrides"),
            weighting_overrides=payload.get("weighting_overrides"),
            shrinkage_overrides=payload.get("shrinkage_overrides"),
            enable_h2h=bool(payload.get("enable_h2h", True)),
            enable_residuals=bool(payload.get("enable_residuals", True)),
        )
        return make_envelope("models_lab_experiment_decay", res, meta=svc.build_meta(model_id=res["model_id"]))

    @app.post("/api/v1/models/lab/optimize-decay")
    def model_lab_optimize_decay(payload: dict[str, Any]) -> dict[str, Any]:
        res = svc.model_lab.optimize_decay_hyperparams(
            model_id=str(payload.get("model_id", "M5_SymLogit")),
            n_trials=int(payload.get("n_trials", 12)),
            device=str(payload.get("device", "cpu")),
        )
        return make_envelope("models_lab_optimize_decay", res, meta=svc.build_meta(model_id=res["model_id"]))

    @app.get("/api/v1/features/list")
    def features_list(group: str | None = Query(default=None)) -> dict[str, Any]:
        rows = list_features_by_group(group=group)  # type: ignore[arg-type]
        return make_envelope("features_list", {"features": rows, "count": len(rows), "groups": group_counts()}, meta=svc.build_meta())

    @app.post("/api/v1/features/build")
    def features_build() -> dict[str, Any]:
        res = FeatureStore(svc.db).build_and_cache(
            utc_now(),
            out_path=svc.config.snapshots_dir / "features_v2.parquet",
        )
        return make_envelope("features_build", res, meta=svc.build_meta())

    @app.get("/api/v1/features/inspect/{team_id:path}")
    def features_inspect(team_id: str, map_name: str = Query(default="Mirage")) -> dict[str, Any]:
        t = svc.resolve_team(team_id)
        res = FeatureStore(svc.db).inspect_team_features(str(t["team_id"]), utc_now(), map_name=map_name)
        return make_envelope("features_inspect", res, meta=svc.build_meta())

    @app.get("/api/v1/gpu/status")
    def gpu_status(refresh: bool = Query(default=False)) -> dict[str, Any]:
        caps = refresh_hardware_capabilities() if refresh else probe_hardware_capabilities()
        return make_envelope("gpu_status", caps, meta=svc.build_meta())

    @app.post("/api/v1/gpu/benchmark")
    def gpu_benchmark(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = payload or {}
        res = run_cpu_vs_gpu_benchmark(
            n_sims=int(body.get("n_sims", 50_000)),
            n_pickem_cands=int(body.get("n_pickem_cands", 512)),
        )
        return make_envelope("gpu_benchmark", res, meta=svc.build_meta())

    @app.get("/api/v1/data/status")
    def data_status() -> dict[str, Any]:
        return make_envelope(
            "data_status",
            {
                "health": svc.check_prediction_data_health(),
                "batches": svc.agent_updater.list_batches(limit=25),
            },
            meta=svc.build_meta(),
        )

    @app.get("/api/v1/data/conflicts")
    def data_conflicts(status: str | None = Query(default="open")) -> dict[str, Any]:
        with svc.db.connect() as conn:
            q = "SELECT * FROM data_conflicts"
            args: list[Any] = []
            if status:
                q += " WHERE status = ?"
                args.append(status)
            q += " ORDER BY detected_at_utc DESC LIMIT 200"
            rows = [dict(r) for r in conn.execute(q, args).fetchall()]
        return make_envelope("data_conflicts", {"conflicts": rows, "count": len(rows)}, meta=svc.build_meta())

    @app.get("/api/v1/data/batches")
    def data_batches(limit: int = Query(default=30, ge=1, le=200)) -> dict[str, Any]:
        return make_envelope("data_batches", {"batches": svc.agent_updater.list_batches(limit=limit)}, meta=svc.build_meta())

    @app.post("/api/v1/data/batches/dry-run")
    def data_batch_dry_run(payload: dict[str, Any]) -> dict[str, Any]:
        return make_envelope("data_dry_run", svc.agent_updater.preview_batch(payload), meta=svc.build_meta())

    @app.post("/api/v1/data/batches/import")
    def data_batch_import(payload: dict[str, Any]) -> dict[str, Any]:
        res = svc.agent_updater.apply_batch(
            batch_id=payload.get("batch_id"),
            raw_payload=payload.get("payload") if "payload" in payload else (None if payload.get("batch_id") else payload),
            approve_review=bool(payload.get("approve_review", False)),
        )
        return make_envelope("data_import", res, meta=svc.build_meta())

    @app.post("/api/v1/data/batches/{batch_id}/rollback")
    def data_batch_rollback(batch_id: str) -> dict[str, Any]:
        return make_envelope("data_rollback", svc.agent_updater.rollback_batch(batch_id), meta=svc.build_meta())

    @app.get("/api/v1/schemas/{schema_name}")
    def get_json_schema(schema_name: str) -> dict[str, Any]:
        allowed = {
            "agent_data_update": Path("configs/schemas/agent_data_update.schema.json"),
            "custom_tournament": Path("configs/schemas/custom_tournament.schema.json"),
        }
        p = allowed.get(schema_name)
        if p is None or not p.is_file():
            raise HTTPException(status_code=404, detail=f"Schema '{schema_name}' not found")
        return make_envelope("schema", json.loads(p.read_text(encoding="utf-8")), meta=svc.build_meta())

    @app.get("/api/v1/predictions/overview")
    def predictions_overview() -> dict[str, Any]:
        sheets = svc.pickem_svc.list_sheets()
        scenarios = svc.bracket.list_scenarios()
        custom_t = svc.custom_tournaments.list_tournaments()
        with svc.db.connect() as conn:
            runs = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT r.run_id, r.tournament_id, t.name AS tournament_name, r.label, r.model_id,
                           r.device_actual, r.n_sims, r.elapsed_ms, r.created_at_utc
                    FROM custom_tournament_runs r
                    JOIN custom_tournaments t ON t.tournament_id = r.tournament_id
                    ORDER BY r.created_at_utc DESC LIMIT 30
                    """
                ).fetchall()
            ]
        return make_envelope(
            "predictions_overview",
            {
                "pickem_sheets": sheets,
                "bracket_scenarios": scenarios,
                "custom_tournaments": custom_t,
                "custom_runs": runs,
            },
            meta=svc.build_meta(),
        )

    @app.get("/api/v1/live/stream")
    def live_event_stream() -> StreamingResponse:
        return StreamingResponse(
            svc.live.event_bus.subscribe(heartbeat_sec=15.0),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/v1/live/matches")
    def live_matches(
        status: str | None = Query(default=None),
        tournament_id: str | None = Query(default=None),
        date_filter: str | None = Query(default=None),
        tier: str | None = Query(default=None),
        followed_only: bool = Query(default=False),
        limit: int = Query(default=80, ge=1, le=200),
    ) -> dict[str, Any]:
        rows = svc.live.tracker.list_matches(
            status_group=status,
            tournament_id=tournament_id,
            date_filter=date_filter,
            tier=tier,
            followed_only=followed_only,
            limit=limit,
        )
        return make_envelope(
            "live_matches",
            {
                "matches": rows,
                "count": len(rows),
                "scheduler": svc.live.get_scheduler_status(),
            },
            meta=svc.build_meta(),
        )

    @app.post("/api/v1/live/sync")
    def live_sync(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = payload or {}
        domain = str(body.get("domain") or "live")
        target_id = body.get("target_id")
        async_mode = bool(body.get("async", False))
        if async_mode:
            jid = _spawn_job(
                f"live_sync:{domain}",
                lambda _cb, _token: svc.live.sync_domain(domain, target_id=target_id, reason="manual_ui"),
            )
            return make_envelope("live_sync", {"job_id": jid, "status": "queued", "domain": domain}, meta=svc.build_meta())
        res = svc.live.sync_domain(domain, target_id=target_id, reason="manual_ui")
        return make_envelope("live_sync", res, meta=svc.build_meta())

    @app.post("/api/v1/live/sync/cancel")
    def live_sync_cancel(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = payload or {}
        return make_envelope(
            "live_sync_cancel",
            svc.live.cancel_sync(body.get("task_key")),
            meta=svc.build_meta(),
        )

    @app.get("/api/v1/live/timeline")
    def live_timeline(
        entity_type: str | None = Query(default=None),
        entity_id: str | None = Query(default=None),
        event_type: str | None = Query(default=None),
        verification_status: str | None = Query(default=None),
        followed_only: bool = Query(default=False),
        limit: int = Query(default=40, ge=1, le=200),
    ) -> dict[str, Any]:
        rows = svc.live.list_timeline(
            entity_type=entity_type,
            entity_id=entity_id,
            event_type=event_type,
            verification_status=verification_status,
            followed_only=followed_only,
            limit=limit,
        )
        return make_envelope("live_timeline", {"events": rows, "count": len(rows)}, meta=svc.build_meta())

    @app.get("/api/v1/live/sources")
    def live_sources() -> dict[str, Any]:
        sources = svc.live.registry.list_sources()
        for source in sources:
            if source["source_id"] == "liquipedia" and not svc.config.ingest.liquipedia_mediawiki_authorized:
                source.update(enabled=False, health_status="authorization_required")
        return make_envelope("live_sources", {"sources": sources}, meta=svc.build_meta())

    @app.post("/api/v1/live/sources/{source_id}/toggle")
    def live_source_toggle(source_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            updated = svc.live.registry.set_enabled(source_id, bool(payload.get("enabled", True)))
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return make_envelope("live_source_toggle", updated, meta=svc.build_meta())

    @app.post("/api/v1/live/sources/{source_id}/key")
    def live_source_key(source_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        api_key = payload.get("api_key")
        updated = svc.live.registry.configure_key(
            source_id,
            str(api_key) if api_key is not None else None,
            auto_enable=bool(payload.get("auto_enable", True)),
        )
        return make_envelope("live_source_key", updated, meta=svc.build_meta())

    @app.get("/api/v1/live/scheduler")
    def live_scheduler_get() -> dict[str, Any]:
        return make_envelope("live_scheduler", svc.live.get_scheduler_status(), meta=svc.build_meta())

    @app.post("/api/v1/live/scheduler")
    def live_scheduler_update(payload: dict[str, Any]) -> dict[str, Any]:
        res = svc.live.set_scheduler_controls(
            auto_enabled=payload.get("auto_enabled"),
            paused=payload.get("paused"),
            domain_intervals=payload.get("domain_intervals"),
            domain_enabled=payload.get("domain_enabled"),
            tier_filter=payload.get("tier_filter"),
        )
        return make_envelope("live_scheduler", res, meta=svc.build_meta())

    @app.get("/api/v1/data/center")
    def data_center_overview() -> dict[str, Any]:
        return make_envelope("data_center", svc.live.get_data_center_overview(), meta=svc.build_meta())

    @app.post("/api/v1/data/conflicts/{conflict_id:path}/resolve")
    def resolve_data_conflict(conflict_id: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = payload or {}
        next_status = "ignored" if body.get("status") == "ignored" else "resolved"
        note = str(body.get("note") or "Resolved via Data Center")
        with svc.db.connect() as conn:
            conn.execute(
                "UPDATE data_conflicts SET status = ?, resolved_at_utc = ?, resolution_note = ? WHERE conflict_id = ?",
                (next_status, format_utc(utc_now()), note, conflict_id),
            )
        return make_envelope(
            "data_conflict_resolve",
            {"conflict_id": conflict_id, "status": next_status},
            meta=svc.build_meta(),
        )

    @app.post("/api/v1/teams/{team_id:path}/refresh")
    def refresh_single_team(team_id: str) -> dict[str, Any]:
        t = svc.resolve_team(team_id)
        res = svc.live.sync_domain("teams", target_id=str(t["team_id"]), reason="on_demand_team")
        return make_envelope("team_refresh", res, meta=svc.build_meta())

    @app.post("/api/v1/players/{player_id:path}/refresh")
    def refresh_single_player(player_id: str) -> dict[str, Any]:
        p = svc.knowledge.resolve_player(player_id)
        res = svc.live.sync_domain("players", target_id=str(p["player_id"]), reason="on_demand_player")
        return make_envelope("player_refresh", res, meta=svc.build_meta())

    @app.post("/api/v1/events/{tournament_id:path}/refresh")
    def refresh_single_event(tournament_id: str) -> dict[str, Any]:
        res = svc.live.sync_domain("events", target_id=tournament_id, reason="on_demand_event")
        return make_envelope("event_refresh", res, meta=svc.build_meta())

    @app.post("/api/v1/maps/refresh")
    def refresh_maps_domain() -> dict[str, Any]:
        res = svc.live.sync_domain("maps", reason="on_demand_maps")
        return make_envelope("maps_refresh", res, meta=svc.build_meta())

    # ------------------------------------------------------------------
    # Roster Intelligence Engine & Counterfactual Roster Lab
    # ------------------------------------------------------------------

    @app.get("/api/v1/roster/team/{team_id:path}/transitions")
    def get_roster_transitions(
        team_id: str,
        as_of_utc: str | None = None,
    ) -> dict[str, Any]:
        ref = parse_utc(as_of_utc) if as_of_utc else None
        data = svc.roster.get_team_transitions(team_id, as_of_utc=ref)
        return make_envelope("roster_transitions", data, meta=svc.build_meta(as_of_utc=ref))

    @app.get("/api/v1/roster/team/{team_id:path}")
    def get_roster_team_intel(
        team_id: str,
        as_of_utc: str | None = None,
        map_name: str | None = None,
    ) -> dict[str, Any]:
        ref = parse_utc(as_of_utc) if as_of_utc else None
        data = svc.roster.get_team_intelligence(team_id, as_of_utc=ref, map_name=map_name)
        return make_envelope("roster_team", data, meta=svc.build_meta(as_of_utc=ref))

    @app.get("/api/v1/roster/player/{player_id:path}")
    def get_roster_player_intel(
        player_id: str,
        as_of_utc: str | None = None,
    ) -> dict[str, Any]:
        ref = parse_utc(as_of_utc) if as_of_utc else None
        data = svc.roster.get_player_intelligence(player_id, as_of_utc=ref)
        return make_envelope("roster_player", data, meta=svc.build_meta(as_of_utc=ref))

    @app.post("/api/v1/roster/counterfactual")
    def post_roster_counterfactual(req: RosterCounterfactualRequest) -> dict[str, Any]:
        ref = parse_utc(req.as_of_utc) if req.as_of_utc else None
        data = svc.roster.analyze_counterfactual(
            team_query=req.team_id,
            remove_players=req.remove_players,
            add_players=req.add_players,
            new_lineup=req.new_lineup,
            new_igl=req.new_igl,
            new_coach=req.new_coach,
            role_overrides=req.role_overrides,
            opponent_team_query=req.opponent_team_id,
            best_of=req.best_of,
            is_standin=req.is_standin,
            model_id=req.model_id,
            as_of_utc=ref,
        )
        return make_envelope("roster_counterfactual", data, meta=svc.build_meta(as_of_utc=ref))

    @app.post("/api/v1/roster/backtest")
    def post_roster_backtest(payload: dict[str, Any] | None = None) -> dict[str, Any]:
        refresh = bool((payload or {}).get("refresh", False))
        data = svc.roster.get_backtest_report(refresh=refresh)
        return make_envelope("roster_backtest", data, meta=svc.build_meta())

    @app.post("/api/v1/shutdown")
    def shutdown_server() -> dict[str, Any]:
        # Signal scheduler & SSE streams non-blockingly so /api/v1/shutdown responds <50ms
        app.state.shutdown_requested = True
        svc.live._stop_event.set()
        svc.live.cancel_sync()
        svc.live.event_bus.close_all()

        def _delayed_exit() -> None:
            # User-requested shutdown is a normal exit: signal uvicorn gracefully first so
            # lifespan stops the scheduler once without double-waiting, and avoid Windows
            # Loader Lock / Py_Finalize crashes when background threads hold C/SQLite/CUDA state.
            time.sleep(0.15)
            _cleanup_runtime_pid_file(os.getpid(), runtime_dir=svc.runtime_dir)
            uv_srv = getattr(app.state, "uvicorn_server", None)
            exited_ev = getattr(app.state, "uvicorn_exited", None)
            if uv_srv is not None:
                uv_srv.should_exit = True
                if exited_ev is not None:
                    exited_ev.wait(timeout=3.5)
                else:
                    time.sleep(2.5)
            else:
                svc.live.stop_scheduler(timeout=2.0)

            sched_alive = bool(
                svc.live._scheduler_thread is not None and svc.live._scheduler_thread.is_alive()
            )
            if uv_srv is None or exited_ev is None or not exited_ev.is_set() or sched_alive:
                _force_terminate_process(0)

        threading.Thread(target=_delayed_exit, daemon=True).start()
        return make_envelope("shutdown", {"stopping": True}, meta=svc.build_meta())

    # Serve compiled Vite React UI if present
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    if (dist_dir / "index.html").is_file():
        resolved_dist = dist_dir.resolve()

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API route not found")
            if full_path:
                candidate = (resolved_dist / full_path).resolve()
                if candidate.is_relative_to(resolved_dist) and candidate.is_file():
                    return FileResponse(candidate)
            return FileResponse(
                resolved_dist / "index.html",
                headers={"Cache-Control": "no-cache"},
            )

    return app


def _resolve_web_dist_dir(explicit: Path | str | None) -> Path:
    if explicit is not None:
        return Path(explicit)
    cwd_dist = Path("web/dist")
    if (cwd_dist / "index.html").is_file():
        return cwd_dist
    pkg_dist = Path(__file__).resolve().parents[3] / "web" / "dist"
    if (pkg_dist / "index.html").is_file():
        return pkg_dist
    return cwd_dist


def _force_terminate_process(exit_code: int = 0) -> None:
    """Terminate the current process cleanly on Windows without Loader Lock / DllMain deadlocks."""
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        # On 64-bit Windows, HANDLE is c_void_p; default c_int truncates pseudo-handle -1 and makes TerminateProcess fail.
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        kernel32.TerminateProcess.restype = ctypes.c_int
        kernel32.TerminateProcess(kernel32.GetCurrentProcess(), int(exit_code))
    os._exit(int(exit_code))


def _cleanup_runtime_pid_file(pid: int, *, runtime_dir: Path | str | None = None) -> None:
    base_dir = Path(runtime_dir) if runtime_dir is not None else load_config().runtime_dir
    runtime_file = base_dir / "server.json"
    if not runtime_file.is_file():
        return
    try:
        info = json.loads(runtime_file.read_text(encoding="utf-8"))
        if int(info.get("pid", -1)) == pid:
            runtime_file.unlink(missing_ok=True)
    except Exception:
        pass
