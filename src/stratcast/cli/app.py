"""Typer CLI implementing all 9 Stratcast core commands + local Web UI launcher."""

from __future__ import annotations

import contextlib
import json
import os
import socket
import sys
import threading
import time
import webbrowser
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated, Any

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from stratcast.core.clock import format_utc, parse_utc, utc_now
from stratcast.core.config import load_config
from stratcast.core.errors import ErrorCode, StratcastError
from stratcast.services.app_service import StratcastService, error_hint_for_code, make_envelope

if hasattr(sys.stdout, "reconfigure"):
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

app = typer.Typer(
    name="stratcast",
    help="Stratcast Alpha — CS2 probabilistic tournament forecasting & Pick'Em workstation.",
    no_args_is_help=True,
)
console = Console()

JsonOpt = Annotated[bool, typer.Option("--json", help="Emit Schema v1.0 JSON envelope")]
DbOpt = Annotated[Path | None, typer.Option("--db", help="Override SQLite path")]
AsOfOpt = Annotated[str | None, typer.Option("--as-of", help="UTC timestamp")]
OfflineOpt = Annotated[bool, typer.Option("--offline", help="Offline mode")]


def _parse_as_of(as_of: str | None) -> datetime | None:
    if not as_of:
        return None
    if len(as_of.strip()) == 10:
        return parse_utc(f"{as_of.strip()}T23:59:59Z")
    return parse_utc(as_of.strip())


def _exit_code_for_error(code: str) -> int:
    if code.startswith(("E3", "E5")):
        return 1
    if code.startswith(("E1", "E2", "E4")):
        return 2
    return 3


def _emit_error(
    command: str,
    *,
    as_json: bool,
    code: str,
    message: str,
    recoverable: bool = True,
    meta: dict[str, Any] | None = None,
) -> None:
    err_obj = {
        "code": code,
        "message": message,
        "recoverable": recoverable,
        "hint": error_hint_for_code(code),
    }
    if as_json:
        typer.echo(json.dumps(make_envelope(command, None, meta=meta or {}, error=err_obj), indent=2, ensure_ascii=False))
    else:
        console.print(f"[red][{code}][/red] {message}")
        console.print(f"[yellow]Hint:[/yellow] {err_obj['hint']}")
    raise typer.Exit(code=_exit_code_for_error(code))


def _svc(db: Path | None) -> StratcastService:
    return StratcastService(config=load_config(), db_path=db)


def _split_csv(val: str | None) -> list[str]:
    if not val:
        return []
    return [x.strip() for x in val.split(",") if x.strip()]


@app.command()
def doctor(
    json_out: JsonOpt = False,
    db: DbOpt = None,
    as_of: AsOfOpt = None,
    offline: OfflineOpt = False,
) -> None:
    """Validate SQLite schema, freshness, conflicts, Numba, and saved models."""
    svc = _svc(db)
    meta = svc.build_meta(as_of_utc=_parse_as_of(as_of), offline_mode=offline)
    try:
        res = svc.doctor(offline=offline)
    except StratcastError as exc:
        _emit_error("doctor", as_json=json_out, code=exc.code.value, message=exc.message, recoverable=exc.recoverable, meta=meta)
    except Exception as exc:
        _emit_error("doctor", as_json=json_out, code=ErrorCode.UPSTREAM_TIMEOUT.value, message=str(exc), meta=meta)
    if json_out:
        typer.echo(json.dumps(make_envelope("doctor", res, meta=meta), indent=2, ensure_ascii=False))
        return
    tbl = Table(title=f"Stratcast Doctor ({res['freshness']})")
    tbl.add_column("Metric", style="cyan")
    tbl.add_column("Value")
    tbl.add_row("Database", f"{res['db_path']} ({res['db_size_mb']} MB, WAL={res['journal_mode']})")
    tbl.add_row("Freshness", f"{res['freshness']} (cutoff={res['data_cutoff_utc']})")
    tbl.add_row("Latest VRS", str(res["latest_vrs_date"]))
    tbl.add_row("Series / Maps / VRS", f"{res['table_counts']['series']} / {res['table_counts']['maps']} / {res['table_counts']['vrs_snapshots']}")
    tbl.add_row("Saved Models", ", ".join(res["saved_models"]) or "None")
    tbl.add_row("Numba Available", str(res["numba_available"]))
    console.print(tbl)


@app.command()
def sync(
    target: Annotated[
        str | None,
        typer.Argument(help="Optional domain: all|live|results|events|teams|players|rosters|maps|rankings"),
    ] = None,
    source: Annotated[str, typer.Option("--source", help="all|vrs_git|liquipedia|local")] = "all",
    entity_id: Annotated[str | None, typer.Option("--id", help="Optional single team/player/event ID")] = None,
    since: Annotated[str | None, typer.Option("--since", help="YYYY-MM-DD")] = None,
    import_file: Annotated[str | None, typer.Option("--import-file", help="Path to local JSON/CSV/Parquet payload")] = None,
    json_out: JsonOpt = False,
    db: DbOpt = None,
    as_of: AsOfOpt = None,
    offline: OfflineOpt = False,
) -> None:
    """Incrementally sync live matches, events, teams, players, rosters, maps, rankings or import local files."""
    svc = _svc(db)
    try:
        if target and target.lower() in ("live", "results", "events", "teams", "players", "rosters", "maps", "rankings", "all") and not import_file:
            if offline:
                raise StratcastError(ErrorCode.UPSTREAM_TIMEOUT, "Cannot fetch remote sources while --offline is enabled", recoverable=True)
            res = svc.live.sync_domain(target.lower(), target_id=entity_id, reason="cli")
        else:
            res = svc.sync(source=source, since=since, import_file=import_file, offline=offline)
        meta = svc.build_meta(as_of_utc=_parse_as_of(as_of), offline_mode=offline)
    except StratcastError as exc:
        meta = svc.build_meta(as_of_utc=_parse_as_of(as_of), offline_mode=offline)
        _emit_error("sync", as_json=json_out, code=exc.code.value, message=exc.message, recoverable=exc.recoverable, meta=meta)
    except Exception as exc:
        meta = svc.build_meta(as_of_utc=_parse_as_of(as_of), offline_mode=offline)
        _emit_error("sync", as_json=json_out, code=ErrorCode.UPSTREAM_TIMEOUT.value, message=str(exc), meta=meta)

    if json_out:
        typer.echo(json.dumps(make_envelope("sync", res, meta=meta), indent=2, ensure_ascii=False))
        return
    console.print(f"[green]Sync complete.[/green] {res}")


@app.command()
def events(
    status: Annotated[str | None, typer.Option("--status", help="upcoming|ongoing|completed")] = None,
    tier: Annotated[str | None, typer.Option("--tier", help="S|A|B")] = None,
    series: Annotated[str | None, typer.Option("--series", help="Series family filter")] = None,
    json_out: JsonOpt = False,
    db: DbOpt = None,
    as_of: AsOfOpt = None,
    offline: OfflineOpt = False,
) -> None:
    """List tracked CS2 tournaments and stages."""
    svc = _svc(db)
    meta = svc.build_meta(as_of_utc=_parse_as_of(as_of), offline_mode=offline)
    evs = svc.list_events(status=status, tier=tier, series_family=series)
    if json_out:
        typer.echo(json.dumps(make_envelope("events", {"events": evs, "count": len(evs)}, meta=meta), indent=2, ensure_ascii=False))
        return
    tbl = Table(title=f"Stratcast Tournaments ({len(evs)})")
    tbl.add_column("ID", style="cyan")
    tbl.add_column("Name")
    tbl.add_column("Tier")
    tbl.add_column("Start")
    tbl.add_column("Stages")
    for e in evs:
        tbl.add_row(e["tournament_id"], e["name"], e["tier"], e["start_date_utc"][:10], str(len(e["stages"])))
    console.print(tbl)


@app.command()
def predict(
    team_a: Annotated[str, typer.Option(..., "--team-a", help="Team A name or alias")],
    team_b: Annotated[str, typer.Option(..., "--team-b", help="Team B name or alias")],
    bo: Annotated[int, typer.Option("--bo", help="Best-of format: 1|3|5|7")] = 3,
    event: Annotated[str | None, typer.Option("--event", help="Optional tournament ID")] = None,
    known_veto: Annotated[str | None, typer.Option("--known-veto", help='Comma-separated prefix e.g. "ban:Mirage,ban:Nuke"')] = None,
    model: Annotated[str, typer.Option("--model", help="Model ID CHAMPION|M0..M12")] = "CHAMPION",
    veto_mode: Annotated[str, typer.Option("--veto-mode", help="heuristic|statistical|ml_sequential")] = "statistical",
    quality: Annotated[str, typer.Option("--quality", help="fast|standard|deep")] = "standard",
    device: Annotated[str, typer.Option("--device", help="auto|cpu|cuda|hybrid")] = "auto",
    scenario: Annotated[str, typer.Option("--scenario", help="baseline|recent_form|lan_weighted|conservative")] = "baseline",
    series_id: Annotated[str | None, typer.Option("--series-id", help="Optional series ID boundary check")] = None,
    research_replay: Annotated[bool, typer.Option("--research-replay", help="Allow PIT research replay on finished matches")] = False,
    with_intel: Annotated[bool, typer.Option("--with-intel", help="Apply active situational adjustments")] = False,
    json_out: JsonOpt = False,
    db: DbOpt = None,
    as_of: AsOfOpt = None,
    offline: OfflineOpt = False,
) -> None:
    """Predict series win probabilities, map veto distribution, score distribution & feature waterfall."""
    svc = _svc(db)
    as_of_dt = _parse_as_of(as_of)
    try:
        res = svc.predict_match(
            team_a,
            team_b,
            best_of=bo,
            event_query=event,
            known_veto=known_veto,
            model_id=model,
            as_of_utc=as_of_dt,
            with_intel=with_intel,
            veto_mode=veto_mode,
            quality_mode=quality,
            device=device,
            scenario=scenario,
            series_id=series_id,
            research_replay=research_replay,
        )
        meta = svc.build_meta(
            as_of_utc=as_of_dt,
            model_id=res.get("model_id", model),
            model_version=res.get("model_version", "unknown"),
            calibrator=res.get("calibrator", "symmetric_beta"),
            offline_mode=offline,
        )
    except StratcastError as exc:
        meta = svc.build_meta(as_of_utc=as_of_dt, offline_mode=offline)
        _emit_error("predict", as_json=json_out, code=exc.code.value, message=exc.message, recoverable=exc.recoverable, meta=meta)
    except Exception as exc:
        meta = svc.build_meta(as_of_utc=as_of_dt, offline_mode=offline)
        _emit_error("predict", as_json=json_out, code="E4003", message=str(exc), meta=meta)

    if json_out:
        typer.echo(json.dumps(make_envelope("predict", res, meta=meta), indent=2, ensure_ascii=False))
        return
    console.print(
        f"[bold]{res['team_a']['name']}[/bold] {res['win_prob_a']*100:.1f}% "
        f"(CI95 {res['epistemic_ci_95'][0]*100:.1f}%–{res['epistemic_ci_95'][1]*100:.1f}%) "
        f"vs [bold]{res['team_b']['name']}[/bold] {res['win_prob_b']*100:.1f}% (BO{bo})"
    )
    console.print("Scores:", res["score_distribution"])


@app.command()
def simulate(
    event: Annotated[str, typer.Option(..., "--event", help="Tournament ID or search key")],
    stage: Annotated[str | None, typer.Option("--stage", help="Stage ID or name")] = None,
    sims: Annotated[int, typer.Option("--sims", help="Monte Carlo iterations")] = 50_000,
    seed: Annotated[int, typer.Option("--seed", help="Deterministic PRNG seed")] = 42,
    lock: Annotated[list[str] | None, typer.Option("--lock", help='Winner lock e.g. "Vitality>MOUZ"')] = None,
    model: Annotated[str, typer.Option("--model")] = "M5_SymLogit",
    research_replay: Annotated[bool, typer.Option("--research-replay", help="Allow PIT research replay on completed tournaments")] = False,
    precision: Annotated[str, typer.Option("--precision")] = "standard",
    device: Annotated[str, typer.Option("--device")] = "auto",
    scenario: Annotated[str, typer.Option("--scenario")] = "baseline",
    json_out: JsonOpt = False,
    db: DbOpt = None,
    as_of: AsOfOpt = None,
    offline: OfflineOpt = False,
) -> None:
    """Run Monte Carlo simulation for an upcoming/ongoing tournament stage with optional What-If locks."""
    svc = _svc(db)
    as_of_dt = _parse_as_of(as_of)
    try:
        res = svc.simulate_event(
            event,
            stage_query=stage,
            n_sims=sims,
            seed=seed,
            locked_matches=lock,
            as_of_utc=as_of_dt,
            model_id=model,
            research_replay=research_replay,
            precision_mode=precision,
            device=device,
            scenario=scenario,
        )
        meta = svc.build_meta(
            as_of_utc=as_of_dt,
            model_id=res.get("model_id", model),
            model_version=res.get("model_version"),
            calibrator=res.get("calibrator", "symmetric_beta"),
            offline_mode=offline,
        )
    except StratcastError as exc:
        meta = svc.build_meta(as_of_utc=as_of_dt, offline_mode=offline)
        _emit_error("simulate", as_json=json_out, code=exc.code.value, message=exc.message, recoverable=exc.recoverable, meta=meta)
    except Exception as exc:
        meta = svc.build_meta(as_of_utc=as_of_dt, offline_mode=offline)
        _emit_error("simulate", as_json=json_out, code="E3002", message=str(exc), meta=meta)

    if json_out:
        typer.echo(json.dumps(make_envelope("simulate", res, meta=meta), indent=2, ensure_ascii=False))
        return
    tbl = Table(title=f"{res['tournament_name']} - {res['stage_name']} ({res['n_sims']} sims)")
    tbl.add_column("Team")
    tbl.add_column("P(Advance)")
    tbl.add_column("P(3-0)")
    tbl.add_column("P(0-3)")
    for row in res["team_standings"]:
        tbl.add_row(
            row["team_name"],
            f"{row.get('p_advance', 0.0)*100:.1f}%",
            f"{row.get('p_3_0', 0.0)*100:.1f}%",
            f"{row.get('p_0_3', 0.0)*100:.1f}%",
        )
    console.print(tbl)


pickem_app = typer.Typer(help="Major Pick'Em optimization, custom sheet evaluation & live tracking.")
teams_app = typer.Typer(help="Teams knowledge base queries.")
players_app = typer.Typer(help="Players knowledge base queries.")
maps_app = typer.Typer(help="CS2/CS:GO maps & historical map pool queries.")
matches_app = typer.Typer(help="Historical & live series match queries.")
tournament_app = typer.Typer(help="Custom tournament sandbox templates, validation, and DAG Monte Carlo.")
models_app = typer.Typer(help="M0..M12 model registry, GPU training, HPO, Walk-Forward & Champion promotion.")
features_app = typer.Typer(help="175-feature PIT Feature Store catalog, Parquet build & team inspection.")
gpu_app = typer.Typer(help="GTX 1060 CUDA diagnostics & CPU-vs-GPU benchmarks.")
data_app = typer.Typer(help="Data freshness ledger, conflict review & structured AI Agent batch updates.")
roster_app = typer.Typer(help="Roster Intelligence Engine: PVI, CVI, leadership, synergy graph & counterfactuals.")

app.add_typer(pickem_app, name="pickem")
app.add_typer(teams_app, name="teams")
app.add_typer(players_app, name="players")
app.add_typer(maps_app, name="maps")
app.add_typer(matches_app, name="matches")
app.add_typer(tournament_app, name="tournament")
app.add_typer(models_app, name="models")
app.add_typer(features_app, name="features")
app.add_typer(gpu_app, name="gpu")
app.add_typer(data_app, name="data")
app.add_typer(roster_app, name="roster")


def _run_pickem_optimize(
    *,
    event: str,
    stage: str | None,
    goal: str,
    lock_30: str | None,
    lock_03: str | None,
    lock_adv: str | None,
    sims: int,
    seed: int,
    model: str,
    json_out: bool,
    db: Path | None,
    as_of: str | None,
    offline: bool,
    exact: bool = False,
    device: str = "auto",
) -> None:
    svc = _svc(db)
    as_of_dt = _parse_as_of(as_of)
    try:
        res = svc.optimize_pickem(
            event,
            stage_query=stage,
            goal=goal,
            n_sims=sims,
            seed=seed,
            lock_30=_split_csv(lock_30),
            lock_03=_split_csv(lock_03),
            lock_adv=_split_csv(lock_adv),
            as_of_utc=as_of_dt,
            model_id=model,
            exact=exact,
            device=device,
        )
        meta = svc.build_meta(
            as_of_utc=as_of_dt,
            model_id=res.get("model_id", model),
            model_version=res.get("model_version"),
            calibrator=res.get("calibrator", "symmetric_beta"),
            offline_mode=offline,
        )
    except StratcastError as exc:
        meta = svc.build_meta(as_of_utc=as_of_dt, offline_mode=offline)
        _emit_error("pickem", as_json=json_out, code=exc.code.value, message=exc.message, recoverable=exc.recoverable, meta=meta)
    except Exception as exc:
        meta = svc.build_meta(as_of_utc=as_of_dt, offline_mode=offline)
        _emit_error("pickem", as_json=json_out, code="E5001", message=str(exc), meta=meta)

    if json_out:
        typer.echo(json.dumps(make_envelope("pickem", res, meta=meta), indent=2, ensure_ascii=False))
        return
    if res["mode"] == "swiss_10_slots":
        top = res["result"]["candidates"][0]
        tn = res["team_names"]
        console.print(f"[bold]Best Ticket[/bold] P(>=5)={top['p_goal_unbiased']*100:.2f}% (±{top['se_mc']*100:.2f}%) E[hits]={top['expected_hits_unbiased']:.2f}")
        console.print("  3-0:", [tn.get(t, t) for t in top["three_zero"]])
        console.print("  0-3:", [tn.get(t, t) for t in top["zero_three"]])
        console.print("  Adv:", [tn.get(t, t) for t in top["advance"]])
    else:
        console.print("Playoff Top Bracket:", res["trees"][0])


@pickem_app.callback(invoke_without_command=True)
def pickem_callback(
    ctx: typer.Context,
    event: Annotated[str | None, typer.Option("--event")] = None,
    stage: Annotated[str | None, typer.Option("--stage")] = None,
    goal: Annotated[str, typer.Option("--goal", help="pass|expected|diamond")] = "pass",
    lock_30: Annotated[str | None, typer.Option("--lock-30", help="Comma-separated teams")] = None,
    lock_03: Annotated[str | None, typer.Option("--lock-03", help="Comma-separated teams")] = None,
    lock_adv: Annotated[str | None, typer.Option("--lock-adv", help="Comma-separated teams")] = None,
    sims: Annotated[int, typer.Option("--sims")] = 50_000,
    seed: Annotated[int, typer.Option("--seed")] = 42,
    model: Annotated[str, typer.Option("--model")] = "M5_SymLogit",
    json_out: JsonOpt = False,
    db: DbOpt = None,
    as_of: AsOfOpt = None,
    offline: OfflineOpt = False,
    exact: Annotated[bool, typer.Option("--exact", help="Run exact branch-and-bound")] = False,
    device: Annotated[str, typer.Option("--device")] = "auto",
) -> None:
    """Optimize Major Pick'Em with independent evaluation. Add --exact for exhaustive optimization."""
    if ctx.invoked_subcommand is not None:
        return
    if not event:
        typer.echo(ctx.get_help())
        raise typer.Exit(code=0)
    _run_pickem_optimize(
        event=event,
        stage=stage,
        goal=goal,
        lock_30=lock_30,
        lock_03=lock_03,
        lock_adv=lock_adv,
        sims=sims,
        seed=seed,
        model=model,
        json_out=json_out,
        db=db,
        as_of=as_of,
        offline=offline,
        exact=exact,
        device=device,
    )


@pickem_app.command("optimize")
def pickem_optimize_cmd(
    event: Annotated[str | None, typer.Option("--event")] = None,
    stage: Annotated[str | None, typer.Option("--stage")] = None,
    goal: Annotated[str, typer.Option("--goal", help="pass|expected|diamond")] = "pass",
    locked: Annotated[Path | None, typer.Option("--locked", help="JSON file with locked/partial picks")] = None,
    lock_30: Annotated[str | None, typer.Option("--lock-30")] = None,
    lock_03: Annotated[str | None, typer.Option("--lock-03")] = None,
    lock_adv: Annotated[str | None, typer.Option("--lock-adv")] = None,
    sims: Annotated[int, typer.Option("--sims")] = 50_000,
    seed: Annotated[int, typer.Option("--seed")] = 42,
    model: Annotated[str, typer.Option("--model")] = "M5_SymLogit",
    json_out: JsonOpt = False,
    db: DbOpt = None,
    as_of: AsOfOpt = None,
    offline: OfflineOpt = False,
    exact: Annotated[bool, typer.Option("--exact", help="Run exact branch-and-bound")] = False,
    device: Annotated[str, typer.Option("--device")] = "auto",
) -> None:
    """Optimize Major Pick'Em selections with optional locked JSON file."""
    l30 = _split_csv(lock_30)
    l03 = _split_csv(lock_03)
    ladv = _split_csv(lock_adv)
    ev = event
    st = stage
    if locked is not None and locked.is_file():
        payload = json.loads(locked.read_text(encoding="utf-8"))
        ev = ev or payload.get("event_id")
        st = st or payload.get("stage_id")
        l30 = l30 or list(payload.get("three_zero") or payload.get("picks_30") or [])
        l03 = l03 or list(payload.get("zero_three") or payload.get("picks_03") or [])
        ladv = ladv or list(payload.get("advance") or payload.get("picks_adv") or [])
    if not ev:
        _emit_error("pickem optimize", as_json=json_out, code="E5001", message="--event or event_id in --locked file is required")
        return
    _run_pickem_optimize(
        event=ev,
        stage=st,
        goal=goal,
        lock_30=",".join(l30) if l30 else None,
        lock_03=",".join(l03) if l03 else None,
        lock_adv=",".join(ladv) if ladv else None,
        sims=sims,
        seed=seed,
        model=model,
        json_out=json_out,
        db=db,
        as_of=as_of,
        offline=offline,
        exact=exact,
        device=device,
    )


@pickem_app.command("evaluate")
def pickem_evaluate_cmd(
    file: Annotated[Path, typer.Option("--file", help="Path to JSON picks file")],
    event: Annotated[str | None, typer.Option("--event")] = None,
    stage: Annotated[str | None, typer.Option("--stage")] = None,
    swaps: Annotated[bool, typer.Option("--swaps/--no-swaps")] = True,
    compare_optimal: Annotated[bool, typer.Option("--compare-optimal")] = False,
    sims: Annotated[int, typer.Option("--sims")] = 40_000,
    seed: Annotated[int, typer.Option("--seed")] = 42,
    model: Annotated[str, typer.Option("--model")] = "M5_SymLogit",
    json_out: JsonOpt = False,
    db: DbOpt = None,
    as_of: AsOfOpt = None,
    offline: OfflineOpt = False,
) -> None:
    """Evaluate a custom Pick'Em sheet JSON file against joint Monte Carlo trajectories."""
    svc = _svc(db)
    as_of_dt = _parse_as_of(as_of)
    meta = svc.build_meta(as_of_utc=as_of_dt, offline_mode=offline)
    try:
        payload = json.loads(file.read_text(encoding="utf-8"))
        ev = event or payload.get("event_id")
        st = stage or payload.get("stage_id")
        if not ev:
            raise StratcastError(ErrorCode.PICKEM_CONSTRAINT_CONFLICT, "Must provide --event or event_id in JSON file")
        res = svc.pickem_svc.evaluate_sheet(
            ev,
            stage_query=st,
            picks_30=list(payload.get("three_zero") or payload.get("picks_30") or []),
            picks_adv=list(payload.get("advance") or payload.get("picks_adv") or []),
            picks_03=list(payload.get("zero_three") or payload.get("picks_03") or []),
            qf_winners=list(payload.get("qf_winners") or []),
            sf_winners=list(payload.get("sf_winners") or []),
            champion=payload.get("champion"),
            model_id=model,
            n_sims=sims,
            seed=seed,
            as_of_utc=as_of_dt,
            include_swaps=swaps,
            include_optimal_comparison=compare_optimal,
        )
        meta = svc.build_meta(
            as_of_utc=as_of_dt,
            model_id=res.get("model_id", model),
            model_version=res.get("model_version"),
            calibrator=res.get("calibrator", "symmetric_beta"),
            offline_mode=offline,
        )
    except StratcastError as exc:
        _emit_error("pickem evaluate", as_json=json_out, code=exc.code.value, message=exc.message, recoverable=exc.recoverable, meta=meta)
        return
    if json_out:
        typer.echo(json.dumps(make_envelope("pickem evaluate", res, meta=meta), indent=2, ensure_ascii=False))
        return
    if res.get("is_complete"):
        console.print(f"[bold]Pass Rate:[/bold] {res['pass_rate']*100:.2f}% (±{res['mc_se']*100:.2f}%) | E[hits]={res['expected_hits']:.2f}")
    else:
        console.print(f"[yellow]Incomplete Sheet[/yellow] ({res['completion_count']}/{res['required_total']}) | Filled E[hits]={res['filled_expected_hits']:.2f}")


@pickem_app.command("track")
def pickem_track_cmd(
    sheet: Annotated[str, typer.Option("--sheet", help="Saved Pick'Em sheet ID")],
    model: Annotated[str | None, typer.Option("--model")] = None,
    sims: Annotated[int, typer.Option("--sims")] = 40_000,
    json_out: JsonOpt = False,
    db: DbOpt = None,
    offline: OfflineOpt = False,
) -> None:
    """Track live conditional pass rate of a saved Pick'Em sheet."""
    svc = _svc(db)
    meta = svc.build_meta(offline_mode=offline)
    try:
        res = svc.pickem_svc.track_sheet(sheet, model_id=model, n_sims=sims)
    except StratcastError as exc:
        _emit_error("pickem track", as_json=json_out, code=exc.code.value, message=exc.message, recoverable=exc.recoverable, meta=meta)
        return
    if json_out:
        typer.echo(json.dumps(make_envelope("pickem track", res, meta=meta), indent=2, ensure_ascii=False))
        return
    s = res["tracking_summary"]
    console.print(f"Sheet {sheet}: Hits={s['current_hits']}, MaxPossible={s['max_possible_hits']}, LivePass={s['live_conditional_pass_rate']}")


@app.command()
def backtest(
    start: Annotated[str | None, typer.Option("--start", help="YYYY-MM-DD")] = None,
    end: Annotated[str | None, typer.Option("--end", help="YYYY-MM-DD")] = None,
    window: Annotated[str, typer.Option("--window", help="expanding|rolling")] = "expanding",
    models: Annotated[str | None, typer.Option("--models", help="Comma-separated model IDs")] = None,
    ablate: Annotated[str | None, typer.Option("--ablate", help="Feature name to zero out")] = None,
    calibrator: Annotated[str, typer.Option("--calibrator", help="beta|platt|isotonic")] = "beta",
    pickem_replay: Annotated[bool, typer.Option("--pickem-replay")] = False,
    json_out: JsonOpt = False,
    db: DbOpt = None,
    as_of: AsOfOpt = None,
    offline: OfflineOpt = False,
) -> None:
    """Execute strict Point-in-Time purged walk-forward historical backtest."""
    svc = _svc(db)
    meta = svc.build_meta(as_of_utc=_parse_as_of(as_of), offline_mode=offline)
    try:
        res = svc.run_backtest(
            start=start,
            end=end,
            window_mode=window,
            model_ids=_split_csv(models) or None,
            ablate_feature=ablate,
            calibrator=calibrator,
            include_pickem_replay=pickem_replay,
        )
    except StratcastError as exc:
        _emit_error("backtest", as_json=json_out, code=exc.code.value, message=exc.message, recoverable=exc.recoverable, meta=meta)
    if json_out:
        typer.echo(json.dumps(make_envelope("backtest", res, meta=meta), indent=2, ensure_ascii=False))
        return
    tbl = Table(title=f"Walk-Forward Backtest ({res['window_mode']})")
    tbl.add_column("Model")
    tbl.add_column("N")
    tbl.add_column("LogLoss")
    tbl.add_column("Brier")
    tbl.add_column("ECE")
    tbl.add_column("Acc")
    for mid, mdata in res["models"].items():
        ov = mdata["overall"]
        tbl.add_row(mid, str(ov.get("n")), str(ov.get("log_loss")), str(ov.get("brier")), str(ov.get("ece")), str(ov.get("accuracy")))
    console.print(tbl)


@app.command()
def train(
    model: Annotated[str, typer.Option("--model", help="M5|M6|M7|all")] = "M5",
    cutoff: Annotated[str | None, typer.Option("--cutoff", help="YYYY-MM-DD or ISO8601")] = None,
    calibrator: Annotated[str, typer.Option("--calibrator", help="beta|platt|isotonic")] = "beta",
    json_out: JsonOpt = False,
    db: DbOpt = None,
    as_of: AsOfOpt = None,
    offline: OfflineOpt = False,
) -> None:
    """Train and persist calibrated model artifacts to data/models/."""
    svc = _svc(db)
    cutoff_dt = _parse_as_of(cutoff or as_of)
    meta = svc.build_meta(as_of_utc=cutoff_dt, offline_mode=offline)
    try:
        res = svc.train_model(model_id=model, cutoff_utc=cutoff_dt, calibrator=calibrator)
    except StratcastError as exc:
        _emit_error("train", as_json=json_out, code=exc.code.value, message=exc.message, recoverable=exc.recoverable, meta=meta)
    if json_out:
        typer.echo(json.dumps(make_envelope("train", res, meta=meta), indent=2, ensure_ascii=False))
        return
    for item in res["trained"]:
        console.print(f"[green]Trained[/green] {item['model_id']} -> {item['artifact_path']} (n={item['train_samples']}+{item['cal_samples']})")


@app.command("compare-models")
def compare_models(
    start: Annotated[str | None, typer.Option("--start")] = None,
    end: Annotated[str | None, typer.Option("--end")] = None,
    models: Annotated[str | None, typer.Option("--models")] = None,
    bootstrap: Annotated[int, typer.Option("--bootstrap")] = 1000,
    json_out: JsonOpt = False,
    db: DbOpt = None,
    as_of: AsOfOpt = None,
    offline: OfflineOpt = False,
) -> None:
    """Compare models out-of-sample with Paired Block Bootstrap against M5_SymLogit."""
    del bootstrap
    svc = _svc(db)
    meta = svc.build_meta(as_of_utc=_parse_as_of(as_of), offline_mode=offline)
    res = svc.compare_models(start=start, end=end, model_ids=_split_csv(models) or None)
    if json_out:
        typer.echo(json.dumps(make_envelope("compare-models", res, meta=meta), indent=2, ensure_ascii=False))
        return
    console.print("Bootstrap vs M5_SymLogit:", res["bootstrap_vs_m5"])


@app.command()
def ui(
    port: Annotated[int, typer.Option("--port", help="Local FastAPI port")] = 8420,
    no_browser: Annotated[bool, typer.Option("--no-browser", help="Do not launch browser automatically")] = False,
    log_file: Annotated[Path | None, typer.Option("--log-file", help="Redirect server output to UTF-8 log file")] = None,
    db: DbOpt = None,
) -> None:
    """Launch local FastAPI workbench & Web UI bound strictly to 127.0.0.1."""
    import httpx

    from stratcast.api.server import _cleanup_runtime_pid_file, _force_terminate_process, create_app
    from stratcast.core.clock import format_utc, utc_now
    from stratcast.storage.db import Database

    log_stream = None
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        log_stream = log_file.open("w", encoding="utf-8", buffering=1)
        sys.stdout = log_stream
        sys.stderr = log_stream

    def _is_stratcast_healthy(candidate_port: int) -> bool:
        try:
            with httpx.Client(timeout=1.0, trust_env=False) as client:
                resp = client.get(f"http://127.0.0.1:{candidate_port}/api/v1/health")
            if resp.status_code == 200:
                body = resp.json()
                return bool(body.get("ok")) and body.get("command") == "doctor"
        except Exception:
            return False
        return False

    # Single-instance reuse applies only to the default workstation launch (default DB & port 8420).
    # Explicit --port or --db requests an isolated instance and must never hijack or overwrite server.json.
    from stratcast.core.config import load_config

    runtime_dir = db.parent / "runtime" if db is not None else load_config().runtime_dir
    is_default_workstation = db is None and port == 8420
    runtime_file = runtime_dir / "server.json"
    if is_default_workstation and runtime_file.is_file():
        try:
            info = json.loads(runtime_file.read_text(encoding="utf-8"))
            prev_port = int(info.get("port", 0))
            if prev_port > 0 and _is_stratcast_healthy(prev_port):
                url = f"http://127.0.0.1:{prev_port}"
                console.print(f"Stratcast is already running at [cyan]{url}[/cyan]; opening browser.")
                if not no_browser:
                    webbrowser.open(url)
                return
        except Exception:
            pass

    # 1. Reuse existing Stratcast instance if already listening on target port (default mode only)
    chosen_port = port
    found_free = False
    for candidate in range(port, port + 21):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            in_use = sock.connect_ex(("127.0.0.1", candidate)) == 0
        if not in_use:
            chosen_port = candidate
            found_free = True
            break
        if is_default_workstation and _is_stratcast_healthy(candidate):
            url = f"http://127.0.0.1:{candidate}"
            console.print(f"Stratcast is already running at [cyan]{url}[/cyan]; opening browser.")
            if not no_browser:
                webbrowser.open(url)
            return

    if not found_free:
        _emit_error(
            "ui",
            as_json=False,
            code=ErrorCode.UPSTREAM_TIMEOUT.value,
            message=f"端口 {port}–{port + 20} 均已被其他程序占用，无法启动本地工作台。",
            recoverable=True,
        )

    # Ensure database schema exists idempotently without modifying user data
    cfg = load_config()
    Database(db or cfg.db_path).init_schema()

    fastapi_app = create_app(db_path=db)
    url = f"http://127.0.0.1:{chosen_port}"
    console.print(f"Starting Stratcast workstation at [cyan]{url}[/cyan] (local-only 127.0.0.1)")
    console.print("[dim]Keep this window open while using the workstation; press Ctrl+C or click '退出服务' in UI to stop.[/dim]")

    own_pid = os.getpid()
    if is_default_workstation:
        runtime_file.parent.mkdir(parents=True, exist_ok=True)
        runtime_file.write_text(
            json.dumps(
                {
                    "pid": own_pid,
                    "port": chosen_port,
                    "root_dir": str(Path.cwd().resolve()),
                    "started_at_utc": format_utc(utc_now()),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    if not no_browser:
        def _open_when_ready() -> None:
            for _ in range(100):
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                    if probe.connect_ex(("127.0.0.1", chosen_port)) == 0:
                        webbrowser.open(url)
                        return
                time.sleep(0.15)

        threading.Thread(target=_open_when_ready, daemon=True).start()

    uvicorn_exited = threading.Event()
    try:
        uv_cfg = uvicorn.Config(fastapi_app, host="127.0.0.1", port=chosen_port, log_level="warning")
        uv_server = uvicorn.Server(uv_cfg)
        fastapi_app.state.uvicorn_server = uv_server
        fastapi_app.state.uvicorn_exited = uvicorn_exited
        uv_server.run()
    finally:
        uvicorn_exited.set()
        if is_default_workstation:
            _cleanup_runtime_pid_file(own_pid, runtime_dir=runtime_dir)
        if log_stream is not None:
            with contextlib.suppress(Exception):
                log_stream.close()
        svc_obj = getattr(fastapi_app.state, "stratcast_service", None)
        sched_thread = getattr(getattr(svc_obj, "live", None), "_scheduler_thread", None)
        if getattr(fastapi_app.state, "shutdown_requested", False) and sched_thread is not None and sched_thread.is_alive():
            with contextlib.suppress(Exception):
                sys.stdout.flush()
                sys.stderr.flush()
            _force_terminate_process(0)


# ------------------------------------------------------------------
# Knowledge Base & Comparison CLI Commands
# ------------------------------------------------------------------


@app.command("search")
def global_search_cmd(
    query: Annotated[str, typer.Argument(help="Search query across teams, players, maps, events, matches")],
    limit: Annotated[int, typer.Option("--limit")] = 20,
    json_out: JsonOpt = False,
    db: DbOpt = None,
    offline: OfflineOpt = False,
) -> None:
    """Global FTS5 search across Stratcast competitive knowledge base."""
    svc = _svc(db)
    meta = svc.build_meta(offline_mode=offline)
    res = svc.knowledge.global_search(query, limit=limit)
    if json_out:
        typer.echo(json.dumps(make_envelope("search", res, meta=meta), indent=2, ensure_ascii=False))
        return
    for grp, rows in res["groups"].items():
        if rows:
            console.print(f"[bold cyan]{grp}[/bold cyan]: " + ", ".join(r["title"] for r in rows[:5]))


@teams_app.command("search")
def teams_search_cmd(
    query: Annotated[str, typer.Argument(help="Team name or alias")],
    region: Annotated[str | None, typer.Option("--region")] = None,
    limit: Annotated[int, typer.Option("--limit")] = 20,
    json_out: JsonOpt = False,
    db: DbOpt = None,
    offline: OfflineOpt = False,
) -> None:
    """Search teams with VRS rank, Glicko-2 and current lineup."""
    svc = _svc(db)
    meta = svc.build_meta(offline_mode=offline)
    res = svc.knowledge.list_teams_rich(query=query, region=region, limit=limit)
    if json_out:
        typer.echo(json.dumps(make_envelope("teams search", res, meta=meta), indent=2, ensure_ascii=False))
        return
    for t in res["teams"]:
        console.print(f"#{t['vrs_rank'] or '-'} {t['canonical_name']} ({t['region']}) Glicko={t['glicko_mu']} Roster={','.join(t['roster_handles'])}")


@teams_app.command("show")
def teams_show_cmd(
    team: Annotated[str, typer.Argument(help="Team name, alias or ID")],
    json_out: JsonOpt = False,
    db: DbOpt = None,
    as_of: AsOfOpt = None,
    offline: OfflineOpt = False,
) -> None:
    """Show full team dossier."""
    svc = _svc(db)
    dt = _parse_as_of(as_of)
    meta = svc.build_meta(as_of_utc=dt, offline_mode=offline)
    try:
        res = svc.knowledge.get_team_dossier(team, as_of_utc=dt)
    except StratcastError as exc:
        _emit_error("teams show", as_json=json_out, code=exc.code.value, message=exc.message, recoverable=exc.recoverable, meta=meta)
        return
    if json_out:
        typer.echo(json.dumps(make_envelope("teams show", res, meta=meta), indent=2, ensure_ascii=False))
        return
    console.print(f"[bold]{res['team']['canonical_name']}[/bold] | Glicko-2={res['radar_summary']['glicko_mu']} | VRS={res['basic_info']['vrs_rank']}")


@players_app.command("search")
def players_search_cmd(
    query: Annotated[str, typer.Argument(help="Player handle or real name")],
    limit: Annotated[int, typer.Option("--limit")] = 20,
    json_out: JsonOpt = False,
    db: DbOpt = None,
    offline: OfflineOpt = False,
) -> None:
    """Search players."""
    svc = _svc(db)
    meta = svc.build_meta(offline_mode=offline)
    res = svc.knowledge.list_players_rich(query=query, limit=limit)
    if json_out:
        typer.echo(json.dumps(make_envelope("players search", res, meta=meta), indent=2, ensure_ascii=False))
        return
    for p in res["players"]:
        console.print(f"{p['canonical_handle']} ({p['current_team_name'] or 'Free Agent'}) OpenSkill={p['conservative_rating']}")


@players_app.command("show")
def players_show_cmd(
    player: Annotated[str, typer.Argument(help="Player handle, real name or ID")],
    json_out: JsonOpt = False,
    db: DbOpt = None,
    as_of: AsOfOpt = None,
    offline: OfflineOpt = False,
) -> None:
    """Show full player dossier."""
    svc = _svc(db)
    dt = _parse_as_of(as_of)
    meta = svc.build_meta(as_of_utc=dt, offline_mode=offline)
    try:
        res = svc.knowledge.get_player_dossier(player, as_of_utc=dt)
    except StratcastError as exc:
        _emit_error("players show", as_json=json_out, code=exc.code.value, message=exc.message, recoverable=exc.recoverable, meta=meta)
        return
    if json_out:
        typer.echo(json.dumps(make_envelope("players show", res, meta=meta), indent=2, ensure_ascii=False))
        return
    b = res["basic_info"]
    console.print(f"[bold]{b['canonical_handle']}[/bold] ({b['current_team_name'] or 'Free Agent'}) | Series={res['match_stats']['series_played']}")


@maps_app.command("list")
def maps_list_cmd(
    category: Annotated[str | None, typer.Option("--category")] = None,
    json_out: JsonOpt = False,
    db: DbOpt = None,
    offline: OfflineOpt = False,
) -> None:
    """List CS2/CS:GO maps with active duty status and sample counts."""
    svc = _svc(db)
    meta = svc.build_meta(offline_mode=offline)
    res = svc.knowledge.list_maps_rich(category=category)
    if json_out:
        typer.echo(json.dumps(make_envelope("maps list", res, meta=meta), indent=2, ensure_ascii=False))
        return
    for m in res["maps"]:
        console.print(f"{m['canonical_name']} ({m['map_id']}) [{m['competitive_status']}] played={m['played_count']}")


@maps_app.command("show")
def maps_show_cmd(
    map_name: Annotated[str, typer.Argument(help="Map name or ID (e.g. mirage, de_mirage)")],
    json_out: JsonOpt = False,
    db: DbOpt = None,
    offline: OfflineOpt = False,
) -> None:
    """Show full map dossier with CT/T stats, callouts and top teams."""
    svc = _svc(db)
    meta = svc.build_meta(offline_mode=offline)
    try:
        res = svc.knowledge.get_map_dossier(map_name)
    except StratcastError as exc:
        _emit_error("maps show", as_json=json_out, code=exc.code.value, message=exc.message, recoverable=exc.recoverable, meta=meta)
        return
    if json_out:
        typer.echo(json.dumps(make_envelope("maps show", res, meta=meta), indent=2, ensure_ascii=False))
        return
    console.print(f"[bold]{res['basic_info']['canonical_name']}[/bold] ({res['basic_info']['map_id']}) | Played={res['overview']['total_played']}")


@maps_app.command("history")
def maps_history_cmd(
    json_out: JsonOpt = False,
    db: DbOpt = None,
    offline: OfflineOpt = False,
) -> None:
    """Show CS2 Active Duty map pool era history."""
    svc = _svc(db)
    meta = svc.build_meta(offline_mode=offline)
    eras = svc.knowledge.get_map_pool_history()
    if json_out:
        typer.echo(json.dumps(make_envelope("maps history", {"eras": eras}, meta=meta), indent=2, ensure_ascii=False))
        return
    for e in eras:
        console.print(f"{e['effective_from_utc'][:10]}: {', '.join(e['active_maps'])} ({e['notes']})")


@matches_app.command("list")
def matches_list_cmd(
    team: Annotated[str | None, typer.Option("--team")] = None,
    limit: Annotated[int, typer.Option("--limit")] = 20,
    json_out: JsonOpt = False,
    db: DbOpt = None,
    offline: OfflineOpt = False,
) -> None:
    """List historical & scheduled matches."""
    svc = _svc(db)
    meta = svc.build_meta(offline_mode=offline)
    tid = svc.resolve_team(team)["team_id"] if team else None
    res = svc.knowledge.list_matches_rich(team_id=tid, limit=limit)
    if json_out:
        typer.echo(json.dumps(make_envelope("matches list", res, meta=meta), indent=2, ensure_ascii=False))
        return
    for m in res["matches"]:
        console.print(f"{m['scheduled_at_utc'][:10]} {m['team1_name']} {m['team1_score']}:{m['team2_score']} {m['team2_name']} ({m['tournament_name']})")


@matches_app.command("show")
def matches_show_cmd(
    series_id: Annotated[str, typer.Argument(help="Series ID")],
    replay: Annotated[bool, typer.Option("--replay")] = False,
    json_out: JsonOpt = False,
    db: DbOpt = None,
    offline: OfflineOpt = False,
) -> None:
    """Show full match dossier with event-time lineups and map scores."""
    svc = _svc(db)
    meta = svc.build_meta(offline_mode=offline)
    try:
        res = svc.knowledge.get_match_dossier(series_id, include_replay_prediction=replay)
    except StratcastError as exc:
        _emit_error("matches show", as_json=json_out, code=exc.code.value, message=exc.message, recoverable=exc.recoverable, meta=meta)
        return
    if json_out:
        typer.echo(json.dumps(make_envelope("matches show", res, meta=meta), indent=2, ensure_ascii=False))
        return
    m = res["match"]
    console.print(f"{m['team1_name']} {m['team1_score']}:{m['team2_score']} {m['team2_name']} ({m['tournament_name']})")


@app.command("compare-teams")
def compare_teams_cmd(
    team_a: Annotated[str, typer.Argument(help="First team")],
    team_b: Annotated[str, typer.Argument(help="Second team")],
    model: Annotated[str, typer.Option("--model")] = "M5_SymLogit",
    json_out: JsonOpt = False,
    db: DbOpt = None,
    as_of: AsOfOpt = None,
    offline: OfflineOpt = False,
) -> None:
    """Compare two teams head-to-head across map pool, form, and BO1/BO3/BO5 odds."""
    svc = _svc(db)
    dt = _parse_as_of(as_of)
    meta = svc.build_meta(as_of_utc=dt, offline_mode=offline)
    try:
        res = svc.knowledge.compare_teams(team_a, team_b, as_of_utc=dt, model_id=model)
    except StratcastError as exc:
        _emit_error("compare-teams", as_json=json_out, code=exc.code.value, message=exc.message, recoverable=exc.recoverable, meta=meta)
        return
    if json_out:
        typer.echo(json.dumps(make_envelope("compare-teams", res, meta=meta), indent=2, ensure_ascii=False))
        return
    p3 = res["series_probabilities"]["bo3"]
    console.print(f"{res['team_a']['team']['canonical_name']} vs {res['team_b']['team']['canonical_name']} BO3={p3['win_prob_a']*100:.1f}%")


@app.command("compare-players")
def compare_players_cmd(
    player_a: Annotated[str, typer.Argument(help="First player")],
    player_b: Annotated[str, typer.Argument(help="Second player")],
    json_out: JsonOpt = False,
    db: DbOpt = None,
    as_of: AsOfOpt = None,
    offline: OfflineOpt = False,
) -> None:
    """Compare two players with role and sample comparability warnings."""
    svc = _svc(db)
    dt = _parse_as_of(as_of)
    meta = svc.build_meta(as_of_utc=dt, offline_mode=offline)
    try:
        res = svc.knowledge.compare_players(player_a, player_b, as_of_utc=dt)
    except StratcastError as exc:
        _emit_error("compare-players", as_json=json_out, code=exc.code.value, message=exc.message, recoverable=exc.recoverable, meta=meta)
        return
    if json_out:
        typer.echo(json.dumps(make_envelope("compare-players", res, meta=meta), indent=2, ensure_ascii=False))
        return
    console.print(f"{res['player_a']['basic_info']['canonical_handle']} vs {res['player_b']['basic_info']['canonical_handle']}")


@tournament_app.command("templates")
def tournament_templates_cmd(json_out: JsonOpt = False, db: DbOpt = None) -> None:
    """List reusable built-in and saved custom tournament templates."""
    svc = _svc(db)
    rows = svc.custom_tournaments.list_templates()
    if json_out:
        typer.echo(json.dumps(make_envelope("tournament templates", {"templates": rows, "count": len(rows)}, meta=svc.build_meta()), indent=2, ensure_ascii=False))
        return
    tbl = Table(title=f"Tournament Templates ({len(rows)})")
    tbl.add_column("ID", style="cyan")
    tbl.add_column("Name")
    tbl.add_column("Teams")
    tbl.add_column("Stages")
    for r in rows:
        tbl.add_row(r["template_id"], r["name"], str(r["team_count"]), str(r["stage_count"]))
    console.print(tbl)


@tournament_app.command("validate")
def tournament_validate_cmd(
    file: Annotated[Path, typer.Option(..., "--file", help="Path to JSON/YAML tournament spec")],
    json_out: JsonOpt = False,
    db: DbOpt = None,
) -> None:
    """Validate a custom tournament JSON/YAML definition without simulating."""
    import yaml

    svc = _svc(db)
    raw = json.loads(file.read_text(encoding="utf-8")) if file.suffix.lower() == ".json" else yaml.safe_load(file.read_text(encoding="utf-8"))
    rep = svc.custom_tournaments.validate_spec(raw)
    if json_out:
        typer.echo(json.dumps(make_envelope("tournament validate", rep, meta=svc.build_meta()), indent=2, ensure_ascii=False))
        return
    console.print(f"Valid={rep['valid']} errors={len(rep['errors'])} warnings={len(rep['warnings'])} order={rep['stage_order']}")


@tournament_app.command("simulate")
def tournament_simulate_cmd(
    template: Annotated[str | None, typer.Option("--template", help="Template ID")] = None,
    file: Annotated[Path | None, typer.Option("--file", help="JSON/YAML custom spec file")] = None,
    sims: Annotated[int, typer.Option("--sims")] = 5000,
    seed: Annotated[int, typer.Option("--seed")] = 42,
    device: Annotated[str, typer.Option("--device")] = "auto",
    label: Annotated[str, typer.Option("--label")] = "CLI Run",
    json_out: JsonOpt = False,
    db: DbOpt = None,
) -> None:
    """Simulate a custom tournament from template ID or JSON/YAML file."""
    import yaml

    svc = _svc(db)
    try:
        if file is not None:
            spec = json.loads(file.read_text(encoding="utf-8")) if file.suffix.lower() == ".json" else yaml.safe_load(file.read_text(encoding="utf-8"))
        elif template:
            spec = svc.custom_tournaments.get_template(template)["spec"]
        else:
            _emit_error("tournament simulate", as_json=json_out, code="E3004", message="Pass --template or --file")
            return
        res = svc.custom_tournaments.simulate_tournament(spec, n_sims=sims, seed=seed, device=device, label=label)
    except StratcastError as exc:
        _emit_error("tournament simulate", as_json=json_out, code=exc.code.value, message=exc.message, recoverable=exc.recoverable, meta=svc.build_meta())
        return
    if json_out:
        typer.echo(json.dumps(make_envelope("tournament simulate", res, meta=svc.build_meta(model_id=res.get("model_id", "M5_SymLogit"), model_version=res.get("model_version"), calibrator=res.get("calibrator", "symmetric_beta"))), indent=2, ensure_ascii=False))
        return
    tbl = Table(title=f"{res['name']} ({res['n_sims']} sims, {res['elapsed_ms']} ms)")
    tbl.add_column("Team")
    tbl.add_column("Champ")
    tbl.add_column("Final")
    tbl.add_column("Adv")
    tbl.add_column("E[Rank]")
    for r in res["team_summaries"][:12]:
        tbl.add_row(r["team_name"], f"{r['champion_prob']*100:.1f}%", f"{r['final_prob']*100:.1f}%", f"{r['advance_prob']*100:.1f}%", f"{r['expected_rank']:.2f}")
    console.print(tbl)


@models_app.command("list")
def models_list_cmd(json_out: JsonOpt = False, db: DbOpt = None) -> None:
    """List M0..M12 catalog, Champion/Challenger registry, and trained OOS metrics."""
    svc = _svc(db)
    payload = {"catalog": svc.model_lab.list_catalog(), "registry": svc.model_lab.list_registry()}
    if json_out:
        typer.echo(json.dumps(make_envelope("models list", payload, meta=svc.build_meta()), indent=2, ensure_ascii=False))
        return
    tbl = Table(title="Model Registry (Champion / Challengers)")
    tbl.add_column("Entry")
    tbl.add_column("Model")
    tbl.add_column("Role")
    tbl.add_column("Device")
    tbl.add_column("LogLoss")
    tbl.add_column("Brier")
    tbl.add_column("ECE")
    for r in payload["registry"]:
        m = r.get("oos_metrics", {})
        tbl.add_row(r["entry_id"], r["model_id"], r["role"], r["device_trained"], str(m.get("log_loss")), str(m.get("brier")), str(m.get("ece")))
    console.print(tbl)


@models_app.command("train")
def models_train_cmd(
    model: Annotated[str, typer.Option("--model")] = "M8_XGBoost",
    device: Annotated[str, typer.Option("--device")] = "auto",
    calibrator: Annotated[str, typer.Option("--calibrator")] = "symmetric_beta",
    promote_if_best: Annotated[bool, typer.Option("--promote-if-best")] = False,
    json_out: JsonOpt = False,
    db: DbOpt = None,
) -> None:
    """Train & register a model in Model Lab (supports GTX 1060 CUDA M8..M12)."""
    svc = _svc(db)
    try:
        res = svc.model_lab.train_and_register(model, device=device, calibrator_kind=calibrator, promote_if_best=promote_if_best)
    except StratcastError as exc:
        _emit_error("models train", as_json=json_out, code=exc.code.value, message=exc.message, recoverable=exc.recoverable)
        return
    if json_out:
        typer.echo(json.dumps(make_envelope("models train", res, meta=svc.build_meta()), indent=2, ensure_ascii=False))
        return
    console.print(f"[green]{res['entry_id']}[/green] ({res['model_id']} @ {res['device_actual']}) OOS LogLoss={res['oos_metrics']['log_loss']} role={res['role']}")


@models_app.command("compare")
def models_compare_cmd(
    models: Annotated[str | None, typer.Option("--models", help="Comma-separated model IDs")] = None,
    device: Annotated[str, typer.Option("--device")] = "auto",
    splits: Annotated[int, typer.Option("--splits")] = 4,
    json_out: JsonOpt = False,
    db: DbOpt = None,
) -> None:
    """Run purged Walk-Forward OOS leaderboard comparison across models."""
    svc = _svc(db)
    try:
        res = svc.model_lab.run_walk_forward_benchmark(model_ids=_split_csv(models) or None, device=device, n_splits=splits)
    except StratcastError as exc:
        _emit_error("models compare", as_json=json_out, code=exc.code.value, message=exc.message, recoverable=exc.recoverable, meta=svc.build_meta())
        return
    if json_out:
        typer.echo(json.dumps(make_envelope("models compare", res, meta=svc.build_meta()), indent=2, ensure_ascii=False))
        return
    tbl = Table(title=f"Walk-Forward OOS Leaderboard (best={res['best_model_id']})")
    tbl.add_column("Model")
    tbl.add_column("Device")
    tbl.add_column("LogLoss")
    tbl.add_column("Brier")
    tbl.add_column("ECE")
    tbl.add_column("Acc")
    for r in res["leaderboard"]:
        tbl.add_row(r["model_id"], r["device_used"], str(r["log_loss"]), str(r["brier"]), str(r["ece"]), str(r["accuracy"]))
    console.print(tbl)


@models_app.command("evaluate-locked")
def models_evaluate_locked_cmd(
    models: Annotated[str | None, typer.Option("--models", help="Comma-separated model IDs")] = "M1_VRS,M2_GlobalGlicko2,M5_SymLogit",
    device: Annotated[str, typer.Option("--device")] = "auto",
    promote: Annotated[bool, typer.Option("--promote")] = False,
    json_out: JsonOpt = False,
    db: DbOpt = None,
) -> None:
    """Compare models on the shared locked tournament holdout and verify Champion gates."""
    svc = _svc(db)
    mids = tuple(_split_csv(models)) or ("M1_VRS", "M2_GlobalGlicko2", "M5_SymLogit")
    try:
        res = svc.model_lab.evaluate_locked_holdout(mids, device=device, promote_winner=promote)
    except StratcastError as exc:
        _emit_error("models evaluate-locked", as_json=json_out, code=exc.code.value, message=exc.message, recoverable=exc.recoverable)
        return
    if json_out:
        typer.echo(json.dumps(make_envelope("models evaluate-locked", res, meta=svc.build_meta()), indent=2, ensure_ascii=False))
        return
    tbl = Table(title="Locked Holdout Model Comparison")
    tbl.add_column("Model")
    tbl.add_column("LogLoss")
    tbl.add_column("ECE")
    tbl.add_column("Gate vs M5")
    for r in res["leaderboard"]:
        g = r["gate_vs_m5"]
        tbl.add_row(r["model_id"], str(r["log_loss"]), str(r["ece"]), f"{g.get('passed')} ({','.join(g.get('reason_codes', []))})")
    console.print(tbl)


@models_app.command("promote")
def models_promote_cmd(entry_id: Annotated[str, typer.Option(..., "--entry")], json_out: JsonOpt = False, db: DbOpt = None) -> None:
    svc = _svc(db)
    try:
        res = svc.model_lab.promote_champion(entry_id)
    except StratcastError as exc:
        _emit_error("models promote", as_json=json_out, code=exc.code.value, message=exc.message, recoverable=exc.recoverable, meta=svc.build_meta())
        return
    if json_out:
        typer.echo(json.dumps(make_envelope("models promote", res, meta=svc.build_meta()), indent=2, ensure_ascii=False))
        return
    console.print(f"Promoted {res['entry_id']} ({res['model_id']}) to Champion")


@models_app.command("initialize-m5")
def models_initialize_m5_cmd(json_out: JsonOpt = False, db: DbOpt = None) -> None:
    """Establish a comparable fixed-holdout reference for a legacy Champion."""
    svc = _svc(db)
    try:
        result = svc.model_lab.initialize_m5_champion_baseline(device="cpu", confirm=True)
    except StratcastError as exc:
        _emit_error("models_initialize_m5", as_json=json_out, code=exc.code.value, message=exc.message,
                    recoverable=exc.recoverable, meta=svc.build_meta())
        return
    typer.echo(json.dumps(make_envelope("models_initialize_m5", result, meta=svc.build_meta()), ensure_ascii=False))


@models_app.command("rollback")
def models_rollback_cmd(json_out: JsonOpt = False, db: DbOpt = None) -> None:
    svc = _svc(db)
    try:
        res = svc.model_lab.rollback_champion()
    except StratcastError as exc:
        _emit_error("models rollback", as_json=json_out, code=exc.code.value, message=exc.message, recoverable=exc.recoverable, meta=svc.build_meta())
        return
    if json_out:
        typer.echo(json.dumps(make_envelope("models rollback", res, meta=svc.build_meta()), indent=2, ensure_ascii=False))
        return
    console.print(f"Rolled back Champion to {res['entry_id']} ({res['model_id']})")


@models_app.command("freeze-upcoming")
def models_freeze_upcoming_cmd(
    horizon_hours: Annotated[int, typer.Option("--horizon-hours")] = 72,
    model: Annotated[str, typer.Option("--model")] = "CHAMPION",
    json_out: JsonOpt = False,
    db: DbOpt = None,
) -> None:
    """Freeze pre-match predictions for upcoming scheduled series (immutable, is_backtest=0)."""
    svc = _svc(db)
    try:
        res = svc.freeze_upcoming_predictions(horizon_hours=horizon_hours, model_id=model)
    except StratcastError as exc:
        _emit_error("models freeze-upcoming", as_json=json_out, code=exc.code.value, message=exc.message,
                    recoverable=exc.recoverable, meta=svc.build_meta())
        return
    if json_out:
        typer.echo(json.dumps(make_envelope("models freeze-upcoming", res, meta=svc.build_meta()), indent=2, ensure_ascii=False))
        return
    console.print(f"Frozen={len(res['frozen'])}, already_frozen={res['already_frozen']}, skipped={len(res['skipped'])}")


@models_app.command("track-record")
def models_track_record_cmd(json_out: JsonOpt = False, db: DbOpt = None) -> None:
    """Score frozen pre-match predictions against finished results."""
    svc = _svc(db)
    try:
        res = svc.prospective_track_record()
    except StratcastError as exc:
        _emit_error("models track-record", as_json=json_out, code=exc.code.value, message=exc.message,
                    recoverable=exc.recoverable, meta=svc.build_meta())
        return
    if json_out:
        typer.echo(json.dumps(make_envelope("models track-record", res, meta=svc.build_meta()), indent=2, ensure_ascii=False))
        return
    console.print(res)


@features_app.command("list")
def features_list_cmd(group: Annotated[str | None, typer.Option("--group")] = None, json_out: JsonOpt = False) -> None:
    from stratcast.features.registry import group_counts, list_features_by_group

    rows = list_features_by_group(group=group)  # type: ignore[arg-type]
    if json_out:
        typer.echo(json.dumps(make_envelope("features list", {"features": rows, "count": len(rows), "groups": group_counts()}), indent=2, ensure_ascii=False))
        return
    console.print(f"Total registered PIT features: {len(rows)} | Groups: {group_counts()}")


@features_app.command("build")
def features_build_cmd(json_out: JsonOpt = False, db: DbOpt = None, as_of: AsOfOpt = None) -> None:
    from stratcast.core.clock import utc_now
    from stratcast.features.store import FeatureStore

    svc = _svc(db)
    dt = _parse_as_of(as_of) or utc_now()
    res = FeatureStore(svc.db).build_and_cache(
        dt,
        out_path=svc.config.snapshots_dir / "features_v2.parquet",
    )
    if json_out:
        typer.echo(json.dumps(make_envelope("features build", res, meta=svc.build_meta(as_of_utc=dt)), indent=2, ensure_ascii=False))
        return
    console.print(f"Built {res['n_rows']}x{res['n_features']} PIT Parquet -> {res['path']}")


@gpu_app.command("status")
def gpu_status_cmd(json_out: JsonOpt = False) -> None:
    from stratcast.compute import refresh_hardware_capabilities

    caps = refresh_hardware_capabilities()
    if json_out:
        typer.echo(json.dumps(make_envelope("gpu status", caps), indent=2, ensure_ascii=False))
        return
    console.print(caps)


@gpu_app.command("benchmark")
def gpu_benchmark_cmd(sims: Annotated[int, typer.Option("--sims")] = 50_000, json_out: JsonOpt = False) -> None:
    from stratcast.compute.benchmark import run_cpu_vs_gpu_benchmark

    res = run_cpu_vs_gpu_benchmark(n_sims=sims)
    if json_out:
        typer.echo(json.dumps(make_envelope("gpu benchmark", res), indent=2, ensure_ascii=False))
        return
    console.print(res)


@data_app.command("status")
def data_status_cmd(json_out: JsonOpt = False, db: DbOpt = None) -> None:
    svc = _svc(db)
    overview = svc.live.get_data_center_overview()
    if json_out:
        typer.echo(json.dumps(make_envelope("data status", overview, meta=svc.build_meta()), indent=2, ensure_ascii=False))
        return
    health = overview["health"]
    console.print(
        f"Freshness={health['freshness_status']} VRS age={health['vrs_age_days']}d "
        f"OpenConflicts={health['open_conflicts']} LiveMatches={overview['live_counts']['live']}"
    )


@data_app.command("verify")
def data_verify_cmd(stale_days: Annotated[int, typer.Option("--stale-days")] = 14, json_out: JsonOpt = False, db: DbOpt = None) -> None:
    """Audit database freshness, stale teams, missing profiles, and unresolved cross-source conflicts."""
    svc = _svc(db)
    cutoff = format_utc(utc_now() - timedelta(days=stale_days))
    with svc.db.connect() as conn:
        open_conflicts = int(conn.execute("SELECT COUNT(*) FROM data_conflicts WHERE status = 'open'").fetchone()[0])
        stale_teams = [
            dict(r)
            for r in conn.execute(
                """
                SELECT t.team_id, t.canonical_name, tp.roster_verified_at_utc, v.rank_pos
                FROM vrs_snapshots v
                JOIN teams t ON v.team_id = t.team_id
                LEFT JOIN team_profiles tp ON t.team_id = tp.team_id
                WHERE v.scope = 'global'
                  AND v.list_type = 'live'
                  AND v.snapshot_date = (SELECT MAX(snapshot_date) FROM vrs_snapshots WHERE scope = 'global' AND list_type = 'live' AND superseded_at_utc IS NULL)
                  AND v.superseded_at_utc IS NULL
                  AND v.rank_pos <= 50
                  AND (tp.roster_verified_at_utc IS NULL OR tp.roster_verified_at_utc < ?)
                ORDER BY v.rank_pos ASC
                """,
                (cutoff,),
            ).fetchall()
        ]
    res = {
        "stale_days_threshold": stale_days,
        "health": svc.check_prediction_data_health(),
        "open_conflicts": open_conflicts,
        "top50_stale_or_unverified_teams": stale_teams,
        "top50_stale_count": len(stale_teams),
    }
    if json_out:
        typer.echo(json.dumps(make_envelope("data verify", res, meta=svc.build_meta()), indent=2, ensure_ascii=False))
        return
    console.print(f"Verify complete: open_conflicts={open_conflicts}, top50_unverified={len(stale_teams)}")


@data_app.command("dry-run")
def data_dry_run_cmd(file: Annotated[Path, typer.Option(..., "--file")], json_out: JsonOpt = False, db: DbOpt = None) -> None:
    svc = _svc(db)
    res = svc.live.import_tabular_file(file, dry_run=True)
    if json_out:
        typer.echo(json.dumps(make_envelope("data dry-run", res, meta=svc.build_meta()), indent=2, ensure_ascii=False))
        return
    console.print(f"Batch {res['batch_id']} status={res['status']} conflicts={res['conflict_count']} requires_review={res['requires_review']}")


@data_app.command("import")
def data_import_cmd(
    file: Annotated[Path, typer.Option(..., "--file")],
    dry_run: Annotated[bool, typer.Option("--dry-run")] = False,
    approve: Annotated[bool, typer.Option("--approve")] = False,
    json_out: JsonOpt = False,
    db: DbOpt = None,
) -> None:
    svc = _svc(db)
    if dry_run:
        res = svc.live.import_tabular_file(file, dry_run=True)
    else:
        from stratcast.live.adapters import load_tabular_import_file
        raw = load_tabular_import_file(file)
        res = svc.agent_updater.apply_batch(raw_payload=raw, approve_review=approve)
    if json_out:
        typer.echo(json.dumps(make_envelope("data import", res, meta=svc.build_meta()), indent=2, ensure_ascii=False))
        return
    console.print(f"Batch {res['batch_id']} -> {res['status']}")


@data_app.command("apply")
def data_apply_cmd(
    batch_id: Annotated[str, typer.Option(..., "--batch-id")],
    approve: Annotated[bool, typer.Option("--approve")] = False,
    json_out: JsonOpt = False,
    db: DbOpt = None,
) -> None:
    svc = _svc(db)
    res = svc.agent_updater.apply_batch(batch_id=batch_id, approve_review=approve)
    if json_out:
        typer.echo(json.dumps(make_envelope("data apply", res, meta=svc.build_meta()), indent=2, ensure_ascii=False))
        return
    console.print(f"Applied batch {res['batch_id']} -> {res['status']}")


@data_app.command("conflicts")
def data_conflicts_cmd(status: Annotated[str, typer.Option("--status")] = "open", json_out: JsonOpt = False, db: DbOpt = None) -> None:
    svc = _svc(db)
    with svc.db.connect() as conn:
        rows = [
            dict(r)
            for r in conn.execute("SELECT * FROM data_conflicts WHERE status = ? ORDER BY detected_at_utc DESC LIMIT 100", (status,)).fetchall()
        ]
    res = {"conflicts": rows, "count": len(rows)}
    if json_out:
        typer.echo(json.dumps(make_envelope("data conflicts", res, meta=svc.build_meta()), indent=2, ensure_ascii=False))
        return
    console.print(f"Found {len(rows)} {status} conflict(s).")


@data_app.command("sources")
def data_sources_cmd(json_out: JsonOpt = False, db: DbOpt = None) -> None:
    svc = _svc(db)
    rows = svc.live.registry.list_sources()
    if json_out:
        typer.echo(json.dumps(make_envelope("data sources", {"sources": rows}, meta=svc.build_meta()), indent=2, ensure_ascii=False))
        return
    for s in rows:
        console.print(f"{s['source_id']:18s} enabled={str(s['enabled']):5s} health={s['health_status']:13s} ({s['display_name']})")


@data_app.command("rollback")
def data_rollback_cmd(
    batch_id: Annotated[str, typer.Option(..., "--batch-id", "--batch")],
    json_out: JsonOpt = False,
    db: DbOpt = None,
) -> None:
    svc = _svc(db)
    res = svc.agent_updater.rollback_batch(batch_id)
    if json_out:
        typer.echo(json.dumps(make_envelope("data rollback", res, meta=svc.build_meta()), indent=2, ensure_ascii=False))
        return
    console.print(f"Rolled back batch {batch_id}")


# ----------------------------------------------------------------------
# Roster Intelligence CLI
# ----------------------------------------------------------------------


@roster_app.command("analyze")
def roster_analyze_cmd(
    team: Annotated[str, typer.Option(..., "--team", "-t", help="Team ID, name, or alias")],
    map_name: Annotated[str | None, typer.Option("--map", help="Optional target map")] = None,
    as_of: AsOfOpt = None,
    json_out: JsonOpt = False,
    db: DbOpt = None,
) -> None:
    """Analyze a team's 8-dimension Roster Intelligence, PVI, CVI, leadership, synergy & uncertainty."""
    svc = _svc(db)
    ref = _parse_as_of(as_of)
    meta = svc.build_meta(as_of_utc=ref)
    try:
        res = svc.roster.get_team_intelligence(team, as_of_utc=ref, map_name=map_name)
    except StratcastError as exc:
        _emit_error("roster analyze", as_json=json_out, code=exc.code.value, message=exc.message, recoverable=exc.recoverable, meta=meta)
    if json_out:
        typer.echo(json.dumps(make_envelope("roster analyze", res, meta=meta), indent=2, ensure_ascii=False))
        return
    console.print(
        f"[cyan]{res['team']['canonical_name']}[/cyan] RIE={res['overall_score']} | "
        f"Current={res['adaptation']['current_effective_elo']} | Paper={res['adaptation']['paper_strength_elo']} | "
        f"Adapt={res['adaptation']['adaptation_progress']:.2f} | Sigma={res['uncertainty']['sigma_team_logit']}"
    )


@roster_app.command("player")
def roster_player_cmd(
    player: Annotated[str, typer.Option(..., "--player", "-p", help="Player ID or handle")],
    as_of: AsOfOpt = None,
    json_out: JsonOpt = False,
    db: DbOpt = None,
) -> None:
    """Inspect a player's Player Value Index (PVI), RAPM, VORP, role vector & teammate synergy."""
    svc = _svc(db)
    ref = _parse_as_of(as_of)
    meta = svc.build_meta(as_of_utc=ref)
    try:
        res = svc.roster.get_player_intelligence(player, as_of_utc=ref)
    except StratcastError as exc:
        _emit_error("roster player", as_json=json_out, code=exc.code.value, message=exc.message, recoverable=exc.recoverable, meta=meta)
    if json_out:
        typer.echo(json.dumps(make_envelope("roster player", res, meta=meta), indent=2, ensure_ascii=False))
        return
    pvi = res["pvi"]
    console.print(
        f"[cyan]{res['player']['canonical_handle']}[/cyan] PVI={pvi['pvi_score']} | "
        f"RAPM={pvi['rapm_mu']} (±{pvi['rapm_sigma']}) | VORP={pvi['vorp']} | tier={pvi['data_tier']}"
    )


@roster_app.command("transitions")
def roster_transitions_cmd(
    team: Annotated[str, typer.Option(..., "--team", "-t")],
    as_of: AsOfOpt = None,
    json_out: JsonOpt = False,
    db: DbOpt = None,
) -> None:
    """List historical detected roster transitions for a team."""
    svc = _svc(db)
    ref = _parse_as_of(as_of)
    meta = svc.build_meta(as_of_utc=ref)
    res = svc.roster.get_team_transitions(team, as_of_utc=ref)
    if json_out:
        typer.echo(json.dumps(make_envelope("roster transitions", res, meta=meta), indent=2, ensure_ascii=False))
        return
    console.print(f"{res['canonical_name']}: {res['total']} transition(s)")


@roster_app.command("simulate-change")
def roster_simulate_change_cmd(
    team: Annotated[str, typer.Option(..., "--team", "-t")],
    remove: Annotated[str | None, typer.Option("--remove", help="Comma-separated players to remove")] = None,
    add: Annotated[str | None, typer.Option("--add", help="Comma-separated players to add")] = None,
    igl: Annotated[str | None, typer.Option("--igl", help="Optional new IGL")] = None,
    coach: Annotated[str | None, typer.Option("--coach", help="Optional new coach")] = None,
    opponent: Annotated[str | None, typer.Option("--opponent", help="Optional opponent for win-prob delta")] = None,
    bo: Annotated[int, typer.Option("--bo")] = 3,
    as_of: AsOfOpt = None,
    json_out: JsonOpt = False,
    db: DbOpt = None,
) -> None:
    """Run holistic counterfactual roster change simulation."""
    svc = _svc(db)
    ref = _parse_as_of(as_of)
    meta = svc.build_meta(as_of_utc=ref)
    try:
        res = svc.roster.analyze_counterfactual(
            team_query=team,
            remove_players=_split_csv(remove),
            add_players=_split_csv(add),
            new_igl=igl,
            new_coach=coach,
            opponent_team_query=opponent,
            best_of=bo,
            as_of_utc=ref,
        )
    except StratcastError as exc:
        _emit_error("roster simulate-change", as_json=json_out, code=exc.code.value, message=exc.message, recoverable=exc.recoverable, meta=meta)
    if json_out:
        typer.echo(json.dumps(make_envelope("roster simulate-change", res, meta=meta), indent=2, ensure_ascii=False))
        return
    ss = res["strength_summary"]
    console.print(
        f"{res['team']['canonical_name']} ({res['event_type']}): "
        f"Before={ss['before_team_elo']} -> ShortTerm={ss['after_short_term_elo']} "
        f"| Paper={ss['after_paper_elo']} | LongTerm={ss['after_long_term_potential_elo']}"
    )


@roster_app.command("backtest")
def roster_backtest_cmd(
    refresh: Annotated[bool, typer.Option("--refresh")] = False,
    json_out: JsonOpt = False,
    db: DbOpt = None,
) -> None:
    """Inspect or refresh the independent Roster Intelligence A->G backtest report."""
    svc = _svc(db)
    meta = svc.build_meta()
    res = svc.roster.get_backtest_report(refresh=refresh)
    if json_out:
        typer.echo(json.dumps(make_envelope("roster backtest", res, meta=meta), indent=2, ensure_ascii=False))
        return
    for row in res.get("ablation_ladder", []):
        console.print(f"{row['stage']:30s} LL={row['log_loss']:.5f} Brier={row['brier']:.5f} Acc={row['accuracy']:.4f}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
