"""Valve Regional Standings (VRS) official Git repository adapter and parsers."""

from __future__ import annotations

import hashlib
import io
import re
import shutil
import subprocess
import time
import zipfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from stratcast.core.clock import parse_utc, utc_now
from stratcast.core.errors import ErrorCode, StratcastError
from stratcast.core.models import VrsEntry
from stratcast.ingest.base import RawIngestRecord, TokenBucketLimiter

_STANDINGS_FILE_RE = re.compile(
    r"standings_(global|europe|americas|asia)_(\d{4}_\d{2}_\d{2})\.md$"
)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")


@dataclass(slots=True)
class VrsDetailMatchRow:
    match_played: int
    match_id: int
    date_str: str
    opponent_name: str
    outcome: str  # "W" | "L"
    age_weight: float | None
    event_weight: float | None
    bounty_collected: float | None
    opponent_network: float | None
    lan_wins: float | None
    h2h_adj: float | None
    roster_handles: list[str]


@dataclass(slots=True)
class VrsDetailRecord:
    team_name: str
    roster_handles: list[str]
    global_rank: int | None
    region: str
    final_rank_value: float | None
    starting_rank_value: float | None
    bounty_offered: float | None
    bounty_collected: float | None
    opponent_network: float | None
    lan_wins: float | None
    matches: list[VrsDetailMatchRow]


def _parse_float_cell(cell: str) -> float | None:
    text = cell.strip()
    if not text or text == "-":
        return None
    # Handle format like "0.891 (0.891)" or "1 (1.000)" -> extract outer or parenthesized
    m = re.search(r"\(([-+]?\d*\.?\d+)\)", text)
    if m:
        return float(m.group(1))
    m2 = re.match(r"[-+]?\d*\.?\d+", text)
    return float(m2.group(0)) if m2 else None


def parse_vrs_standings_markdown(
    markdown: str,
    *,
    snapshot_date: str,
    scope: str,
    list_type: str,
    published_at_utc: datetime | None = None,
) -> list[tuple[VrsEntry, str | None]]:
    """Parse VRS standings markdown into `(VrsEntry, detail_rel_path)` pairs."""
    pub = published_at_utc or parse_utc(f"{snapshot_date}T23:59:59Z")
    entries: list[tuple[VrsEntry, str | None]] = []

    for line in markdown.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if len(cells) < 4 or not cells[0].isdigit():
            continue
        rank_pos = int(cells[0])
        points = int(cells[1])
        team_name = cells[2]
        roster = [p.strip() for p in cells[3].split(",") if p.strip()]
        detail_path: str | None = None
        if len(cells) >= 5:
            m = _MD_LINK_RE.search(cells[4])
            if m:
                detail_path = m.group(2).strip()
        entries.append(
            (
                VrsEntry(
                    snapshot_date=snapshot_date,
                    scope=scope,
                    list_type=list_type,
                    rank_pos=rank_pos,
                    vrs_points=points,
                    team_name=team_name,
                    roster_handles=roster,
                    published_at_utc=pub,
                ),
                detail_path,
            )
        )
    return entries


def parse_vrs_detail_markdown(markdown: str) -> VrsDetailRecord:
    """Parse a VRS team detail markdown file (factors + 6-month match log + 5-player lineups)."""
    team_name = ""
    roster_handles: list[str] = []
    global_rank: int | None = None
    region = "Unknown"
    final_rank_value: float | None = None
    starting_rank_value: float | None = None
    bounty_offered: float | None = None
    bounty_collected: float | None = None
    opponent_network: float | None = None
    lan_wins: float | None = None
    matches: list[VrsDetailMatchRow] = []

    for line in markdown.splitlines():
        clean = re.sub(r"<br\s*/?>", "", line).strip()
        if clean.startswith("Team Name:"):
            team_name = clean.split(":", 1)[1].strip()
        elif clean.startswith("Roster:"):
            roster_handles = [p.strip() for p in clean.split(":", 1)[1].split(",") if p.strip()]
        elif clean.startswith("Global Rank:"):
            m = re.search(r"\[(\d+)\]", clean)
            if m:
                global_rank = int(m.group(1))
        elif clean.startswith("Region:"):
            m = re.search(r"\[([^\]]+)\]", clean)
            if m:
                region = m.group(1).strip()
        elif clean.startswith("Final Rank Value:"):
            val = _parse_float_cell(clean.split(":", 1)[1])
            final_rank_value = val
        elif clean.startswith("Final Rank Value ("):
            m = re.search(r"Starting Rank Value\s*\(([-+]?\d*\.?\d+)\)", clean)
            if m:
                starting_rank_value = float(m.group(1))
        elif clean.startswith("- Bounty Offered:"):
            bounty_offered = _parse_float_cell(clean.split(":", 1)[1])
        elif clean.startswith("- Bounty Collected:"):
            bounty_collected = _parse_float_cell(clean.split(":", 1)[1])
        elif clean.startswith("- Opponent Network:"):
            opponent_network = _parse_float_cell(clean.split(":", 1)[1])
        elif clean.startswith("- LAN Wins:"):
            lan_wins = _parse_float_cell(clean.split(":", 1)[1])
        elif clean.startswith("|"):
            cells = [c.strip() for c in clean.strip("|").split("|")]
            if len(cells) >= 12 and cells[0].isdigit() and cells[1].isdigit():
                matches.append(
                    VrsDetailMatchRow(
                        match_played=int(cells[0]),
                        match_id=int(cells[1]),
                        date_str=cells[2],
                        opponent_name=cells[3],
                        outcome=cells[4],
                        age_weight=_parse_float_cell(cells[5]),
                        event_weight=_parse_float_cell(cells[6]),
                        bounty_collected=_parse_float_cell(cells[7]),
                        opponent_network=_parse_float_cell(cells[8]),
                        lan_wins=_parse_float_cell(cells[9]),
                        h2h_adj=_parse_float_cell(cells[10]),
                        roster_handles=[p.strip() for p in cells[11].split(",") if p.strip()],
                    )
                )

    return VrsDetailRecord(
        team_name=team_name,
        roster_handles=roster_handles,
        global_rank=global_rank,
        region=region,
        final_rank_value=final_rank_value,
        starting_rank_value=starting_rank_value,
        bounty_offered=bounty_offered,
        bounty_collected=bounty_collected,
        opponent_network=opponent_network,
        lan_wins=lan_wins,
        matches=matches,
    )


class VrsGitAdapter:
    """Adapter for Valve's official `counter-strike_regional_standings` Git repository."""

    source_name = "vrs_git"

    def __init__(
        self,
        repo_dir: Path | str = Path("data/external/vrs_repo"),
        repo_url: str = "https://github.com/ValveSoftware/counter-strike_regional_standings.git",
        *,
        scopes: tuple[str, ...] = ("global",),
        list_types: tuple[str, ...] = ("invitation", "live"),
    ) -> None:
        self.repo_dir = Path(repo_dir)
        self.repo_url = repo_url
        self.scopes = scopes
        self.list_types = list_types

    def sync_archive(self) -> str:
        """
        Download Valve's official GitHub branch ZIP archive via HTTP(S) (respecting
        system/env proxies) and extract `invitation/` + `live/` markdown snapshots
        (including `details/`) into `self.repo_dir`.
        """
        import httpx

        archive_url = self.repo_url[:-4] if self.repo_url.endswith(".git") else self.repo_url
        archive_url = f"{archive_url.rstrip('/')}/archive/refs/heads/main.zip"
        try:
            with httpx.Client(timeout=120.0, follow_redirects=True) as client:
                resp = client.get(archive_url)
                resp.raise_for_status()
                raw_bytes = resp.content
        except Exception as exc:
            raise StratcastError(
                ErrorCode.UPSTREAM_TIMEOUT,
                f"Failed to download Valve VRS archive ZIP: {exc}",
                recoverable=True,
            ) from exc

        digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
        self.repo_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            members = zf.namelist()
            prefix = ""
            if members and "/" in members[0]:
                prefix = members[0].split("/", 1)[0] + "/"
            for lt in self.list_types:
                sub = self.repo_dir / lt
                if sub.is_dir():
                    shutil.rmtree(sub, ignore_errors=True)
            for member in members:
                if member.endswith("/"):
                    continue
                rel = member[len(prefix) :] if prefix and member.startswith(prefix) else member
                top = rel.split("/", 1)[0]
                if top not in self.list_types and not rel.endswith(".md"):
                    continue
                if top not in self.list_types:
                    continue
                dest = (self.repo_dir / rel).resolve()
                if not str(dest).startswith(str(self.repo_dir.resolve())):
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(member))
        return f"zip:{digest}"

    def sync_repo(self) -> str:
        """Clone or fast-forward pull the official VRS Git repository, falling back to HTTPS ZIP archive."""
        try:
            if (self.repo_dir / ".git").is_dir():
                subprocess.run(
                    ["git", "-C", str(self.repo_dir), "pull", "--ff-only"],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=120,
                )
            else:
                self.repo_dir.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    ["git", "clone", "--depth", "1", self.repo_url, str(self.repo_dir)],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
            res = subprocess.run(
                ["git", "-C", str(self.repo_dir), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
                timeout=15,
            )
            return res.stdout.strip()
        except Exception:
            return self.sync_archive()

    def health_check(self) -> dict[str, str]:
        if (self.repo_dir / ".git").is_dir():
            return {"status": "ready", "repo_dir": str(self.repo_dir)}
        if (self.repo_dir / "live").is_dir() or (self.repo_dir / "invitation").is_dir():
            return {"status": "ready_archive", "repo_dir": str(self.repo_dir)}
        return {"status": "uninitialized", "repo_dir": str(self.repo_dir)}

    def discover_latest_snapshot_specs_http(
        self,
        *,
        list_types: tuple[str, ...] = ("live", "invitation"),
        max_per_list_type: int = 2,
        lookback_days: int = 40,
    ) -> list[tuple[str, str, str]]:
        """Discover the latest available VRS snapshot dates from Valve's official GitHub repo."""
        import httpx

        now = utc_now()
        candidate_years = sorted({str(now.year), str((now - timedelta(days=lookback_days)).year)}, reverse=True)
        api_headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "StratcastAlpha/0.1 (local-cs2-analytics; https://github.com/rowanjove/Stratcast-Alpha)",
        }
        base_raw = "https://raw.githubusercontent.com/ValveSoftware/counter-strike_regional_standings/main"
        found: list[tuple[str, str, str]] = []

        with httpx.Client(timeout=15.0, follow_redirects=True, headers=api_headers) as client:
            for lt in list_types:
                dates_for_lt: list[tuple[str, str]] = []
                for yr in candidate_years:
                    try:
                        resp = client.get(
                            f"https://api.github.com/repos/ValveSoftware/counter-strike_regional_standings/contents/{lt}/{yr}"
                        )
                        if resp.status_code == 200 and isinstance(resp.json(), list):
                            for item in resp.json():
                                name = str(item.get("name") or "")
                                m = _STANDINGS_FILE_RE.match(name)
                                if m and m.group(1) == "global":
                                    dates_for_lt.append((yr, m.group(2).replace("_", "-")))
                    except Exception:
                        pass
                if dates_for_lt:
                    uniq_sorted = sorted(set(dates_for_lt), key=lambda x: x[1], reverse=True)
                    for yr, d_str in uniq_sorted[:max_per_list_type]:
                        found.append((yr, lt, d_str))
                    continue

                # Fallback when GitHub REST API is rate-limited: probe raw.githubusercontent.com day by day
                probed: list[tuple[str, str]] = []
                for delta in range(0, lookback_days + 1):
                    dt = now - timedelta(days=delta)
                    yr = str(dt.year)
                    d_str = dt.strftime("%Y-%m-%d")
                    url = f"{base_raw}/{lt}/{yr}/standings_global_{d_str.replace('-', '_')}.md"
                    try:
                        r = client.head(url)
                        if r.status_code == 200:
                            probed.append((yr, d_str))
                            if len(probed) >= max_per_list_type:
                                break
                    except Exception:
                        continue
                for yr, d_str in probed:
                    found.append((yr, lt, d_str))

        return found

    def fetch_vrs_snapshots_http(
        self,
        specs: list[tuple[str, str, str]],
        *,
        scope: str = "global",
        fetch_details_top_n: int = 0,
        detail_team_names: set[str] | None = None,
        max_workers: int = 8,
    ) -> list[RawIngestRecord]:
        """Fetch targeted Valve VRS markdown snapshots directly via raw.githubusercontent.com."""
        import httpx

        base_raw = "https://raw.githubusercontent.com/ValveSoftware/counter-strike_regional_standings/main"
        limits = httpx.Limits(max_connections=max(8, max_workers + 4), max_keepalive_connections=max(8, max_workers))
        out: list[RawIngestRecord] = []

        def _get_text(client: httpx.Client, url: str) -> tuple[int, str]:
            for attempt in range(3):
                try:
                    r = client.get(url)
                    return r.status_code, (r.text if r.status_code == 200 else "")
                except Exception:
                    if attempt == 2:
                        return 0, ""
                    time.sleep(0.4 * (attempt + 1))
            return 0, ""

        norm_filter = {n.strip().lower() for n in detail_team_names} if detail_team_names else None
        with httpx.Client(timeout=20.0, limits=limits, follow_redirects=True) as client:
            detail_jobs: list[tuple[int, VrsEntry, str, datetime, str]] = []
            for year, list_type, snap_date in specs:
                date_under = snap_date.replace("-", "_")
                rel_dir = f"{list_type}/{year}"
                url = f"{base_raw}/{rel_dir}/standings_{scope}_{date_under}.md"
                st, text = _get_text(client, url)
                if st != 200 or not text:
                    continue
                pub_dt = parse_utc(f"{snap_date}T23:59:59Z")
                for idx, (entry, rel_detail) in enumerate(
                    parse_vrs_standings_markdown(
                        text,
                        snapshot_date=snap_date,
                        scope=scope,
                        list_type=list_type,
                        published_at_utc=pub_dt,
                    )
                ):
                    want_detail = bool(rel_detail) and (
                        (fetch_details_top_n > 0 and idx < fetch_details_top_n)
                        or (norm_filter is not None and entry.team_name.strip().lower() in norm_filter)
                    )
                    det_url = f"{base_raw}/{rel_dir}/{rel_detail.lstrip('./')}" if want_detail and rel_detail else ""
                    pos = len(detail_jobs)
                    detail_jobs.append((pos, entry, det_url, pub_dt, snap_date))

            def _fetch_one(job: tuple[int, VrsEntry, str, datetime, str]) -> tuple[int, VrsEntry, VrsDetailRecord | None, datetime, str]:
                pos, entry, det_url, pub_dt, snap_date = job
                if not det_url:
                    return pos, entry, None, pub_dt, snap_date
                st, det_txt = _get_text(client, det_url)
                if st == 200 and det_txt:
                    det_rec = parse_vrs_detail_markdown(det_txt)
                    entry = entry.model_copy(
                        update={
                            "bounty_offered": det_rec.bounty_offered,
                            "bounty_collected": det_rec.bounty_collected,
                            "opponent_network": det_rec.opponent_network,
                            "lan_wins": det_rec.lan_wins,
                        }
                    )
                    return pos, entry, det_rec, pub_dt, snap_date
                return pos, entry, None, pub_dt, snap_date

            with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
                results = list(pool.map(_fetch_one, detail_jobs))
            results.sort(key=lambda x: x[0])
            for _, entry, detail_rec, pub_dt, snap_date in results:
                out.append(
                    RawIngestRecord(
                        source=self.source_name,
                        record_type="vrs_snapshot",
                        payload={
                            "entry": entry,
                            "region": detail_rec.region if detail_rec else "Unknown",
                            "detail": detail_rec,
                        },
                        published_at_utc=pub_dt,
                        cursor_hint=snap_date,
                    )
                )
        return out

    def fetch_incremental(
        self,
        since_utc: datetime | None,
        rate_limiter: TokenBucketLimiter,
    ) -> Iterator[RawIngestRecord]:
        del rate_limiter  # Local Git clone/files; no HTTP API throttling required
        if not self.repo_dir.is_dir():
            return

        for list_type in self.list_types:
            base = self.repo_dir / list_type
            if not base.is_dir():
                continue
            for md_file in sorted(base.rglob("standings_*.md")):
                m = _STANDINGS_FILE_RE.search(md_file.name)
                if not m:
                    continue
                scope, date_under = m.group(1), m.group(2)
                if scope not in self.scopes:
                    continue
                snap_date = date_under.replace("_", "-")
                pub_dt = parse_utc(f"{snap_date}T23:59:59Z")
                if since_utc is not None and pub_dt <= since_utc:
                    continue

                text = md_file.read_text(encoding="utf-8")
                parsed_rows = parse_vrs_standings_markdown(
                    text,
                    snapshot_date=snap_date,
                    scope=scope,
                    list_type=list_type,
                    published_at_utc=pub_dt,
                )
                for entry, rel_detail in parsed_rows:
                    detail_rec: VrsDetailRecord | None = None
                    if rel_detail:
                        det_path = (md_file.parent / rel_detail).resolve()
                        if det_path.is_file():
                            detail_rec = parse_vrs_detail_markdown(
                                det_path.read_text(encoding="utf-8")
                            )
                            entry = entry.model_copy(
                                update={
                                    "bounty_offered": detail_rec.bounty_offered,
                                    "bounty_collected": detail_rec.bounty_collected,
                                    "opponent_network": detail_rec.opponent_network,
                                    "lan_wins": detail_rec.lan_wins,
                                }
                            )
                    yield RawIngestRecord(
                        source=self.source_name,
                        record_type="vrs_snapshot",
                        payload={
                            "entry": entry,
                            "region": detail_rec.region if detail_rec else "Unknown",
                            "detail": detail_rec,
                        },
                        published_at_utc=pub_dt,
                        cursor_hint=snap_date,
                    )
