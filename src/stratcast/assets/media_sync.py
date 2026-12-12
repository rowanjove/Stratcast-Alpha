"""Compliant Liquipedia MediaWiki Action API syncer for official team logos & player portraits."""

from __future__ import annotations

import html
import re
import time
from typing import Any

import httpx

from stratcast.assets.manager import AssetManager
from stratcast.ingest.base import TokenBucketLimiter
from stratcast.storage.db import Database

LIQUIPEDIA_API_URL = "https://liquipedia.net/counterstrike/api.php"
LIQUIPEDIA_ORIGIN = "https://liquipedia.net"
DEFAULT_USER_AGENT = "StratcastAlpha/0.1 (local-cs2-analytics; https://github.com/rowanjove/Stratcast-Alpha)"

_PLACEHOLDER_PATTERNS = (
    "logo_filler",
    "cs_default",
    "default_logo",
    "liquipedia_default",
    "player_image_placeholder",
    "no_image",
)

_BLOCK_SPLIT_RE = re.compile(r'<div[^>]*data-sc-idx="(\d+)"[^>]*>(.*?)</div>', re.DOTALL)
_ICON_SPAN_RE = re.compile(
    r'<span[^>]*class="[^"]*team-template-image-icon([^"]*)"[^>]*>.*?<img([^>]+)>',
    re.DOTALL | re.IGNORECASE,
)
_BAD_TITLE_RE = re.compile(r"[\[\]{}|<>#]")
_ATTR_SRC_RE = re.compile(r'\bsrc="([^"]+)"')
_ATTR_SRCSET_RE = re.compile(r'\bsrcset="([^"]+)"')
_INFOBOX_IMG_RE = re.compile(
    r"^\s*\|\s*(image|imagedark|image_dark)\s*=\s*([^\n|{}<>]+)",
    re.MULTILINE | re.IGNORECASE,
)
_WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)(?:\|[^\]]*)?\]\]")

_ISO2_DEMONYMS: dict[str, tuple[str, ...]] = {
    "AR": ("argentine", "argentinian"),
    "AU": ("australian",),
    "BA": ("bosnian",),
    "BE": ("belgian",),
    "BG": ("bulgarian",),
    "BR": ("brazilian",),
    "BY": ("belarusian",),
    "CA": ("canadian",),
    "CL": ("chilean",),
    "CN": ("chinese",),
    "CZ": ("czech",),
    "DE": ("german",),
    "DK": ("danish",),
    "EE": ("estonian",),
    "ES": ("spanish",),
    "FI": ("finnish",),
    "FR": ("french",),
    "GB": ("british", "english"),
    "HU": ("hungarian",),
    "IL": ("israeli",),
    "JO": ("jordanian",),
    "KZ": ("kazakh", "kazakhstani"),
    "LT": ("lithuanian",),
    "LV": ("latvian",),
    "ME": ("montenegrin",),
    "MK": ("macedonian",),
    "MN": ("mongolian",),
    "NL": ("dutch",),
    "NO": ("norwegian",),
    "NZ": ("new zealand",),
    "PL": ("polish",),
    "PT": ("portuguese",),
    "RO": ("romanian",),
    "RS": ("serbian",),
    "RU": ("russian",),
    "SE": ("swedish",),
    "SK": ("slovak",),
    "TR": ("turkish",),
    "UA": ("ukrainian",),
    "US": ("american",),
    "UY": ("uruguayan",),
    "ZA": ("south african",),
}


def _extract_infobox_image_file(wikitext: str) -> str | None:
    if "infobox player" not in wikitext.lower():
        return None
    for k, raw_val in _INFOBOX_IMG_RE.findall(wikitext[:4500]):
        if k.lower() != "image":
            continue
        fname = _clean_wikitext_filename(raw_val)
        if fname:
            return f"File:{fname}"
    return None


def _pick_disambiguation_candidate(wikitext: str, player: dict[str, Any]) -> str | None:
    """Choose the best player page title from a Liquipedia disambiguation page."""
    handle = str(player.get("canonical_handle") or "").strip()
    if not handle:
        return None
    handle_l = handle.lower()
    country = str(player.get("country_code") or "").strip().upper()
    demonyms = _ISO2_DEMONYMS.get(country, ())
    real_tokens = [
        tok.lower()
        for tok in re.split(r"[\s\-_]+", str(player.get("real_name") or ""))
        if len(tok) >= 3
    ]
    team_name = str(player.get("team_name") or "").strip().lower()

    best_title: str | None = None
    best_score = -1.0
    for line in wikitext.splitlines():
        links = _WIKILINK_RE.findall(line)
        if not links:
            continue
        line_l = line.lower()
        for raw_target in links:
            target = raw_target.strip().replace("_", " ")
            tl = target.lower()
            if ":" in target or not target:
                continue
            if not (tl == handle_l or tl.startswith(f"{handle_l} (") or tl.startswith(f"{handle_l}_(") or handle_l in tl):
                continue
            if tl == handle_l:
                continue
            score = 1.0
            if "(player" in tl or "player)" in tl:
                score += 2.0
            if "(coach" in tl or "coach)" in tl:
                score += 1.0 if str(player.get("primary_role") or "").lower() == "coach" else -1.5
            if country and (f"|{country.lower()}}}" in line_l or f"flag|{country.lower()}" in line_l):
                score += 5.0
            if any(dem in tl or dem in line_l for dem in demonyms):
                score += 4.5
            if real_tokens and any(tok in line_l for tok in real_tokens):
                score += 4.0
            if team_name and len(team_name) >= 3 and team_name in line_l:
                score += 3.5
            if score > best_score:
                best_score = score
                best_title = target
    return best_title if best_score >= 2.0 else None


def _is_placeholder_url(url_or_name: str) -> bool:
    low = url_or_name.lower()
    return any(tok in low for tok in _PLACEHOLDER_PATTERNS)


def _normalize_media_url(raw_url: str) -> str:
    u = html.unescape(raw_url.strip())
    if u.startswith("//"):
        return f"https:{u}"
    if u.startswith("/"):
        return f"{LIQUIPEDIA_ORIGIN}{u}"
    return u


def _best_img_url(img_attrs: str) -> str | None:
    m_set = _ATTR_SRCSET_RE.search(img_attrs)
    if m_set:
        parts = [p.strip() for p in m_set.group(1).split(",") if p.strip()]
        # Pick highest multiplier (usually "2x" at end)
        best_url: str | None = None
        best_scale = 0.0
        for part in parts:
            tokens = part.split()
            if not tokens:
                continue
            url = tokens[0]
            scale = 1.0
            if len(tokens) > 1 and tokens[1].endswith("x"):
                try:
                    scale = float(tokens[1][:-1])
                except ValueError:
                    scale = 1.0
            if scale >= best_scale:
                best_scale = scale
                best_url = url
        if best_url:
            return _normalize_media_url(best_url)
    m_src = _ATTR_SRC_RE.search(img_attrs)
    if m_src:
        return _normalize_media_url(m_src.group(1))
    return None


def _clean_wikitext_filename(raw: str) -> str | None:
    val = re.sub(r"<!--.*?-->", "", raw, flags=re.DOTALL).strip()
    val = re.sub(r"^File:", "", val, flags=re.IGNORECASE).strip()
    if not val or "." not in val or _is_placeholder_url(val):
        return None
    ext = val.rsplit(".", 1)[-1].lower()
    if ext not in ("png", "jpg", "jpeg", "webp", "svg"):
        return None
    return val


def _guess_mime(content_type: str | None, url: str) -> str:
    if content_type:
        ct = content_type.split(";")[0].strip().lower()
        if ct.startswith("image/"):
            return "image/jpeg" if ct == "image/jpg" else ct
    low = url.lower().split("?", 1)[0]
    if low.endswith(".png"):
        return "image/png"
    if low.endswith(".webp"):
        return "image/webp"
    if low.endswith(".svg"):
        return "image/svg+xml"
    return "image/jpeg"


class LiquipediaMediaSyncer:
    """Fetches and locally caches official team logos (dark/light/allmode) and latest player photos."""

    def __init__(
        self,
        db: Database,
        assets: AssetManager,
        *,
        api_url: str = LIQUIPEDIA_API_URL,
        user_agent: str = DEFAULT_USER_AGENT,
        min_api_interval_sec: float = 2.5,
    ) -> None:
        self.db = db
        self.assets = assets
        self.api_url = api_url
        self.user_agent = user_agent
        self.limiter = TokenBucketLimiter(min_interval_sec=min_api_interval_sec)

    def _headers(self) -> dict[str, str]:
        return {
            "User-Agent": self.user_agent,
            "Accept-Encoding": "gzip",
            "Accept": "application/json",
        }

    def _api_json(
        self,
        client: httpx.Client,
        *,
        method: str = "GET",
        params: dict[str, str] | None = None,
        data: dict[str, str] | None = None,
    ) -> dict[str, Any] | None:
        for attempt in range(3):
            self.limiter.acquire()
            try:
                if method == "POST":
                    resp = client.post(self.api_url, data=data)
                else:
                    resp = client.get(self.api_url, params=params)
                if resp.status_code == 429 and attempt < 2:
                    retry_after = float(resp.headers.get("Retry-After", "15"))
                    time.sleep(min(35.0, max(5.0, retry_after)))
                    continue
                resp.raise_for_status()
                return dict(resp.json())
            except Exception:
                if attempt < 2:
                    time.sleep(3.0)
                    continue
                return None
        return None

    def _download_image(
        self, client: httpx.Client, url: str, url_cache: dict[str, tuple[bytes, str]]
    ) -> tuple[bytes, str] | None:
        if url in url_cache:
            return url_cache[url]
        for attempt in range(2):
            time.sleep(0.12)
            try:
                resp = client.get(url, headers={"User-Agent": self.user_agent, "Accept": "image/*,*/*;q=0.8"})
                if resp.status_code == 429 and attempt == 0:
                    retry_after = float(resp.headers.get("Retry-After", "3"))
                    time.sleep(min(10.0, max(2.0, retry_after)))
                    continue
                if resp.status_code != 200 or len(resp.content) < 128:
                    return None
                mime = _guess_mime(resp.headers.get("content-type"), url)
                if not mime.startswith("image/"):
                    return None
                url_cache[url] = (resp.content, mime)
                return resp.content, mime
            except Exception:
                if attempt == 1:
                    return None
        return None

    def _already_cached_ids(self, entity_type: str) -> set[str]:
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT entity_id FROM media_assets WHERE entity_type = ? AND status = 'cached'",
                (entity_type,),
            ).fetchall()
        return {str(r["entity_id"]) for r in rows}

    def _select_priority_teams(
        self, team_ids: list[str] | None, limit: int, *, exclude_ids: set[str] | None = None
    ) -> list[dict[str, Any]]:
        excluded = exclude_ids or set()
        with self.db.connect() as conn:
            if team_ids:
                placeholders = ",".join("?" for _ in team_ids)
                rows = conn.execute(
                    f"SELECT team_id, canonical_name FROM teams WHERE team_id IN ({placeholders})",
                    team_ids,
                ).fetchall()
                return [dict(r) for r in rows if str(r["team_id"]) not in excluded]

            ordered: list[dict[str, Any]] = []
            seen: set[str] = set()

            def _add_rows(q_rows: list[Any]) -> None:
                for r in q_rows:
                    tid = str(r["team_id"])
                    if tid not in seen and tid not in excluded:
                        seen.add(tid)
                        ordered.append({"team_id": tid, "canonical_name": str(r["canonical_name"])})

            # 1. Teams in ongoing or upcoming tournament stages (plus latest S-tier stages)
            st_rows = conn.execute(
                """
                SELECT ts.seeds_json
                FROM tournament_stages ts
                JOIN tournaments t ON ts.tournament_id = t.tournament_id
                WHERE ts.status IN ('ongoing', 'upcoming')
                   OR (t.tier = 'S' AND t.start_date_utc >= '2026-01-01')
                ORDER BY
                    CASE ts.status WHEN 'ongoing' THEN 0 WHEN 'upcoming' THEN 1 ELSE 2 END,
                    t.start_date_utc DESC
                """
            ).fetchall()
            active_tids: list[str] = []
            import json as _json

            for sr in st_rows:
                if sr["seeds_json"]:
                    try:
                        for item in _json.loads(sr["seeds_json"]):
                            tid = item.get("team_id") if isinstance(item, dict) else item
                            if isinstance(tid, str) and tid:
                                active_tids.append(tid)
                    except Exception:
                        pass
            if active_tids:
                ph = ",".join("?" for _ in set(active_tids))
                _add_rows(
                    conn.execute(
                        f"SELECT team_id, canonical_name FROM teams WHERE team_id IN ({ph})",
                        list(set(active_tids)),
                    ).fetchall()
                )

            # 2. Top VRS ranked teams (latest global snapshot)
            _add_rows(
                conn.execute(
                    """
                    SELECT t.team_id, t.canonical_name
                    FROM vrs_snapshots v
                    JOIN teams t ON v.team_id = t.team_id
                    WHERE v.scope = 'global'
                      AND v.list_type = 'live'
                      AND v.superseded_at_utc IS NULL
                      AND v.snapshot_date = (
                          SELECT MAX(snapshot_date) FROM vrs_snapshots
                          WHERE scope = 'global' AND list_type = 'live' AND superseded_at_utc IS NULL
                      )
                    ORDER BY v.rank_pos ASC
                    LIMIT ?
                    """,
                    (max(limit + len(excluded), 120),),
                ).fetchall()
            )

            # 3. Most active recent series teams
            if len(ordered) < limit:
                _add_rows(
                    conn.execute(
                        """
                        SELECT t.team_id, t.canonical_name, COUNT(*) AS cnt
                        FROM (
                            SELECT team1_id AS tid FROM series WHERE superseded_at_utc IS NULL
                            UNION ALL
                            SELECT team2_id AS tid FROM series WHERE superseded_at_utc IS NULL
                        ) s
                        JOIN teams t ON s.tid = t.team_id
                        GROUP BY t.team_id
                        ORDER BY cnt DESC
                        LIMIT ?
                        """,
                        (limit + len(excluded),),
                    ).fetchall()
                )

            return ordered[:limit]

    def _select_priority_players(
        self,
        player_ids: list[str] | None,
        team_ids: list[str] | None,
        limit: int,
        *,
        exclude_ids: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        excluded = exclude_ids or set()
        with self.db.connect() as conn:
            if player_ids:
                ph = ",".join("?" for _ in player_ids)
                rows = conn.execute(
                    f"""
                    SELECT p.player_id, p.canonical_handle, p.real_name, p.country_code, p.primary_role,
                           (
                               SELECT t.canonical_name
                               FROM roster_tenures rt
                               JOIN teams t ON rt.team_id = t.team_id
                               WHERE rt.player_id = p.player_id AND rt.superseded_at_utc IS NULL
                               ORDER BY CASE WHEN rt.effective_to_utc IS NULL THEN 0 ELSE 1 END, rt.effective_from_utc DESC
                               LIMIT 1
                           ) AS team_name
                    FROM players p
                    WHERE p.player_id IN ({ph})
                    """,
                    player_ids,
                ).fetchall()
                return [dict(r) for r in rows if str(r["player_id"]) not in excluded]

            ordered: list[dict[str, Any]] = []
            seen: set[str] = set()

            def _add_player_rows(q_rows: list[Any]) -> None:
                for r in q_rows:
                    pid = str(r["player_id"])
                    if pid not in seen and pid not in excluded:
                        seen.add(pid)
                        ordered.append(
                            {
                                "player_id": pid,
                                "canonical_handle": str(r["canonical_handle"]),
                                "real_name": r["real_name"],
                                "country_code": r["country_code"],
                                "primary_role": r["primary_role"],
                                "team_name": r["team_name"],
                            }
                        )

            target_teams = [t["team_id"] for t in self._select_priority_teams(team_ids, limit=96)]
            team_rank_map = {tid: idx for idx, tid in enumerate(target_teams)}

            if target_teams:
                ph = ",".join("?" for _ in target_teams)
                # Active & recent roster tenures on top VRS / active tournament teams,
                # prioritizing team VRS rank & match prominence (never dropping veteran stars!)
                rows = conn.execute(
                    f"""
                    SELECT p.player_id, p.canonical_handle, p.real_name, p.country_code, p.primary_role,
                           rt.team_id, t.canonical_name AS team_name,
                           CASE WHEN rt.effective_to_utc IS NULL THEN 0 ELSE 1 END AS is_former,
                           CASE WHEN COALESCE(rt.role, 'player') = 'coach' THEN 1 ELSE 0 END AS is_coach,
                           (SELECT COUNT(*) FROM player_stats_snapshots ps WHERE ps.player_id = p.player_id) AS stat_cnt
                    FROM roster_tenures rt
                    JOIN players p ON rt.player_id = p.player_id
                    JOIN teams t ON rt.team_id = t.team_id
                    WHERE rt.team_id IN ({ph})
                      AND rt.superseded_at_utc IS NULL
                      AND (rt.effective_to_utc IS NULL OR rt.effective_to_utc >= '2025-07-01')
                    """,
                    target_teams,
                ).fetchall()
                ranked_rows = sorted(
                    rows,
                    key=lambda r: (
                        int(r["is_former"]),
                        int(r["is_coach"]),
                        team_rank_map.get(str(r["team_id"]), 999),
                        -int(r["stat_cnt"] or 0),
                        str(r["canonical_handle"]).lower(),
                    ),
                )
                _add_player_rows(ranked_rows)

            if len(ordered) < limit:
                rows = conn.execute(
                    """
                    SELECT p.player_id, p.canonical_handle, p.real_name, p.country_code, p.primary_role,
                           (
                               SELECT t.canonical_name
                               FROM roster_tenures rt
                               JOIN teams t ON rt.team_id = t.team_id
                               WHERE rt.player_id = p.player_id AND rt.superseded_at_utc IS NULL
                               ORDER BY CASE WHEN rt.effective_to_utc IS NULL THEN 0 ELSE 1 END, rt.effective_from_utc DESC
                               LIMIT 1
                           ) AS team_name,
                           (SELECT COUNT(*) FROM player_stats_snapshots ps WHERE ps.player_id = p.player_id) AS stat_cnt
                    FROM players p
                    ORDER BY stat_cnt DESC, p.player_id ASC
                    LIMIT ?
                    """,
                    (limit + len(excluded) + 100,),
                ).fetchall()
                _add_player_rows(rows)

            return ordered[:limit]

    def sync_team_logos(
        self,
        *,
        team_ids: list[str] | None = None,
        limit: int = 80,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Fetch official team icons (lightmode/darkmode/allmode) from Liquipedia and cache locally."""
        cached = set() if force_refresh else self._already_cached_ids("team")
        targets = self._select_priority_teams(team_ids, limit=limit, exclude_ids=cached)

        if not targets:
            return {"requested": 0, "synced": 0, "failed": 0, "skipped_cached": True}

        synced = 0
        failed = 0
        unresolved: list[dict[str, Any]] = []
        url_cache: dict[str, tuple[bytes, str]] = {}

        with httpx.Client(headers=self._headers(), timeout=25.0, follow_redirects=True) as client:
            # Pass 1: Batch {{Team|...}} template parsing (up to 50 teams per API call)
            batch_size = 50
            for start in range(0, len(targets), batch_size):
                chunk = targets[start : start + batch_size]
                wikitext = "\n".join(
                    f'<div data-sc-idx="{i}">{{{{Team|{t["canonical_name"]}}}}}</div>'
                    for i, t in enumerate(chunk)
                )
                payload = self._api_json(
                    client,
                    method="POST",
                    data={
                        "action": "parse",
                        "text": wikitext,
                        "contentmodel": "wikitext",
                        "prop": "text",
                        "disablelimitreport": "1",
                        "format": "json",
                    },
                )
                if payload is None:
                    failed += len(chunk)
                    continue
                html_text = payload.get("parse", {}).get("text", {}).get("*", "")

                blocks = {int(idx): body for idx, body in _BLOCK_SPLIT_RE.findall(html_text)}
                for i, t in enumerate(chunk):
                    body = blocks.get(i, "")
                    variants: dict[str, str] = {}
                    for cls_str, img_attrs in _ICON_SPAN_RE.findall(body):
                        url = _best_img_url(img_attrs)
                        if not url or _is_placeholder_url(url):
                            continue
                        cls_l = cls_str.lower()
                        if "darkmode" in cls_l:
                            variants["dark"] = url
                        elif "lightmode" in cls_l:
                            variants["light"] = url
                        elif "allmode" in cls_l:
                            variants["default"] = url
                        else:
                            variants.setdefault("default", url)

                    if not variants:
                        unresolved.append(t)
                        continue

                    saved_any = False
                    for var_key, img_url in variants.items():
                        dl = self._download_image(client, img_url, url_cache)
                        if dl is None:
                            continue
                        content, mime = dl
                        self.assets.register_external_asset(
                            entity_type="team",
                            entity_id=t["team_id"],
                            content=content,
                            mime_type=mime,
                            source_name="liquipedia_commons",
                            license_info="Liquipedia / Official Team Media",
                            source_url=img_url,
                            variant=var_key,
                        )
                        saved_any = True
                    if saved_any:
                        synced += 1
                    else:
                        unresolved.append(t)

            # Pass 2: Fallback via Infobox team page revisions for any unresolved teams
            if unresolved:
                s2, f2 = self._sync_teams_via_infobox(client, unresolved, url_cache)
                synced += s2
                failed += f2

        return {
            "requested": len(targets),
            "synced": synced,
            "failed": failed,
            "skipped_cached": False,
        }

    def _sync_teams_via_infobox(
        self,
        client: httpx.Client,
        teams: list[dict[str, Any]],
        url_cache: dict[str, tuple[bytes, str]],
    ) -> tuple[int, int]:
        synced = 0
        failed = 0
        batch_size = 40
        for start in range(0, len(teams), batch_size):
            chunk = teams[start : start + batch_size]
            title_to_team: dict[str, dict[str, Any]] = {}
            titles: list[str] = []
            for t in chunk:
                name = t["canonical_name"]
                titles.append(name)
                title_to_team[name.lower()] = t

            payload = self._api_json(
                client,
                method="GET",
                params={
                    "action": "query",
                    "titles": "|".join(titles),
                    "redirects": "1",
                    "prop": "revisions",
                    "rvprop": "content",
                    "rvslots": "main",
                    "format": "json",
                },
            )
            if payload is None:
                failed += len(chunk)
                continue
            q = payload.get("query", {})

            # Build reverse map from final resolved page title -> original requested title(s)
            norm_map = {n["from"]: n["to"] for n in q.get("normalized", [])}
            redir_map = {rd["from"]: rd["to"] for rd in q.get("redirects", [])}

            final_to_teams: dict[str, list[dict[str, Any]]] = {}
            for orig in titles:
                cur = norm_map.get(orig, orig)
                cur = redir_map.get(cur, cur)
                final_to_teams.setdefault(cur, []).append(title_to_team[orig.lower()])

            # Extract File:... names from Infobox team
            team_files: dict[str, dict[str, str]] = {}  # team_id -> {variant: "File:..."}
            all_files: list[str] = []
            for page in q.get("pages", {}).values():
                if "missing" in page or not page.get("revisions"):
                    continue
                ptitle = str(page.get("title", ""))
                wt = page["revisions"][0].get("slots", {}).get("main", {}).get("*", "")[:3500]
                if "infobox team" not in wt.lower():
                    continue
                matches = _INFOBOX_IMG_RE.findall(wt)
                fmap: dict[str, str] = {}
                for k, raw_val in matches:
                    fname = _clean_wikitext_filename(raw_val)
                    if not fname:
                        continue
                    kl = k.lower()
                    ftitle = f"File:{fname}"
                    if "dark" in kl:
                        fmap["dark"] = ftitle
                    else:
                        fmap["light" if "lightmode" in fname.lower() else "default"] = ftitle
                if not fmap:
                    continue
                for tm in final_to_teams.get(ptitle, []):
                    team_files[tm["team_id"]] = fmap
                for ftitle in fmap.values():
                    if ftitle not in all_files:
                        all_files.append(ftitle)

            if not all_files:
                failed += len(chunk)
                continue

            file_urls = self._resolve_file_urls(client, all_files, thumb_width=256)
            for t in chunk:
                fmap = team_files.get(t["team_id"])
                if not fmap:
                    failed += 1
                    continue
                saved_any = False
                for var_key, ftitle in fmap.items():
                    url = file_urls.get(ftitle) or file_urls.get(ftitle.replace("_", " "))
                    if not url:
                        continue
                    dl = self._download_image(client, url, url_cache)
                    if dl is None:
                        continue
                    content, mime = dl
                    self.assets.register_external_asset(
                        entity_type="team",
                        entity_id=t["team_id"],
                        content=content,
                        mime_type=mime,
                        source_name="liquipedia_commons",
                        license_info="Liquipedia / Official Team Media",
                        source_url=url,
                        variant=var_key,
                    )
                    saved_any = True
                if saved_any:
                    synced += 1
                else:
                    failed += 1

        return synced, failed

    def _resolve_file_urls(
        self, client: httpx.Client, file_titles: list[str], *, thumb_width: int = 256
    ) -> dict[str, str]:
        out: dict[str, str] = {}
        batch_size = 45
        for start in range(0, len(file_titles), batch_size):
            chunk = file_titles[start : start + batch_size]
            payload = self._api_json(
                client,
                method="GET",
                params={
                    "action": "query",
                    "titles": "|".join(chunk),
                    "prop": "imageinfo",
                    "iiprop": "url|mime|size",
                    "iiurlwidth": str(thumb_width),
                    "format": "json",
                },
            )
            if payload is None:
                continue
            q = payload.get("query", {})

            norm_map = {n["from"]: n["to"] for n in q.get("normalized", [])}
            pages_by_title: dict[str, str] = {}
            for p in q.get("pages", {}).values():
                # Note: Liquipedia Commons files carry `"missing": ""` on wiki-local queries
                # even when `imageinfo` is populated from the shared repository!
                if not p.get("imageinfo"):
                    continue
                ii = p["imageinfo"][0]
                u = ii.get("thumburl") or ii.get("url")
                if u:
                    pages_by_title[str(p.get("title", ""))] = _normalize_media_url(str(u))

            for orig in chunk:
                resolved = norm_map.get(orig, orig)
                if resolved in pages_by_title:
                    out[orig] = pages_by_title[resolved]
                    out[resolved] = pages_by_title[resolved]
        return out

    def _resolve_players_by_titles(
        self,
        client: httpx.Client,
        title_player_pairs: list[tuple[str, dict[str, Any]]],
    ) -> tuple[dict[str, str], dict[str, str], list[dict[str, Any]]]:
        """Fetch revisions for (wiki_title, player) pairs.

        Returns `(player_id -> File:..., player_id -> disambig_target_title, still_unresolved_players)`.
        """
        player_file: dict[str, str] = {}
        disambig_targets: dict[str, str] = {}
        unresolved: list[dict[str, Any]] = []
        batch_size = 30

        for start in range(0, len(title_player_pairs), batch_size):
            chunk = title_player_pairs[start : start + batch_size]
            titles = [t for t, _ in chunk]
            title_to_players: dict[str, list[dict[str, Any]]] = {}
            for t, pl in chunk:
                title_to_players.setdefault(t, []).append(pl)

            payload = self._api_json(
                client,
                method="GET",
                params={
                    "action": "query",
                    "titles": "|".join(titles),
                    "redirects": "1",
                    "prop": "revisions",
                    "rvprop": "content",
                    "rvslots": "main",
                    "format": "json",
                },
            )
            if payload is None:
                unresolved.extend(pl for _, pl in chunk)
                continue
            q = payload.get("query", {})
            norm_map = {n["from"]: n["to"] for n in q.get("normalized", [])}
            redir_map = {rd["from"]: rd["to"] for rd in q.get("redirects", [])}

            final_to_players: dict[str, list[dict[str, Any]]] = {}
            for orig in titles:
                cur = norm_map.get(orig, orig)
                cur = redir_map.get(cur, cur)
                final_to_players.setdefault(cur, []).extend(title_to_players.get(orig, []))

            resolved_pids: set[str] = set()
            for page in q.get("pages", {}).values():
                if "missing" in page or not page.get("revisions"):
                    continue
                ptitle = str(page.get("title", ""))
                wt = page["revisions"][0].get("slots", {}).get("main", {}).get("*", "")
                ftitle = _extract_infobox_image_file(wt)
                matched_players = final_to_players.get(ptitle, [])
                if ftitle:
                    for pl in matched_players:
                        player_file[pl["player_id"]] = ftitle
                        resolved_pids.add(pl["player_id"])
                elif "disambiguation" in wt.lower() or "may refer to" in wt.lower() or "infobox player" not in wt.lower():
                    for pl in matched_players:
                        cand = _pick_disambiguation_candidate(wt, pl)
                        if cand:
                            disambig_targets[pl["player_id"]] = cand
                            resolved_pids.add(pl["player_id"])

            for _, pl in chunk:
                if pl["player_id"] not in resolved_pids:
                    unresolved.append(pl)

        return player_file, disambig_targets, unresolved

    def _search_player_wiki_title(self, client: httpx.Client, player: dict[str, Any]) -> str | None:
        handle = str(player.get("canonical_handle") or "").strip()
        if not handle:
            return None
        team_name = str(player.get("team_name") or "").strip()
        query = f'"{handle}" {team_name}' if team_name else handle
        payload = self._api_json(
            client,
            method="GET",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srnamespace": "0",
                "srlimit": "5",
                "format": "json",
            },
        )
        if not payload:
            return None
        handle_l = handle.lower()
        for hit in payload.get("query", {}).get("search", []):
            title = str(hit.get("title") or "").strip()
            tl = title.lower()
            if not title or "/" in title:
                continue
            if tl == handle_l or tl.startswith(f"{handle_l} ("):
                return title
        return None

    def sync_player_avatars(
        self,
        *,
        player_ids: list[str] | None = None,
        team_ids: list[str] | None = None,
        limit: int = 240,
        force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Fetch latest official tournament portraits for players via Liquipedia Infobox player."""
        cached = set() if force_refresh else self._already_cached_ids("player")
        targets = self._select_priority_players(player_ids, team_ids, limit=limit, exclude_ids=cached)

        if not targets:
            return {"requested": 0, "synced": 0, "failed": 0, "skipped_cached": True}

        valid_targets = [
            p
            for p in targets
            if p["canonical_handle"] and not _BAD_TITLE_RE.search(p["canonical_handle"])
        ]
        if not valid_targets:
            return {"requested": 0, "synced": 0, "failed": 0, "skipped_cached": False}

        player_by_id = {p["player_id"]: p for p in valid_targets}
        synced = 0
        failed = 0
        url_cache: dict[str, tuple[bytes, str]] = {}

        with httpx.Client(headers=self._headers(), timeout=25.0, follow_redirects=True) as client:
            # Pass 1: Direct lookup by canonical_handle
            pass1_pairs = [(p["canonical_handle"], p) for p in valid_targets]
            player_file, disambig_targets, unresolved = self._resolve_players_by_titles(client, pass1_pairs)

            # Pass 2: Follow resolved disambiguation page targets (e.g. NiKo -> NiKo_(Bosnian_player))
            if disambig_targets:
                pass2_pairs = [
                    (target_title, player_by_id[pid])
                    for pid, target_title in disambig_targets.items()
                    if pid in player_by_id
                ]
                pf2, _, unresolved2 = self._resolve_players_by_titles(client, pass2_pairs)
                player_file.update(pf2)
                unresolved.extend(unresolved2)

            # Pass 3: MediaWiki search fallback for a bounded number of high-priority unresolved players
            if unresolved:
                search_pairs: list[tuple[str, dict[str, Any]]] = []
                for pl in unresolved[:24]:
                    found_title = self._search_player_wiki_title(client, pl)
                    if found_title and found_title.lower() != str(pl["canonical_handle"]).lower():
                        search_pairs.append((found_title, pl))
                if search_pairs:
                    pf3, _, _ = self._resolve_players_by_titles(client, search_pairs)
                    player_file.update(pf3)

            all_files = list(dict.fromkeys(player_file.values()))
            file_urls = self._resolve_file_urls(client, all_files, thumb_width=256) if all_files else {}

            for pl in valid_targets:
                ftitle = player_file.get(pl["player_id"])
                if not ftitle:
                    failed += 1
                    continue
                url = file_urls.get(ftitle) or file_urls.get(ftitle.replace("_", " "))
                if not url:
                    failed += 1
                    continue
                dl = self._download_image(client, url, url_cache)
                if dl is None:
                    failed += 1
                    continue
                content, mime = dl
                self.assets.register_external_asset(
                    entity_type="player",
                    entity_id=pl["player_id"],
                    content=content,
                    mime_type=mime,
                    source_name="liquipedia_commons",
                    license_info="Liquipedia / Official Tournament Player Portrait",
                    source_url=url,
                    variant="default",
                )
                synced += 1

        return {
            "requested": len(valid_targets),
            "synced": synced,
            "failed": failed,
            "skipped_cached": False,
        }
