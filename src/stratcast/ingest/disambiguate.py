"""Entity disambiguation, alias resolution, and Competitive Core (>=3/5 overlap) tracking."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path

import yaml

from stratcast.core.clock import format_utc, parse_utc, utc_now
from stratcast.storage.db import Database
from stratcast.storage.repository import StratcastRepository

_ORG_STOPWORDS = ("esports", "esport", "gaming", "team", "club", "clan")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def normalize_entity_key(raw: str) -> str:
    """Normalize a team or player name to a stable lowercase alphanumeric key."""
    text = raw.strip().lower()
    tokens = [t for t in _NON_ALNUM_RE.split(text) if t]
    # Remove leading/trailing generic org suffixes only if non-empty remains
    filtered = [t for t in tokens if t not in _ORG_STOPWORDS]
    if filtered:
        tokens = filtered
    return "".join(tokens) or _NON_ALNUM_RE.sub("", text)


def _slug_id(prefix: str, canonical: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", canonical.strip().lower()).strip("_")
    if not slug:
        slug = hashlib.sha1(canonical.encode("utf-8")).hexdigest()[:10]
    return f"{prefix}:{slug}"


class EntityResolver:
    """Resolves multi-source team/player aliases and tracks VRS 3-player Competitive Cores."""

    def __init__(
        self,
        repo: StratcastRepository,
        aliases_override_path: Path | str | None = Path("configs/overrides/aliases.yaml"),
    ) -> None:
        self.repo = repo
        self.team_overrides: dict[str, str] = {}
        self.player_overrides: dict[str, str] = {}
        if aliases_override_path is not None:
            path = Path(aliases_override_path)
            if path.is_file():
                raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
                for k, v in (raw.get("team_aliases") or {}).items():
                    self.team_overrides[normalize_entity_key(str(k))] = str(v)
                    self.team_overrides[str(k).strip().lower()] = str(v)
                for k, v in (raw.get("player_aliases") or {}).items():
                    self.player_overrides[normalize_entity_key(str(k))] = str(v)

    def resolve_team(
        self,
        raw_name: str,
        *,
        source: str,
        region: str = "Unknown",
        external_id: str | None = None,
        now_utc: datetime | None = None,
    ) -> str:
        """Resolve raw team name/tag into canonical `team_id`, creating alias & entity if new."""
        raw_clean = raw_name.strip()
        if raw_clean.startswith("team:"):
            hit = self.repo.conn.execute(
                "SELECT team_id FROM teams WHERE team_id = ?", (raw_clean,)
            ).fetchone()
            if hit is not None:
                return str(hit["team_id"])
        lower_raw = raw_clean.lower()
        norm_key = normalize_entity_key(raw_clean)

        # 1. Manual override takes top precedence
        override_name = self.team_overrides.get(lower_raw) or self.team_overrides.get(norm_key)
        if override_name:
            canon_name = override_name
            canon_key = normalize_entity_key(canon_name)
        else:
            canon_name = raw_clean
            canon_key = norm_key

        # 2. Existing alias lookup (source-specific first, then cross-source normalized key)
        row = self.repo.conn.execute(
            "SELECT team_id FROM team_aliases WHERE source = ? AND normalized_key = ?",
            (source, norm_key),
        ).fetchone()
        if row is not None:
            team_id = str(row["team_id"])
            if region != "Unknown":
                self.repo.upsert_team(team_id, canon_name, region=region, now_utc=now_utc)
            return team_id

        row_cross = self.repo.conn.execute(
            "SELECT team_id FROM team_aliases WHERE normalized_key = ? LIMIT 1",
            (canon_key,),
        ).fetchone()
        if row_cross is not None:
            team_id = str(row_cross["team_id"])
            self.repo.add_team_alias(
                team_id, source=source, alias_name=raw_clean, normalized_key=norm_key, external_id=external_id
            )
            return team_id

        # 3. Create or update canonical team entity
        team_id = _slug_id("team", canon_key or raw_clean)
        self.repo.upsert_team(team_id, canon_name, region=region, now_utc=now_utc)
        self.repo.add_team_alias(
            team_id, source=source, alias_name=raw_clean, normalized_key=norm_key, external_id=external_id
        )
        if canon_key != norm_key:
            self.repo.add_team_alias(
                team_id, source="canonical", alias_name=canon_name, normalized_key=canon_key
            )
        return team_id

    def resolve_player(
        self,
        raw_handle: str,
        *,
        source: str,
        role: str = "unknown",
        steam_id64: str | None = None,
        now_utc: datetime | None = None,
    ) -> str:
        """Resolve raw player handle into canonical `player_id`."""
        raw_clean = raw_handle.strip()
        if raw_clean.startswith("player:"):
            hit = self.repo.conn.execute(
                "SELECT player_id FROM players WHERE player_id = ?", (raw_clean,)
            ).fetchone()
            if hit is not None:
                return str(hit["player_id"])
        norm_key = normalize_entity_key(raw_clean)
        canon_handle = self.player_overrides.get(norm_key, raw_clean)
        canon_key = normalize_entity_key(canon_handle)

        if canon_key != norm_key:
            row_override = self.repo.conn.execute(
                "SELECT player_id FROM player_aliases WHERE normalized_key = ? LIMIT 1",
                (canon_key,),
            ).fetchone()
            if row_override is not None:
                pid = str(row_override["player_id"])
                self.repo.conn.execute(
                    """
                    UPDATE player_aliases
                    SET player_id = ?
                    WHERE source = ? AND normalized_key = ? AND player_id != ?
                    """,
                    (pid, source, norm_key, pid),
                )
                self.repo.add_player_alias(
                    pid, source=source, alias_handle=raw_clean, normalized_key=norm_key, steam_id64=steam_id64
                )
                return pid

        row = self.repo.conn.execute(
            "SELECT player_id FROM player_aliases WHERE source = ? AND normalized_key = ?",
            (source, norm_key),
        ).fetchone()
        if row is not None:
            return str(row["player_id"])

        row_cross = self.repo.conn.execute(
            "SELECT player_id FROM player_aliases WHERE normalized_key = ? LIMIT 1",
            (canon_key,),
        ).fetchone()
        if row_cross is not None:
            pid = str(row_cross["player_id"])
            self.repo.add_player_alias(
                pid, source=source, alias_handle=raw_clean, normalized_key=norm_key, steam_id64=steam_id64
            )
            return pid

        pid = _slug_id("player", canon_key or raw_clean)
        self.repo.upsert_player(pid, canon_handle, primary_role=role, now_utc=now_utc)
        self.repo.add_player_alias(
            pid, source=source, alias_handle=raw_clean, normalized_key=norm_key, steam_id64=steam_id64
        )
        return pid

    def resolve_or_create_core(
        self,
        *,
        team_id: str,
        player_ids: list[str],
        effective_from_utc: datetime,
        published_at_utc: datetime,
        source: str,
        role_overrides: dict[str, str] | None = None,
    ) -> str:
        """
        Follow Valve VRS 3-player Competitive Core inheritance with strict non-overlapping
        chronological tenures per team:
        - Overlap >= 3 with an active core inherits that core_id (even across org transfers).
        - Out-of-order historical inserts close at the next chronological tenure start
          rather than leaving `effective_to_utc` NULL over newer rosters.
        """
        incoming_set = set(player_ids)
        eff_str = format_utc(effective_from_utc)
        now = utc_now()
        now_str = format_utc(now)
        if not incoming_set:
            core_id = f"core:{team_id.split(':', 1)[-1]}_empty"
            self.repo.upsert_competitive_core(core_id, team_id, effective_from_utc)
            return core_id

        # Load tenures active at `effective_from_utc` across all cores
        rows = self.repo.conn.execute(
            """
            SELECT rt.core_id, rt.team_id, rt.player_id, rt.effective_from_utc
            FROM roster_tenures rt
            WHERE rt.superseded_at_utc IS NULL
              AND rt.role IN ('starter', 'igl')
              AND rt.effective_from_utc <= ?
              AND (rt.effective_to_utc IS NULL OR rt.effective_to_utc > ?)
            """,
            (eff_str, eff_str),
        ).fetchall()
        core_players: dict[str, set[str]] = {}
        core_team: dict[str, str] = {}
        core_last_ts: dict[str, str] = {}
        for r in rows:
            cid = str(r["core_id"])
            core_players.setdefault(cid, set()).add(str(r["player_id"]))
            core_team[cid] = str(r["team_id"])
            ts = str(r["effective_from_utc"])
            if cid not in core_last_ts or ts > core_last_ts[cid]:
                core_last_ts[cid] = ts

        # Check if there is a strictly newer tenure already recorded for this team
        next_row = self.repo.conn.execute(
            """
            SELECT MIN(effective_from_utc) AS next_eff
            FROM roster_tenures
            WHERE team_id = ?
              AND superseded_at_utc IS NULL
              AND role IN ('starter', 'igl')
              AND effective_from_utc > ?
            """,
            (team_id, eff_str),
        ).fetchone()
        next_eff_dt = (
            parse_utc(str(next_row["next_eff"]))
            if next_row is not None and next_row["next_eff"] is not None
            else None
        )

        # Check current team lineup already recorded at/before `eff_str`
        team_cur_rows = self.repo.conn.execute(
            """
            SELECT tenure_id, core_id, player_id, role, effective_from_utc, effective_to_utc
            FROM roster_tenures
            WHERE team_id = ?
              AND superseded_at_utc IS NULL
              AND role IN ('starter', 'igl')
              AND effective_from_utc <= ?
              AND (effective_to_utc IS NULL OR effective_to_utc > ?)
            """,
            (team_id, eff_str, eff_str),
        ).fetchall()
        team_cur_players = {str(r["player_id"]) for r in team_cur_rows}
        team_cur_cores = {str(r["core_id"]) for r in team_cur_rows}

        best_core: str | None = None
        best_score: tuple[int, int, str] = (-1, -1, "")
        for cid, pset in core_players.items():
            overlap = len(incoming_set & pset)
            if overlap >= 3:
                same_team = 1 if core_team.get(cid) == team_id else 0
                score = (overlap, same_team, core_last_ts.get(cid, ""))
                if score > best_score:
                    best_score = score
                    best_core = cid

        if best_core is not None:
            target_core = best_core
            if next_eff_dt is None:
                self.repo.upsert_competitive_core(target_core, team_id, effective_from_utc)
        else:
            digest = hashlib.sha1(
                f"{team_id}|{'|'.join(sorted(player_ids))}|{eff_str}".encode()
            ).hexdigest()[:8]
            target_core = f"core:{team_id.split(':', 1)[-1]}_{digest}"
            self.repo.upsert_competitive_core(
                target_core,
                team_id,
                effective_from_utc,
                notes=f"Created from {source} at {eff_str}",
            )

        # If exact same team + players + core already active at `eff_str`, check if role upgrades apply
        desired_roles = {pid: (role_overrides or {}).get(pid, "starter") for pid in player_ids}
        cur_roles = {str(r["player_id"]): str(r["role"] or "starter") for r in team_cur_rows}
        if team_cur_players == incoming_set and target_core in team_cur_cores and (
            not role_overrides or all(cur_roles.get(p) == r for p, r in desired_roles.items())
        ):
            if next_eff_dt is None:
                for crow in team_cur_rows:
                    if crow["effective_to_utc"] is not None:
                        self.repo.conn.execute(
                            "UPDATE roster_tenures SET effective_to_utc = NULL WHERE tenure_id = ?",
                            (int(crow["tenure_id"]),),
                        )
            return target_core

        # Supersede any identical-timestamp tenures for this team to avoid zero-length duplicates
        self.repo.conn.execute(
            """
            UPDATE roster_tenures
            SET superseded_at_utc = ?
            WHERE team_id = ?
              AND role IN ('starter', 'igl')
              AND effective_from_utc = ?
              AND superseded_at_utc IS NULL
            """,
            (now_str, team_id, eff_str),
        )
        # Close earlier open/overlapping tenures on this team (and on `target_core` if org changed)
        self.repo.conn.execute(
            """
            UPDATE roster_tenures
            SET effective_to_utc = ?
            WHERE (team_id = ? OR core_id = ?)
              AND role IN ('starter', 'igl')
              AND effective_from_utc < ?
              AND (effective_to_utc IS NULL OR effective_to_utc > ?)
              AND superseded_at_utc IS NULL
            """,
            (eff_str, team_id, target_core, eff_str, eff_str),
        )
        for pid in player_ids:
            role = (role_overrides or {}).get(pid, "starter")
            if role not in ("starter", "igl", "sub", "coach", "standin"):
                role = "starter"
            self.repo.insert_roster_tenure(
                team_id=team_id,
                core_id=target_core,
                player_id=pid,
                role=role,
                effective_from_utc=effective_from_utc,
                effective_to_utc=next_eff_dt,
                published_at_utc=published_at_utc,
                source=source,
                ingested_at_utc=now,
            )
        return target_core


def _merge_player_alias_overrides(conn) -> int:  # noqa: ANN001
    """Merge duplicate players whose handles are mapped in configs/overrides/aliases.yaml."""
    override_path = Path("configs/overrides/aliases.yaml")
    if not override_path.is_file():
        return 0
    raw = yaml.safe_load(override_path.read_text(encoding="utf-8")) or {}
    raw_aliases = raw.get("player_aliases") or {}
    if not isinstance(raw_aliases, dict) or not raw_aliases:
        return 0

    tables_with_pid: list[str] = []
    for tbl_row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        tname = str(tbl_row[0])
        if tname == "players" or tname.startswith("sqlite_"):
            continue
        cols = [str(c["name"]) for c in conn.execute(f"PRAGMA table_info({tname})").fetchall()]
        if "player_id" in cols:
            tables_with_pid.append(tname)

    merged = 0
    for alias_raw, canon_raw in raw_aliases.items():
        alias_key = normalize_entity_key(str(alias_raw))
        canon_key = normalize_entity_key(str(canon_raw))
        if not alias_key or not canon_key or alias_key == canon_key:
            continue
        old_row = conn.execute(
            "SELECT player_id FROM players WHERE player_id = ?", (f"player:{alias_key}",)
        ).fetchone()
        canon_row = conn.execute(
            "SELECT player_id FROM players WHERE player_id = ?", (f"player:{canon_key}",)
        ).fetchone()
        if old_row is None or canon_row is None:
            continue
        old_pid = str(old_row[0])
        canon_pid = str(canon_row[0])
        for tname in tables_with_pid:
            conn.execute(
                f"UPDATE OR IGNORE {tname} SET player_id = ? WHERE player_id = ?",
                (canon_pid, old_pid),
            )
            conn.execute(f"DELETE FROM {tname} WHERE player_id = ?", (old_pid,))
        conn.execute(
            """
            INSERT OR IGNORE INTO player_aliases(player_id, source, alias_handle, normalized_key, steam_id64)
            VALUES (?, 'override', ?, ?, NULL)
            """,
            (canon_pid, str(alias_raw), alias_key),
        )
        conn.execute("DELETE FROM players WHERE player_id = ?", (old_pid,))
        merged += 1
    return merged


def _resolve_false_positive_roster_conflicts(conn) -> int:  # noqa: ANN001
    """Auto-resolve open roster conflicts whose handle lists now resolve to identical players."""
    resolver = EntityResolver(StratcastRepository(conn))

    def _lookup_pid(handle: str) -> str:
        norm = normalize_entity_key(handle)
        canon_h = resolver.player_overrides.get(norm, handle)
        canon_k = normalize_entity_key(canon_h)
        for key in (canon_k, norm):
            row_p = conn.execute(
                "SELECT player_id FROM player_aliases WHERE normalized_key = ? LIMIT 1",
                (key,),
            ).fetchone()
            if row_p is not None:
                return str(row_p["player_id"])
        return canon_k or norm

    open_rows = conn.execute(
        "SELECT conflict_id, value_a_json, value_b_json FROM data_conflicts WHERE status = 'open' AND domain = 'roster'"
    ).fetchall()
    resolved = 0
    now_str = format_utc(utc_now())
    for row in open_rows:
        try:
            list_a = json.loads(str(row["value_a_json"] or "[]"))
            list_b = json.loads(str(row["value_b_json"] or "[]"))
        except Exception:
            continue
        set_a = {_lookup_pid(str(h)) for h in list_a if str(h).strip()}
        set_b = {_lookup_pid(str(h)) for h in list_b if str(h).strip()}
        if set_a and set_a == set_b:
            conn.execute(
                """
                UPDATE data_conflicts
                SET status = 'resolved', resolved_at_utc = ?, resolution_note = ?
                WHERE conflict_id = ?
                """,
                (now_str, "auto_resolved:canonical_player_aliases_match", str(row["conflict_id"])),
            )
            resolved += 1
    return resolved


def reconcile_all_roster_tenures(db: Database) -> dict[str, int]:
    """
    Repair overlapping `effective_to_utc IS NULL` roster tenures per team chronologically,
    preserving full historical versions while ensuring each active team has <= 5 open starters.
    """
    closed_count = 0
    deduped_count = 0
    now_str = format_utc(utc_now())
    with db.connect() as conn:
        merged_players = _merge_player_alias_overrides(conn)
        team_ids = [
            str(r[0])
            for r in conn.execute(
                "SELECT DISTINCT team_id FROM roster_tenures WHERE superseded_at_utc IS NULL"
            ).fetchall()
        ]
        for tid in team_ids:
            rows = conn.execute(
                """
                SELECT tenure_id, core_id, player_id, role, effective_from_utc, effective_to_utc, source
                FROM roster_tenures
                WHERE team_id = ? AND superseded_at_utc IS NULL AND role IN ('starter', 'igl')
                ORDER BY effective_from_utc ASC, tenure_id ASC
                """,
                (tid,),
            ).fetchall()
            if not rows:
                continue
            # Group by effective_from_utc batch
            by_ts: dict[str, list[dict[str, object]]] = {}
            for r in rows:
                by_ts.setdefault(str(r["effective_from_utc"]), []).append(dict(r))
            ordered_ts = sorted(by_ts.keys())

            # Collapse duplicate player rows within same timestamp (keep latest tenure_id)
            cleaned_batches: list[tuple[str, list[dict[str, object]]]] = []
            for ts in ordered_ts:
                batch = by_ts[ts]
                seen_p: dict[str, dict[str, object]] = {}
                for row in batch:
                    pid = str(row["player_id"])
                    if pid in seen_p:
                        conn.execute(
                            "UPDATE roster_tenures SET superseded_at_utc = ? WHERE tenure_id = ?",
                            (now_str, int(str(seen_p[pid]["tenure_id"]))),
                        )
                        deduped_count += 1
                    seen_p[pid] = row
                # If a single timestamp accumulated >5 starters from conflicting imports, keep last 5
                kept = list(seen_p.values())
                if len(kept) > 5:
                    for extra in kept[:-5]:
                        conn.execute(
                            "UPDATE roster_tenures SET superseded_at_utc = ? WHERE tenure_id = ?",
                            (now_str, int(str(extra["tenure_id"]))),
                        )
                        deduped_count += 1
                    kept = kept[-5:]
                cleaned_batches.append((ts, kept))

            # Set non-final batches' effective_to_utc to the next batch's effective_from_utc,
            # and reopen final batch if all later batches were superseded for an active team.
            tp_status_row = conn.execute(
                "SELECT status FROM team_profiles WHERE team_id = ?", (tid,)
            ).fetchone()
            is_disbanded = tp_status_row is not None and str(tp_status_row[0]) == "disbanded"
            for idx, (_ts, batch) in enumerate(cleaned_batches):
                next_ts = cleaned_batches[idx + 1][0] if idx + 1 < len(cleaned_batches) else None
                for row in batch:
                    cur_to = row["effective_to_utc"]
                    if next_ts is not None and (
                        cur_to is None
                        or str(cur_to) > next_ts
                        or str(cur_to) < str(row["effective_from_utc"])
                    ):
                        conn.execute(
                            "UPDATE roster_tenures SET effective_to_utc = ? WHERE tenure_id = ?",
                            (next_ts, int(str(row["tenure_id"]))),
                        )
                        closed_count += 1
                    elif next_ts is None and not is_disbanded and cur_to is not None:
                        conn.execute(
                            "UPDATE roster_tenures SET effective_to_utc = NULL WHERE tenure_id = ?",
                            (int(str(row["tenure_id"])),),
                        )
                        closed_count += 1

            # Ensure same player is not open twice across staggered sources (e.g., older `igl` + newer `starter`)
            open_rows = conn.execute(
                """
                SELECT tenure_id, player_id, role, effective_from_utc, source
                FROM roster_tenures
                WHERE team_id = ? AND superseded_at_utc IS NULL AND effective_to_utc IS NULL
                  AND role IN ('starter', 'igl')
                ORDER BY effective_from_utc DESC, tenure_id DESC
                """,
                (tid,),
            ).fetchall()
            seen_open_pids: dict[str, dict[str, object]] = {}
            open_igls = {str(r["player_id"]) for r in open_rows if str(r["role"]) == "igl"}
            for orow in open_rows:
                pid = str(orow["player_id"])
                oid = int(str(orow["tenure_id"]))
                if pid not in seen_open_pids:
                    seen_open_pids[pid] = dict(orow)
                    # Preserve IGL badge if an older open duplicate carried `igl` and newest row only has `starter`
                    if str(orow["role"]) == "starter" and pid in open_igls:
                        conn.execute(
                            "UPDATE roster_tenures SET role = 'igl' WHERE tenure_id = ?",
                            (oid,),
                        )
                else:
                    newer = seen_open_pids[pid]
                    if str(orow["source"]) == "liquipedia_api":
                        conn.execute(
                            "UPDATE roster_tenures SET superseded_at_utc = ? WHERE tenure_id = ?",
                            (now_str, oid),
                        )
                        deduped_count += 1
                    else:
                        conn.execute(
                            "UPDATE roster_tenures SET effective_to_utc = ? WHERE tenure_id = ?",
                            (str(newer["effective_from_utc"]), oid),
                        )
                        closed_count += 1

            # Keep at most 1 open coach and deduplicate repeated open standin/sub rows per player
            coach_rows = conn.execute(
                """
                SELECT tenure_id, player_id, effective_from_utc, source
                FROM roster_tenures
                WHERE team_id = ? AND superseded_at_utc IS NULL AND effective_to_utc IS NULL AND role = 'coach'
                ORDER BY CASE source WHEN 'liquipedia_team_page' THEN 0 WHEN 'liquipedia_api' THEN 1 ELSE 2 END,
                         effective_from_utc DESC, tenure_id DESC
                """,
                (tid,),
            ).fetchall()
            if len(coach_rows) > 1:
                for extra_c in coach_rows[1:]:
                    conn.execute(
                        "UPDATE roster_tenures SET superseded_at_utc = ? WHERE tenure_id = ?",
                        (now_str, int(str(extra_c["tenure_id"]))),
                    )
                    deduped_count += 1

            for sub_role in ("standin", "sub"):
                sub_rows = conn.execute(
                    """
                    SELECT tenure_id, player_id
                    FROM roster_tenures
                    WHERE team_id = ? AND superseded_at_utc IS NULL AND effective_to_utc IS NULL AND role = ?
                    ORDER BY effective_from_utc DESC, tenure_id DESC
                    """,
                    (tid, sub_role),
                ).fetchall()
                seen_sub_p: set[str] = set()
                for srow in sub_rows:
                    spid = str(srow["player_id"])
                    if spid in seen_sub_p:
                        conn.execute(
                            "UPDATE roster_tenures SET superseded_at_utc = ? WHERE tenure_id = ?",
                            (now_str, int(str(srow["tenure_id"]))),
                        )
                        deduped_count += 1
                    else:
                        seen_sub_p.add(spid)
        resolved_conflicts = _resolve_false_positive_roster_conflicts(conn)
    return {
        "teams_checked": len(team_ids),
        "tenures_closed": closed_count,
        "tenures_deduped": deduped_count,
        "players_merged": merged_players,
        "conflicts_resolved": resolved_conflicts,
    }
