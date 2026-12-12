---
name: stratcast-data-updater
description: Official Stratcast Live Intelligence & CS2 Competitive Database Update Skill for AI Agents. Supports audited, schema-validated, dry-run and rollback-safe updates across events, live results, teams, rosters, players, verified player stats, maps, VRS rankings, and intel timeline.
---

# Stratcast Data Updater Skill (`stratcast-data-updater`)

You are responsible for keeping **Stratcast's CS2 competitive intelligence database** accurate, verifiable, bitemporal, and conflict-audited.

## Hard Safety Rules (Non-Negotiable)

1. **NEVER run raw SQL (`INSERT` / `UPDATE` / `DELETE`) against `data/stratcast.db`.** Always use `stratcast sync ...`, `stratcast data import/apply`, or `POST /api/v1/data/batches/import`.
2. **NEVER fabricate quantitative player statistics (`rating`, `adr`, `kast`, `kd_ratio`), match scores, map vetos, or transfer announcements.** If a field cannot be verified from a public source, leave it `null`.
3. **NEVER merge incompatible Rating methodologies.** Always specify explicit `rating_version` (e.g., `hltv_2.1`, `cs2_api_v1`, `grid_official`) in `upsert_player_stats`.
4. **NEVER write unconfirmed transfer rumors directly into active rosters.** Log unconfirmed rumors via `upsert_intel_event` with `"verification_status": "unconfirmed"`.
5. **NEVER overwrite pre-match prediction snapshots** or trigger automatic full model retraining during a data update.
6. **Every operation MUST carry `attribution`**: `source_name`, `source_url`, `published_at_utc` (ISO-8601 UTC), `effective_from_utc`, and `confidence` (`0.0–1.0`).

---

## Standard Workflows

### 1. Audit Current Data Coverage & Staleness
```bash
stratcast data status --json
stratcast data verify --stale-days 14 --json
stratcast data conflicts --json
stratcast data sources --json
```

### 2. Run Automated Multi-Source Sync
```bash
stratcast sync all --json
stratcast sync live --json          # Active matches & recent confirmed results
stratcast sync results --json       # Alias for live & confirmed results
stratcast sync events --json        # Tournaments & schedules
stratcast sync teams --json         # Team profiles & active rosters
stratcast sync teams --id team:vitality --json   # Single team on-demand
stratcast sync players --id player:zywoo --json  # Single player on-demand
stratcast sync rosters --json       # Top VRS active rosters
stratcast sync maps --json          # Active Duty map pool & Valve rules check
stratcast sync rankings --json      # Valve VRS official standings
```

### 3. Submit Structured Agent Update Batch (Schema-Validated + Rollback-Safe)
- Schema: `configs/schemas/agent_data_update.schema.json`
- Example template: `configs/templates/agent_data_update_example.json`
- Supported operations (`op`):
  - `upsert_team`, `rename_team`, `set_org_status`
  - `update_roster`, `record_transfer`, `upsert_event_roster`, `update_player_roles`, `record_roster_change`
  - `rename_player`, `upsert_player_stats`
  - `upsert_tournament`, `upsert_match`
  - `update_map_pool`, `upsert_vrs_entry`
  - `upsert_intel_event`

**Required 3-Step Apply Sequence:**
```bash
# Step 1: Dry-run validation, entity matching & conflict preview
stratcast data import --file update.json --dry-run --json

# Step 2: Inspect `requires_review`, `conflict_count`, `changes`; then apply
stratcast data apply --batch-id <BATCH_ID> --json

# Step 3: Post-apply verification (or rollback if unexpected)
stratcast data verify --json
# Rollback if needed:
stratcast data rollback --batch-id <BATCH_ID> --json
```

CSV and Parquet tabular files containing match rows (`series_id, stage_id, team1, team2, ...`) or VRS rows (`team_name, rank_pos, vrs_points, ...`) are also supported by `stratcast data import --file <path> --dry-run`.

---

## Common User Requests → Exact Action Playbook

| User Request | Action |
| :--- | :--- |
| "补齐今天的比赛结果" | Run `stratcast sync live --json`; if a match isn't on Liquipedia yet, build an `upsert_match` batch with map scores and official source URL, dry-run, then apply. |
| "更新当前所有职业战队名称与阵容" | Run `stratcast sync rosters --json`; review `data conflicts`; submit `rename_team` / `update_roster` for newly announced changes. |
| "更新某个 Major 参赛阵容与赛程" | Run `stratcast sync events --id <tournament_id> --json`; for stand-ins/locked Major lineups use `upsert_event_roster` (isolates event roster from permanent club roster). |
| "更新选手多维角色或记录换人事件" | Submit `update_player_roles` (11-dim continuous role vector, map/side optional) or `record_roster_change` (12 event types) — automatically logs PIT history and invalidates roster/H2H/prediction caches without overwriting historical snapshots. |
| "核查排名前 50 战队数据 / 找出过期资料" | Run `stratcast data verify --stale-days 14 --json` and refresh stale teams via `stratcast sync teams --id <team_id>`. |
| "更新地图池" | Submit `update_map_pool` with official Valve announcement URL; Stratcast automatically preserves historical map pool eras and invalidates prediction/BP caches. |
| "补充选手 Rating/ADR/KAST" | Submit `upsert_player_stats` with verifiable public stats URL and explicit `rating_version`. |
