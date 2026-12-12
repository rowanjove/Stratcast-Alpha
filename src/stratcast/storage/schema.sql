-- Stratcast SQLite 3 STRICT Bitemporal Schema (16 core tables)

-- 1. 战队规范实体表
CREATE TABLE IF NOT EXISTS teams (
    team_id          TEXT PRIMARY KEY,
    canonical_name   TEXT NOT NULL,
    region           TEXT NOT NULL CHECK (region IN ('Europe', 'Americas', 'Asia', 'Unknown')),
    country_code     TEXT,
    created_at_utc   TEXT NOT NULL,
    updated_at_utc   TEXT NOT NULL
) STRICT;

-- 2. 战队多源别名映射表
CREATE TABLE IF NOT EXISTS team_aliases (
    alias_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    team_id          TEXT NOT NULL REFERENCES teams(team_id) ON DELETE CASCADE,
    source           TEXT NOT NULL,
    alias_name       TEXT NOT NULL,
    normalized_key   TEXT NOT NULL,
    external_id      TEXT,
    valid_from_utc   TEXT,
    valid_to_utc     TEXT,
    UNIQUE(source, normalized_key)
) STRICT;

-- 3. 选手规范实体表
CREATE TABLE IF NOT EXISTS players (
    player_id        TEXT PRIMARY KEY,
    canonical_handle TEXT NOT NULL,
    real_name        TEXT,
    country_code     TEXT,
    primary_role     TEXT CHECK (primary_role IN ('igl', 'awp', 'rifler', 'coach', 'unknown')) DEFAULT 'unknown',
    created_at_utc   TEXT NOT NULL
) STRICT;

-- 4. 选手别名与外部ID表
CREATE TABLE IF NOT EXISTS player_aliases (
    alias_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    player_id        TEXT NOT NULL REFERENCES players(player_id) ON DELETE CASCADE,
    source           TEXT NOT NULL,
    alias_handle     TEXT NOT NULL,
    normalized_key   TEXT NOT NULL,
    steam_id64       TEXT,
    UNIQUE(source, normalized_key)
) STRICT;

-- 5. 竞技核心阵容表
CREATE TABLE IF NOT EXISTS competitive_cores (
    core_id          TEXT PRIMARY KEY,
    current_team_id  TEXT REFERENCES teams(team_id),
    origin_date_utc  TEXT NOT NULL,
    notes            TEXT
) STRICT;

-- 6. 阵容归属双时态任期表
CREATE TABLE IF NOT EXISTS roster_tenures (
    tenure_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    team_id            TEXT NOT NULL REFERENCES teams(team_id),
    core_id            TEXT NOT NULL REFERENCES competitive_cores(core_id),
    player_id          TEXT NOT NULL REFERENCES players(player_id),
    role               TEXT NOT NULL CHECK (role IN ('starter', 'sub', 'coach', 'igl', 'standin')),
    effective_from_utc TEXT NOT NULL,
    effective_to_utc   TEXT,
    published_at_utc   TEXT NOT NULL,
    ingested_at_utc    TEXT NOT NULL,
    superseded_at_utc  TEXT,
    source             TEXT NOT NULL
) STRICT;

-- 7. 赛事主表
CREATE TABLE IF NOT EXISTS tournaments (
    tournament_id       TEXT PRIMARY KEY,
    name                TEXT NOT NULL,
    series_family       TEXT NOT NULL,
    tier                TEXT NOT NULL CHECK (tier IN ('S', 'A', 'B', 'C', 'Q')),
    environment         TEXT NOT NULL CHECK (environment IN ('LAN', 'Online', 'Hybrid')),
    prize_pool_usd      INTEGER,
    rule_preset_id      TEXT NOT NULL,
    rule_overrides_json TEXT,
    start_date_utc      TEXT NOT NULL,
    end_date_utc        TEXT,
    source_url          TEXT
) STRICT;

-- 8. 赛事阶段表
CREATE TABLE IF NOT EXISTS tournament_stages (
    stage_id         TEXT PRIMARY KEY,
    tournament_id    TEXT NOT NULL REFERENCES tournaments(tournament_id) ON DELETE CASCADE,
    stage_order      INTEGER NOT NULL,
    stage_name       TEXT NOT NULL,
    stage_type       TEXT NOT NULL CHECK (stage_type IN ('swiss', 'single_elim', 'double_elim', 'gsl', 'round_robin')),
    team_count       INTEGER NOT NULL,
    seeds_json       TEXT NOT NULL,
    status           TEXT NOT NULL CHECK (status IN ('upcoming', 'ongoing', 'completed'))
) STRICT;

-- 9. 系列赛对阵主表
CREATE TABLE IF NOT EXISTS series (
    series_id         TEXT PRIMARY KEY,
    stage_id          TEXT NOT NULL REFERENCES tournament_stages(stage_id) ON DELETE CASCADE,
    round_label       TEXT NOT NULL,
    best_of           INTEGER NOT NULL CHECK (best_of IN (1, 3, 5)),
    team1_id          TEXT REFERENCES teams(team_id),
    team2_id          TEXT REFERENCES teams(team_id),
    core1_id          TEXT REFERENCES competitive_cores(core_id),
    core2_id          TEXT REFERENCES competitive_cores(core_id),
    lineup1_json      TEXT,
    lineup2_json      TEXT,
    team1_score       INTEGER NOT NULL DEFAULT 0,
    team2_score       INTEGER NOT NULL DEFAULT 0,
    winner_team_id    TEXT REFERENCES teams(team_id),
    status            TEXT NOT NULL CHECK (status IN ('scheduled', 'ongoing', 'finished', 'forfeit', 'cancelled')),
    is_forfeit        INTEGER NOT NULL DEFAULT 0 CHECK (is_forfeit IN (0, 1)),
    lan_flag          INTEGER NOT NULL DEFAULT 1 CHECK (lan_flag IN (0, 1)),
    era_id            TEXT REFERENCES map_pool_eras(era_id),
    higher_seed_slot  INTEGER CHECK (higher_seed_slot IS NULL OR higher_seed_slot IN (1, 2)),
    scheduled_at_utc  TEXT NOT NULL,
    actual_end_utc    TEXT,
    published_at_utc  TEXT NOT NULL,
    schedule_published_at_utc TEXT,
    lineup_published_at_utc   TEXT,
    result_published_at_utc   TEXT,
    ingested_at_utc   TEXT NOT NULL,
    superseded_at_utc TEXT,
    conflict_flagged  INTEGER NOT NULL DEFAULT 0 CHECK (conflict_flagged IN (0, 1)),
    source            TEXT NOT NULL
) STRICT;

-- 10. 单张地图结果与半场 CT/T 回合表
CREATE TABLE IF NOT EXISTS maps (
    map_row_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    series_id          TEXT NOT NULL REFERENCES series(series_id) ON DELETE CASCADE,
    map_number         INTEGER NOT NULL CHECK (map_number BETWEEN 1 AND 5),
    map_name           TEXT NOT NULL,
    picked_by_slot     INTEGER CHECK (picked_by_slot IS NULL OR picked_by_slot IN (0, 1, 2)),
    team1_start_side   TEXT CHECK (team1_start_side IS NULL OR team1_start_side IN ('CT', 'T')),
    team1_ct_rounds    INTEGER,
    team1_t_rounds     INTEGER,
    team2_ct_rounds    INTEGER,
    team2_t_rounds     INTEGER,
    team1_total_rounds INTEGER NOT NULL,
    team2_total_rounds INTEGER NOT NULL,
    overtime_count     INTEGER NOT NULL DEFAULT 0,
    winner_slot        INTEGER CHECK (winner_slot IS NULL OR winner_slot IN (1, 2)),
    -- Map rows historically inherited the series publication timestamp.  These
    -- nullable columns keep old imports valid while allowing a map-only
    -- correction to carry its own bitemporal boundary.
    published_at_utc   TEXT,
    ingested_at_utc    TEXT,
    superseded_at_utc  TEXT,
    UNIQUE(series_id, map_number)
) STRICT;

-- Immutable pre-update snapshots for the two result-bearing tables.  The
-- current tables remain the compatibility surface for existing SQL writers;
-- repository PIT reads union them with these append-only snapshots.
CREATE TABLE IF NOT EXISTS series_history (
    history_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    series_id          TEXT NOT NULL,
    stage_id           TEXT NOT NULL,
    round_label        TEXT NOT NULL,
    best_of            INTEGER NOT NULL,
    team1_id           TEXT,
    team2_id           TEXT,
    core1_id           TEXT,
    core2_id           TEXT,
    lineup1_json       TEXT,
    lineup2_json       TEXT,
    team1_score        INTEGER NOT NULL,
    team2_score        INTEGER NOT NULL,
    winner_team_id     TEXT,
    status             TEXT NOT NULL,
    is_forfeit         INTEGER NOT NULL,
    lan_flag           INTEGER NOT NULL,
    era_id             TEXT,
    higher_seed_slot   INTEGER,
    scheduled_at_utc   TEXT NOT NULL,
    actual_end_utc     TEXT,
    published_at_utc   TEXT NOT NULL,
    schedule_published_at_utc TEXT,
    lineup_published_at_utc   TEXT,
    result_published_at_utc   TEXT,
    ingested_at_utc    TEXT NOT NULL,
    superseded_at_utc  TEXT,
    conflict_flagged   INTEGER NOT NULL,
    source             TEXT NOT NULL,
    revision_key       TEXT NOT NULL,
    captured_at_utc    TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS maps_history (
    history_id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    series_id                     TEXT NOT NULL,
    series_published_at_utc       TEXT NOT NULL,
    map_number                    INTEGER NOT NULL,
    map_name                      TEXT NOT NULL,
    picked_by_slot                INTEGER,
    team1_start_side              TEXT,
    team1_ct_rounds               INTEGER,
    team1_t_rounds                INTEGER,
    team2_ct_rounds               INTEGER,
    team2_t_rounds                INTEGER,
    team1_total_rounds            INTEGER NOT NULL,
    team2_total_rounds            INTEGER NOT NULL,
    overtime_count                INTEGER NOT NULL,
    winner_slot                   INTEGER,
    published_at_utc              TEXT NOT NULL,
    ingested_at_utc               TEXT,
    superseded_at_utc             TEXT,
    revision_key                  TEXT NOT NULL,
    captured_at_utc               TEXT NOT NULL
) STRICT;

CREATE INDEX IF NOT EXISTS idx_series_history_pit
    ON series_history(series_id, published_at_utc, superseded_at_utc);
CREATE INDEX IF NOT EXISTS idx_maps_history_pit
    ON maps_history(series_id, series_published_at_utc, published_at_utc, superseded_at_utc);

-- Monotonic cache/revision marker and effective-time metadata for the current
-- compatibility rows.  The latter is needed when a rollback writes an older
-- published_at_utc back into the current row: that write becomes visible only
-- at the rollback transaction time, not retroactively.
CREATE TABLE IF NOT EXISTS data_revision_clock (
    singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
    revision     INTEGER NOT NULL
) STRICT;
INSERT OR IGNORE INTO data_revision_clock(singleton_id, revision) VALUES (1, 0);

CREATE TABLE IF NOT EXISTS series_version_state (
    series_id                   TEXT PRIMARY KEY,
    effective_from_utc          TEXT NOT NULL,
    revision_key                TEXT NOT NULL,
    schedule_effective_from_utc TEXT,
    schedule_revision_key       TEXT,
    lineup_effective_from_utc   TEXT,
    lineup_revision_key         TEXT,
    result_effective_from_utc   TEXT,
    result_revision_key         TEXT
) STRICT;

CREATE TABLE IF NOT EXISTS maps_version_state (
    series_id        TEXT NOT NULL,
    map_number       INTEGER NOT NULL,
    effective_from_utc TEXT NOT NULL,
    revision_key     TEXT NOT NULL,
    PRIMARY KEY(series_id, map_number)
) STRICT;

CREATE TABLE IF NOT EXISTS roster_tenures_history (
    history_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    tenure_id          INTEGER NOT NULL,
    team_id            TEXT NOT NULL,
    core_id            TEXT NOT NULL,
    player_id          TEXT NOT NULL,
    role               TEXT NOT NULL,
    effective_from_utc TEXT NOT NULL,
    effective_to_utc   TEXT,
    published_at_utc   TEXT NOT NULL,
    ingested_at_utc    TEXT NOT NULL,
    superseded_at_utc  TEXT,
    source             TEXT NOT NULL,
    revision_key       TEXT NOT NULL,
    captured_at_utc    TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS roster_version_state (
    tenure_id          INTEGER PRIMARY KEY,
    effective_from_utc TEXT NOT NULL,
    revision_key       TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS event_rosters_history (
    history_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    event_roster_id    INTEGER NOT NULL,
    tournament_id      TEXT NOT NULL,
    stage_id           TEXT NOT NULL,
    team_id            TEXT NOT NULL,
    core_id            TEXT,
    starter_ids_json   TEXT NOT NULL,
    coach_id           TEXT,
    sub_ids_json       TEXT,
    source             TEXT NOT NULL,
    published_at_utc   TEXT NOT NULL,
    verified_at_utc    TEXT NOT NULL,
    ingested_at_utc    TEXT,
    superseded_at_utc  TEXT,
    revision_key       TEXT NOT NULL,
    captured_at_utc    TEXT NOT NULL
) STRICT;

CREATE TABLE IF NOT EXISTS event_rosters_version_state (
    event_roster_id    INTEGER PRIMARY KEY,
    effective_from_utc TEXT NOT NULL,
    revision_key       TEXT NOT NULL
) STRICT;

CREATE INDEX IF NOT EXISTS idx_roster_history_pit
    ON roster_tenures_history(tenure_id, published_at_utc, superseded_at_utc);
CREATE INDEX IF NOT EXISTS idx_event_rosters_history_pit
    ON event_rosters_history(event_roster_id, tournament_id, team_id, published_at_utc, superseded_at_utc);

-- 11. 地图 BP 序列记录表
CREATE TABLE IF NOT EXISTS map_vetos (
    veto_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    series_id        TEXT NOT NULL REFERENCES series(series_id) ON DELETE CASCADE,
    step_order       INTEGER NOT NULL,
    acting_slot      INTEGER NOT NULL CHECK (acting_slot IN (1, 2)),
    action_type      TEXT NOT NULL CHECK (action_type IN ('ban', 'pick', 'decider', 'side_pick')),
    map_name         TEXT NOT NULL,
    side_choice      TEXT CHECK (side_choice IS NULL OR side_choice IN ('CT', 'T')),
    UNIQUE(series_id, step_order)
) STRICT;

-- 12. 服役地图池历史时代配置表
CREATE TABLE IF NOT EXISTS map_pool_eras (
    era_id             TEXT PRIMARY KEY,
    effective_from_utc TEXT NOT NULL,
    effective_to_utc   TEXT,
    active_maps_json   TEXT NOT NULL,
    notes              TEXT
) STRICT;

-- 13. Valve VRS 官方历史排名双时态快照表
CREATE TABLE IF NOT EXISTS vrs_snapshots (
    vrs_row_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    snapshot_date       TEXT NOT NULL,
    scope               TEXT NOT NULL CHECK (scope IN ('global', 'europe', 'americas', 'asia')),
    list_type           TEXT NOT NULL CHECK (list_type IN ('invitation', 'live')),
    team_id             TEXT NOT NULL REFERENCES teams(team_id),
    core_id             TEXT REFERENCES competitive_cores(core_id),
    rank_pos            INTEGER NOT NULL,
    vrs_points          INTEGER NOT NULL,
    bounty_offered      REAL,
    bounty_collected    REAL,
    opponent_network    REAL,
    lan_wins            REAL,
    roster_handles_json TEXT NOT NULL,
    published_at_utc    TEXT NOT NULL,
    ingested_at_utc     TEXT NOT NULL,
    superseded_at_utc   TEXT,
    UNIQUE(snapshot_date, scope, list_type, team_id, published_at_utc)
) STRICT;

-- 14. 不可变预测与回测快照表
CREATE TABLE IF NOT EXISTS prediction_snapshots (
    pred_id          TEXT PRIMARY KEY,
    target_type      TEXT NOT NULL CHECK (target_type IN ('series', 'stage', 'tournament', 'pickem')),
    target_id        TEXT NOT NULL,
    model_id         TEXT NOT NULL,
    model_version    TEXT NOT NULL,
    as_of_utc        TEXT NOT NULL,
    is_backtest      INTEGER NOT NULL CHECK (is_backtest IN (0, 1)),
    payload_json     TEXT NOT NULL,
    created_at_utc   TEXT NOT NULL
) STRICT;

-- 15. 可选突发事件与情景人工/LLM审计调整表
CREATE TABLE IF NOT EXISTS intel_adjustments (
    adj_id             TEXT PRIMARY KEY,
    series_id          TEXT REFERENCES series(series_id),
    tournament_id      TEXT REFERENCES tournaments(tournament_id),
    team_id            TEXT NOT NULL REFERENCES teams(team_id),
    event_type         TEXT NOT NULL CHECK (event_type IN ('standin', 'illness', 'visa', 'coach_absent', 'fatigue', 'patch_shift', 'other')),
    source_url         TEXT,
    reliability        REAL NOT NULL CHECK (reliability BETWEEN 0.0 AND 1.0),
    logit_delta        REAL NOT NULL,
    reason             TEXT NOT NULL,
    effective_from_utc TEXT NOT NULL,
    effective_to_utc   TEXT,
    published_at_utc   TEXT NOT NULL,
    created_by         TEXT NOT NULL
) STRICT;

-- 16. 数据同步运行与增量游标记录表
CREATE TABLE IF NOT EXISTS ingest_runs (
    run_id           TEXT PRIMARY KEY,
    source           TEXT NOT NULL,
    started_at_utc   TEXT NOT NULL,
    finished_at_utc  TEXT,
    status           TEXT NOT NULL CHECK (status IN ('running', 'success', 'partial', 'failed')),
    cursor_json      TEXT,
    records_upserted INTEGER NOT NULL DEFAULT 0,
    conflicts_found  INTEGER NOT NULL DEFAULT 0,
    error_message    TEXT
) STRICT;

-- 关键 Point-in-Time 复合索引
CREATE INDEX IF NOT EXISTS idx_series_stage ON series(stage_id, scheduled_at_utc);
CREATE INDEX IF NOT EXISTS idx_series_history_stage ON series_history(stage_id, published_at_utc);
CREATE INDEX IF NOT EXISTS idx_series_pit ON series(published_at_utc, scheduled_at_utc, superseded_at_utc);
CREATE INDEX IF NOT EXISTS idx_series_teams ON series(team1_id, team2_id, scheduled_at_utc);
CREATE INDEX IF NOT EXISTS idx_vrs_pit ON vrs_snapshots(scope, published_at_utc, team_id);
CREATE INDEX IF NOT EXISTS idx_roster_pit ON roster_tenures(team_id, published_at_utc, effective_from_utc);
CREATE INDEX IF NOT EXISTS idx_maps_series ON maps(series_id, map_name);

-- ---------------------------------------------------------------------------
-- Phase 2 Additive Knowledge Base, Asset, Bracket & Pick'Em Workspace Tables
-- ---------------------------------------------------------------------------

-- 17. 战队扩展资料表
CREATE TABLE IF NOT EXISTS team_profiles (
    team_id          TEXT PRIMARY KEY REFERENCES teams(team_id) ON DELETE CASCADE,
    club_name        TEXT,
    founded_year     INTEGER,
    website_url      TEXT,
    social_links_json TEXT,
    status           TEXT NOT NULL DEFAULT 'unknown' CHECK (status IN ('active', 'inactive', 'disbanded', 'unknown')),
    metadata_source  TEXT,
    updated_at_utc   TEXT NOT NULL
) STRICT;

-- 18. 选手扩展资料表
CREATE TABLE IF NOT EXISTS player_profiles (
    player_id        TEXT PRIMARY KEY REFERENCES players(player_id) ON DELETE CASCADE,
    birth_date       TEXT,
    active_status    TEXT NOT NULL DEFAULT 'unknown' CHECK (active_status IN ('active', 'inactive', 'retired', 'unknown')),
    metadata_source  TEXT,
    updated_at_utc   TEXT NOT NULL
) STRICT;

-- 19. 地图知识库目录表
CREATE TABLE IF NOT EXISTS map_catalog (
    map_id             TEXT PRIMARY KEY,
    canonical_name     TEXT NOT NULL UNIQUE,
    category           TEXT NOT NULL CHECK (category IN ('active_duty', 'reserve_historical', 'official_non_competitive', 'other')),
    game_versions_json TEXT NOT NULL,
    pool_history_json  TEXT NOT NULL,
    callouts_json      TEXT NOT NULL,
    radar_spec_json    TEXT NOT NULL,
    summary            TEXT NOT NULL,
    updated_at_utc     TEXT NOT NULL
) STRICT;

-- 20. 统一媒体与图片资源登记缓存表
CREATE TABLE IF NOT EXISTS media_assets (
    asset_id         TEXT PRIMARY KEY,
    entity_type      TEXT NOT NULL CHECK (entity_type IN ('team', 'team_historical', 'player', 'country', 'event', 'map_cover', 'map_radar')),
    entity_id        TEXT NOT NULL,
    variant          TEXT NOT NULL DEFAULT 'default',
    valid_from_utc   TEXT,
    valid_to_utc     TEXT,
    source_name      TEXT NOT NULL,
    source_url       TEXT,
    license_info     TEXT NOT NULL,
    mime_type        TEXT NOT NULL,
    local_path       TEXT,
    sha256           TEXT,
    width            INTEGER,
    height           INTEGER,
    fetched_at_utc   TEXT NOT NULL,
    last_checked_utc TEXT NOT NULL,
    status           TEXT NOT NULL CHECK (status IN ('cached', 'generated_svg', 'missing', 'failed')),
    UNIQUE(entity_type, entity_id, variant, valid_from_utc)
) STRICT;

-- 21. Pick'Em 个人作业与提交快照表
CREATE TABLE IF NOT EXISTS pickem_sheets (
    sheet_id              TEXT PRIMARY KEY,
    name                  TEXT NOT NULL,
    tournament_id         TEXT NOT NULL REFERENCES tournaments(tournament_id) ON DELETE CASCADE,
    stage_id              TEXT NOT NULL REFERENCES tournament_stages(stage_id) ON DELETE CASCADE,
    rule_id               TEXT NOT NULL,
    model_id              TEXT NOT NULL,
    model_version         TEXT NOT NULL,
    as_of_utc             TEXT NOT NULL,
    picks_json            TEXT NOT NULL,
    locked_json           TEXT NOT NULL,
    is_submitted_snapshot INTEGER NOT NULL DEFAULT 0 CHECK (is_submitted_snapshot IN (0, 1)),
    pre_event_eval_json   TEXT,
    created_at_utc        TEXT NOT NULL,
    updated_at_utc        TEXT NOT NULL
) STRICT;

-- 22. 可视化赛程推演方案表
CREATE TABLE IF NOT EXISTS bracket_scenarios (
    scenario_id      TEXT PRIMARY KEY,
    name             TEXT NOT NULL,
    tournament_id    TEXT NOT NULL REFERENCES tournaments(tournament_id) ON DELETE CASCADE,
    stage_id         TEXT NOT NULL REFERENCES tournament_stages(stage_id) ON DELETE CASCADE,
    model_id         TEXT NOT NULL,
    mode             TEXT NOT NULL CHECK (mode IN ('standard', 'counterfactual')),
    picks_json       TEXT NOT NULL,
    created_at_utc   TEXT NOT NULL,
    updated_at_utc   TEXT NOT NULL
) STRICT;

-- 23. 用户收藏实体表
CREATE TABLE IF NOT EXISTS user_favorites (
    entity_type      TEXT NOT NULL CHECK (entity_type IN ('team', 'player', 'map', 'event')),
    entity_id        TEXT NOT NULL,
    created_at_utc   TEXT NOT NULL,
    PRIMARY KEY(entity_type, entity_id)
) STRICT;

-- 24. SQLite FTS5 轻量全局实体索引表
CREATE VIRTUAL TABLE IF NOT EXISTS entity_search_fts USING fts5(
    entity_type UNINDEXED,
    entity_id UNINDEXED,
    title,
    aliases,
    subtitle,
    tokenize='unicode61'
);

CREATE INDEX IF NOT EXISTS idx_media_assets_entity ON media_assets(entity_type, entity_id);
CREATE INDEX IF NOT EXISTS idx_pickem_sheets_stage ON pickem_sheets(tournament_id, stage_id);
CREATE INDEX IF NOT EXISTS idx_bracket_scenarios_stage ON bracket_scenarios(tournament_id, stage_id);
CREATE INDEX IF NOT EXISTS idx_roster_player ON roster_tenures(player_id, effective_from_utc);

-- ---------------------------------------------------------------------------
-- Phase 3 Upgrade: Identity History, Event Rosters, Freshness, Agent Batches,
-- Custom Tournament Sandbox & Model Lifecycle Registry
-- ---------------------------------------------------------------------------

-- 25. 战队历史名称与组织演变记录表
CREATE TABLE IF NOT EXISTS team_name_history (
    history_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    team_id          TEXT NOT NULL REFERENCES teams(team_id) ON DELETE CASCADE,
    name             TEXT NOT NULL,
    valid_from_utc   TEXT NOT NULL,
    valid_to_utc     TEXT,
    source           TEXT NOT NULL,
    notes            TEXT
) STRICT;

-- 26. 赛事级注册阵容表（独立于 VRS 月度快照与日常公开阵容）
CREATE TABLE IF NOT EXISTS event_rosters (
    event_roster_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    tournament_id    TEXT NOT NULL REFERENCES tournaments(tournament_id) ON DELETE CASCADE,
    stage_id         TEXT NOT NULL DEFAULT '',
    team_id          TEXT NOT NULL REFERENCES teams(team_id) ON DELETE CASCADE,
    core_id          TEXT REFERENCES competitive_cores(core_id),
    starter_ids_json TEXT NOT NULL,
    coach_id         TEXT,
    sub_ids_json     TEXT,
    source           TEXT NOT NULL,
    published_at_utc TEXT NOT NULL,
    verified_at_utc  TEXT NOT NULL,
    ingested_at_utc  TEXT,
    superseded_at_utc TEXT,
    UNIQUE(tournament_id, stage_id, team_id)
) STRICT;

-- 27. 分域数据新鲜度账本表
CREATE TABLE IF NOT EXISTS data_freshness_ledger (
    domain                  TEXT PRIMARY KEY,
    source                  TEXT NOT NULL,
    source_published_at_utc TEXT,
    effective_at_utc        TEXT,
    fetched_at_utc          TEXT NOT NULL,
    last_verified_at_utc    TEXT NOT NULL,
    data_version            TEXT NOT NULL,
    confidence              REAL NOT NULL DEFAULT 1.0,
    conflict_status         TEXT NOT NULL DEFAULT 'ok' CHECK (conflict_status IN ('ok', 'warning', 'conflict', 'stale')),
    record_count            INTEGER NOT NULL DEFAULT 0,
    notes                   TEXT
) STRICT;

-- 28. AI Agent 结构化数据更新批次与回滚审计表
CREATE TABLE IF NOT EXISTS data_update_batches (
    batch_id               TEXT PRIMARY KEY,
    created_at_utc         TEXT NOT NULL,
    applied_at_utc         TEXT,
    rolled_back_at_utc     TEXT,
    actor                  TEXT NOT NULL,
    status                 TEXT NOT NULL CHECK (status IN ('staged', 'applied', 'rolled_back', 'rejected')),
    source_summary         TEXT NOT NULL,
    schema_version         TEXT NOT NULL,
    payload_json           TEXT NOT NULL,
    preview_diff_json      TEXT,
    rollback_snapshot_json TEXT,
    requires_review        INTEGER NOT NULL DEFAULT 0 CHECK (requires_review IN (0, 1)),
    conflict_count         INTEGER NOT NULL DEFAULT 0,
    summary_report_json    TEXT
) STRICT;

-- 29. 结构化跨源/阵容数据冲突队列
CREATE TABLE IF NOT EXISTS data_conflicts (
    conflict_id      TEXT PRIMARY KEY,
    domain           TEXT NOT NULL CHECK (domain IN ('roster', 'series', 'identity', 'ranking', 'event')),
    entity_id        TEXT NOT NULL,
    severity         TEXT NOT NULL CHECK (severity IN ('low', 'medium', 'high')),
    source_a         TEXT NOT NULL,
    value_a_json     TEXT NOT NULL,
    source_b         TEXT NOT NULL,
    value_b_json     TEXT NOT NULL,
    status           TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'resolved', 'ignored')),
    detected_at_utc  TEXT NOT NULL,
    resolved_at_utc  TEXT,
    resolution_note  TEXT
) STRICT;

-- 30. 自定义赛事沙盒定义表
CREATE TABLE IF NOT EXISTS custom_tournaments (
    tournament_id    TEXT PRIMARY KEY,
    name             TEXT NOT NULL,
    schema_version   TEXT NOT NULL,
    template_id      TEXT,
    spec_json        TEXT NOT NULL,
    validation_json  TEXT,
    created_at_utc   TEXT NOT NULL,
    updated_at_utc   TEXT NOT NULL
) STRICT;

-- 31. 自定义赛事可复用模板表
CREATE TABLE IF NOT EXISTS custom_tournament_templates (
    template_id      TEXT PRIMARY KEY,
    name             TEXT NOT NULL,
    description      TEXT NOT NULL,
    version          TEXT NOT NULL,
    is_builtin       INTEGER NOT NULL DEFAULT 0 CHECK (is_builtin IN (0, 1)),
    spec_json        TEXT NOT NULL,
    created_at_utc   TEXT NOT NULL,
    updated_at_utc   TEXT NOT NULL
) STRICT;

-- 32. 自定义赛事推演结果与多方案对比快照表
CREATE TABLE IF NOT EXISTS custom_tournament_runs (
    run_id           TEXT PRIMARY KEY,
    tournament_id    TEXT NOT NULL REFERENCES custom_tournaments(tournament_id) ON DELETE CASCADE,
    label            TEXT NOT NULL,
    model_mode       TEXT NOT NULL,
    model_id         TEXT NOT NULL,
    device_requested TEXT NOT NULL,
    device_actual    TEXT NOT NULL,
    n_sims           INTEGER NOT NULL,
    scenario_json    TEXT NOT NULL,
    result_json      TEXT NOT NULL,
    elapsed_ms       REAL NOT NULL,
    created_at_utc   TEXT NOT NULL
) STRICT;

-- 33. 模型生命周期注册表 (Champion / Challenger)
CREATE TABLE IF NOT EXISTS model_registry (
    entry_id         TEXT PRIMARY KEY,
    model_id         TEXT NOT NULL,
    model_version    TEXT NOT NULL,
    family           TEXT NOT NULL,
    role             TEXT NOT NULL CHECK (role IN ('champion', 'challenger', 'archived', 'baseline')),
    calibrator_kind  TEXT NOT NULL,
    feature_set      TEXT NOT NULL,
    device_trained   TEXT NOT NULL,
    structure_json   TEXT NOT NULL,
    train_stats_json TEXT NOT NULL,
    oos_metrics_json TEXT,
    artifact_path    TEXT,
    is_active        INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
    created_at_utc   TEXT NOT NULL,
    promoted_at_utc  TEXT
) STRICT;

-- 34. 模型实验与超参搜索记录表
CREATE TABLE IF NOT EXISTS model_experiments (
    exp_id           TEXT PRIMARY KEY,
    model_id         TEXT NOT NULL,
    model_version    TEXT,
    status           TEXT NOT NULL CHECK (status IN ('running', 'completed', 'failed', 'cancelled')),
    device_requested TEXT NOT NULL,
    device_actual    TEXT NOT NULL,
    config_json      TEXT NOT NULL,
    metrics_json     TEXT,
    log_text         TEXT,
    created_at_utc   TEXT NOT NULL,
    finished_at_utc  TEXT
) STRICT;

CREATE INDEX IF NOT EXISTS idx_event_rosters_t ON event_rosters(tournament_id, team_id);
CREATE INDEX IF NOT EXISTS idx_data_conflicts_status ON data_conflicts(status, domain, entity_id);
CREATE INDEX IF NOT EXISTS idx_custom_runs_t ON custom_tournament_runs(tournament_id, created_at_utc);
CREATE INDEX IF NOT EXISTS idx_model_registry_role ON model_registry(role, model_id, is_active);

-- ---------------------------------------------------------------------------
-- Phase 4 Upgrade: Live Intelligence Engine, Real-time Match Tracker,
-- Source Capability Registry, Intel Timeline & Verified Player Stats
-- ---------------------------------------------------------------------------

-- 35. 数据源能力注册与健康账本表
CREATE TABLE IF NOT EXISTS data_sources_registry (
    source_id           TEXT PRIMARY KEY,
    display_name        TEXT NOT NULL,
    transport           TEXT NOT NULL CHECK (transport IN ('rest', 'websocket', 'sse', 'git', 'graphql', 'local_import', 'agent_batch')),
    auth_mode           TEXT NOT NULL CHECK (auth_mode IN ('none', 'api_key', 'bearer_token', 'local')),
    enabled             INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)),
    priority_map_json   TEXT NOT NULL,
    capabilities_json   TEXT NOT NULL,
    rate_limit_json     TEXT NOT NULL,
    health_status       TEXT NOT NULL DEFAULT 'unknown' CHECK (health_status IN ('healthy', 'degraded', 'rate_limited', 'auth_required', 'offline', 'disabled', 'unknown')),
    quota_remaining     INTEGER,
    quota_limit         INTEGER,
    last_success_utc    TEXT,
    last_checked_utc    TEXT,
    last_error          TEXT,
    latency_ms          REAL,
    license_info        TEXT NOT NULL,
    coverage_notes      TEXT NOT NULL,
    updated_at_utc      TEXT NOT NULL
) STRICT;

-- 36. 实时比赛追踪状态机表（严格区分临时比分与官方确认赛果）
CREATE TABLE IF NOT EXISTS live_match_states (
    series_id               TEXT PRIMARY KEY,
    tournament_id           TEXT,
    stage_id                TEXT,
    round_label             TEXT NOT NULL DEFAULT '',
    team1_id                TEXT,
    team2_id                TEXT,
    team1_name              TEXT NOT NULL DEFAULT 'TBD',
    team2_name              TEXT NOT NULL DEFAULT 'TBD',
    live_status             TEXT NOT NULL CHECK (live_status IN ('upcoming', 'starting_soon', 'live', 'paused', 'map_break', 'delayed', 'finished', 'forfeit', 'cancelled', 'unavailable')),
    best_of                 INTEGER NOT NULL DEFAULT 3 CHECK (best_of IN (1, 3, 5)),
    series_score_t1         INTEGER NOT NULL DEFAULT 0,
    series_score_t2         INTEGER NOT NULL DEFAULT 0,
    current_map_number      INTEGER,
    current_map_name        TEXT,
    current_map_t1_rounds   INTEGER,
    current_map_t2_rounds   INTEGER,
    current_half            TEXT,
    map_scores_json         TEXT NOT NULL DEFAULT '[]',
    veto_json               TEXT NOT NULL DEFAULT '[]',
    is_provisional          INTEGER NOT NULL DEFAULT 1 CHECK (is_provisional IN (0, 1)),
    revision_seq            INTEGER NOT NULL DEFAULT 1,
    last_event_hash         TEXT,
    winner_team_id          TEXT,
    scheduled_at_utc        TEXT,
    started_at_utc          TEXT,
    finished_at_utc         TEXT,
    last_received_utc       TEXT NOT NULL,
    source_id               TEXT NOT NULL,
    latency_sec             REAL,
    confidence              REAL NOT NULL DEFAULT 0.9,
    raw_payload_json        TEXT
) STRICT;

-- 37. 统一竞技情报与变更时间线表
CREATE TABLE IF NOT EXISTS intel_timeline_events (
    event_id                TEXT PRIMARY KEY,
    event_type              TEXT NOT NULL CHECK (event_type IN (
        'event_announced', 'matchup_set', 'schedule_changed', 'match_started',
        'match_finished', 'team_advanced', 'team_eliminated', 'team_renamed',
        'player_transfer', 'standin_alert', 'coach_changed', 'ranking_shift',
        'map_pool_change', 'patch_update', 'score_revision'
    )),
    entity_type             TEXT NOT NULL CHECK (entity_type IN ('event', 'team', 'player', 'map', 'match', 'system')),
    entity_id               TEXT NOT NULL,
    related_entity_ids_json TEXT NOT NULL DEFAULT '[]',
    title                   TEXT NOT NULL,
    summary                 TEXT NOT NULL,
    severity                TEXT NOT NULL DEFAULT 'info' CHECK (severity IN ('info', 'notable', 'high')),
    verification_status     TEXT NOT NULL DEFAULT 'official' CHECK (verification_status IN ('official', 'reliable_third_party', 'unconfirmed', 'conflict')),
    source_name             TEXT NOT NULL,
    source_url              TEXT,
    published_at_utc        TEXT NOT NULL,
    effective_at_utc        TEXT NOT NULL,
    created_at_utc          TEXT NOT NULL,
    payload_json            TEXT NOT NULL DEFAULT '{}'
) STRICT;

-- 38. 可验证选手表现快照表（严格按数据源与 Rating 口径隔离，绝不混用或编造）
CREATE TABLE IF NOT EXISTS player_stats_snapshots (
    stat_id             TEXT PRIMARY KEY,
    player_id           TEXT NOT NULL REFERENCES players(player_id) ON DELETE CASCADE,
    source_name         TEXT NOT NULL,
    rating_version      TEXT NOT NULL,
    window_label        TEXT NOT NULL DEFAULT 'recent_90d',
    maps_played         INTEGER NOT NULL DEFAULT 0,
    rating              REAL,
    adr                 REAL,
    kast                REAL,
    kd_ratio            REAL,
    opening_kill_ratio  REAL,
    multi_kill_rate     REAL,
    clutch_win_rate     REAL,
    map_stats_json      TEXT NOT NULL DEFAULT '{}',
    published_at_utc    TEXT NOT NULL,
    verified_at_utc     TEXT NOT NULL,
    source_url          TEXT,
    UNIQUE(player_id, source_name, rating_version, window_label)
) STRICT;

-- 39. Live 调度器运行状态与用户频率偏好表
CREATE TABLE IF NOT EXISTS live_scheduler_state (
    domain_key            TEXT PRIMARY KEY,
    enabled               INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)),
    interval_sec          INTEGER NOT NULL DEFAULT 300,
    last_run_utc          TEXT,
    next_run_utc          TEXT,
    consecutive_failures  INTEGER NOT NULL DEFAULT 0,
    backoff_until_utc     TEXT,
    last_status           TEXT NOT NULL DEFAULT 'idle',
    last_summary_json     TEXT
) STRICT;

CREATE INDEX IF NOT EXISTS idx_live_match_status ON live_match_states(live_status, scheduled_at_utc);
CREATE INDEX IF NOT EXISTS idx_live_match_tourney ON live_match_states(tournament_id, stage_id);
CREATE INDEX IF NOT EXISTS idx_intel_timeline_pub ON intel_timeline_events(published_at_utc DESC, event_type);
CREATE INDEX IF NOT EXISTS idx_intel_timeline_ent ON intel_timeline_events(entity_type, entity_id);
CREATE INDEX IF NOT EXISTS idx_player_stats_pid ON player_stats_snapshots(player_id, published_at_utc DESC);

-- ---------------------------------------------------------------------------
-- Phase 5 Upgrade: Roster Intelligence Engine (Roles, Coaches, Transitions,
-- Synergy Graph, Player Valuation & Roster Uncertainty Snapshots)
-- ---------------------------------------------------------------------------

-- 40. 选手历史多维角色归属表（支持按战队/地图/攻防方/时间演化）
CREATE TABLE IF NOT EXISTS player_role_history (
    role_hist_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    player_id            TEXT NOT NULL REFERENCES players(player_id) ON DELETE CASCADE,
    team_id              TEXT REFERENCES teams(team_id) ON DELETE SET NULL,
    role_vector_json     TEXT NOT NULL,
    primary_role         TEXT NOT NULL DEFAULT 'unknown',
    secondary_roles_json TEXT NOT NULL DEFAULT '[]',
    map_name             TEXT,
    side                 TEXT CHECK (side IS NULL OR side IN ('CT', 'T', 'BOTH')),
    confidence           REAL NOT NULL DEFAULT 0.5 CHECK (confidence BETWEEN 0.0 AND 1.0),
    effective_from_utc   TEXT NOT NULL,
    effective_to_utc     TEXT,
    published_at_utc     TEXT NOT NULL,
    ingested_at_utc      TEXT NOT NULL,
    superseded_at_utc    TEXT,
    source               TEXT NOT NULL
) STRICT;

-- 41. 教练历史任期表
CREATE TABLE IF NOT EXISTS coach_history (
    coach_hist_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    team_id              TEXT NOT NULL REFERENCES teams(team_id) ON DELETE CASCADE,
    coach_player_id      TEXT NOT NULL REFERENCES players(player_id) ON DELETE CASCADE,
    effective_from_utc   TEXT NOT NULL,
    effective_to_utc     TEXT,
    published_at_utc     TEXT NOT NULL,
    ingested_at_utc      TEXT NOT NULL,
    superseded_at_utc    TEXT,
    source               TEXT NOT NULL
) STRICT;

-- 42. 结构化阵容变更事件表
CREATE TABLE IF NOT EXISTS roster_change_events (
    change_id            TEXT PRIMARY KEY,
    team_id              TEXT NOT NULL REFERENCES teams(team_id) ON DELETE CASCADE,
    old_core_id          TEXT,
    new_core_id          TEXT,
    event_type           TEXT NOT NULL CHECK (event_type IN (
        'player_join', 'player_leave', 'standin', 'loan', 'igl_change',
        'coach_change', 'role_adjustment', 'team_rename', 'core_transfer',
        'roster_rebuild', 'reunion', 'comeback'
    )),
    departed_ids_json    TEXT NOT NULL DEFAULT '[]',
    joined_ids_json      TEXT NOT NULL DEFAULT '[]',
    old_lineup_json      TEXT NOT NULL DEFAULT '[]',
    new_lineup_json      TEXT NOT NULL DEFAULT '[]',
    old_igl_id           TEXT,
    new_igl_id           TEXT,
    old_coach_id         TEXT,
    new_coach_id         TEXT,
    headcount_retention  REAL NOT NULL DEFAULT 1.0,
    core_value_retention REAL NOT NULL DEFAULT 1.0,
    effective_at_utc     TEXT NOT NULL,
    published_at_utc     TEXT NOT NULL,
    source               TEXT NOT NULL,
    notes                TEXT
) STRICT;

-- 43. 选手两两历史合作协同图谱边快照表
CREATE TABLE IF NOT EXISTS player_synergy_edges (
    player_a_id          TEXT NOT NULL REFERENCES players(player_id) ON DELETE CASCADE,
    player_b_id          TEXT NOT NULL REFERENCES players(player_id) ON DELETE CASCADE,
    as_of_utc            TEXT NOT NULL,
    shared_series        INTEGER NOT NULL DEFAULT 0,
    shared_maps          INTEGER NOT NULL DEFAULT 0,
    current_stint_days   REAL NOT NULL DEFAULT 0.0,
    historical_days      REAL NOT NULL DEFAULT 0.0,
    effective_experience REAL NOT NULL DEFAULT 0.0,
    familiarity          REAL NOT NULL DEFAULT 0.0,
    opp_adj_synergy      REAL NOT NULL DEFAULT 0.0,
    synergy_std          REAL NOT NULL DEFAULT 0.2,
    shared_teams_json    TEXT NOT NULL DEFAULT '[]',
    last_played_utc      TEXT,
    separation_days      REAL,
    is_reunion           INTEGER NOT NULL DEFAULT 0 CHECK (is_reunion IN (0, 1)),
    same_igl_maps        INTEGER NOT NULL DEFAULT 0,
    same_coach_maps      INTEGER NOT NULL DEFAULT 0,
    map_synergy_json     TEXT NOT NULL DEFAULT '{}',
    updated_at_utc       TEXT NOT NULL,
    PRIMARY KEY (player_a_id, player_b_id, as_of_utc)
) STRICT;

-- 44. 战队阵容智能评估与不确定性快照表
CREATE TABLE IF NOT EXISTS roster_intelligence_snapshots (
    snap_id                 TEXT PRIMARY KEY,
    team_id                 TEXT NOT NULL REFERENCES teams(team_id) ON DELETE CASCADE,
    as_of_utc               TEXT NOT NULL,
    lineup_json             TEXT NOT NULL,
    igl_id                  TEXT,
    coach_id                TEXT,
    overall_score           REAL NOT NULL,
    dimension_scores_json   TEXT NOT NULL,
    paper_strength          REAL NOT NULL,
    current_strength        REAL NOT NULL,
    long_term_potential     REAL NOT NULL,
    uncertainty_sigma       REAL NOT NULL,
    adaptation_progress     REAL NOT NULL,
    core_values_json        TEXT NOT NULL,
    role_compatibility_json TEXT NOT NULL,
    synergy_summary_json    TEXT NOT NULL,
    created_at_utc          TEXT NOT NULL
) STRICT;

-- 45. 选手个体价值指数 (PVI) 快照表
CREATE TABLE IF NOT EXISTS player_value_snapshots (
    val_id         TEXT PRIMARY KEY,
    player_id      TEXT NOT NULL REFERENCES players(player_id) ON DELETE CASCADE,
    as_of_utc      TEXT NOT NULL,
    pvi_score      REAL NOT NULL,
    rapm_mu        REAL NOT NULL,
    rapm_sigma     REAL NOT NULL,
    openskill_mu   REAL NOT NULL,
    openskill_sigma REAL NOT NULL,
    vorp           REAL NOT NULL,
    data_tier      TEXT NOT NULL,
    confidence     REAL NOT NULL,
    breakdown_json TEXT NOT NULL,
    created_at_utc TEXT NOT NULL
) STRICT;

CREATE INDEX IF NOT EXISTS idx_player_role_hist_pit
    ON player_role_history(player_id, published_at_utc, superseded_at_utc);
CREATE INDEX IF NOT EXISTS idx_coach_hist_pit
    ON coach_history(team_id, published_at_utc, superseded_at_utc);
CREATE INDEX IF NOT EXISTS idx_roster_change_events_pit
    ON roster_change_events(team_id, effective_at_utc, published_at_utc);
CREATE INDEX IF NOT EXISTS idx_synergy_edges_asof
    ON player_synergy_edges(as_of_utc, player_a_id, player_b_id);
CREATE INDEX IF NOT EXISTS idx_roster_intel_snap_team
    ON roster_intelligence_snapshots(team_id, as_of_utc DESC);
CREATE INDEX IF NOT EXISTS idx_player_val_snap_pid
    ON player_value_snapshots(player_id, as_of_utc DESC);
