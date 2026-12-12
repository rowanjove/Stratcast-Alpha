export interface ApiMeta {
  as_of_utc?: string;
  model_id?: string;
  model_version?: string;
  calibrator?: string;
  freshness?: "FRESH" | "STALE" | "OFFLINE_DEGRADED";
  data_cutoff_utc?: string | null;
  offline_mode?: boolean;
  warnings?: string[];
}

export interface ApiEnvelope<T = any> {
  schema_version: string;
  ok: boolean;
  command: string;
  generated_at_utc: string;
  meta: ApiMeta;
  data: T;
  error: {
    code: string;
    message: string;
    recoverable: boolean;
  } | null;
}

async function requestJson<T>(url: string, options?: RequestInit): Promise<ApiEnvelope<T>> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const payload = (await res.json()) as ApiEnvelope<T>;
  if (!res.ok || !payload.ok) {
    const errMsg = payload?.error
      ? `[${payload.error.code}] ${payload.error.message}`
      : `HTTP ${res.status}`;
    throw new Error(errMsg);
  }
  return payload;
}

export const api = {
  health: () => requestJson<any>("/api/v1/health"),
  events: (params?: { status?: string; tier?: string; series?: string }) => {
    const sp = new URLSearchParams();
    if (params?.status) sp.set("status", params.status);
    if (params?.tier) sp.set("tier", params.tier);
    if (params?.series) sp.set("series", params.series);
    const q = sp.toString() ? `?${sp.toString()}` : "";
    return requestJson<any>(`/api/v1/events${q}`);
  },
  eventDetail: (id: string) =>
    requestJson<any>(`/api/v1/events/${encodeURIComponent(id)}`),
  teams: (q = "", limit = 150) =>
    requestJson<any>(`/api/v1/teams?q=${encodeURIComponent(q)}&limit=${limit}`),
  teamsRich: (params?: {
    q?: string;
    region?: string;
    min_rank?: number;
    max_rank?: number;
    min_glicko?: number;
    active_only?: boolean;
    min_tier?: string;
    favorite_only?: boolean;
    sort_by?: string;
    sort_dir?: string;
    limit?: number;
    offset?: number;
  }) => {
    const sp = new URLSearchParams();
    if (params) {
      Object.entries(params).forEach(([k, v]) => {
        if (v !== undefined && v !== null && v !== "") sp.set(k, String(v));
      });
    }
    const q = sp.toString() ? `?${sp.toString()}` : "";
    return requestJson<any>(`/api/v1/teams${q}`);
  },
  teamProfile: (id: string) =>
    requestJson<any>(`/api/v1/teams/${encodeURIComponent(id)}`),
  players: (params?: {
    q?: string;
    team_id?: string;
    historical_team_id?: string;
    country_code?: string;
    role?: string;
    active_only?: boolean;
    favorite_only?: boolean;
    sort_by?: string;
    sort_dir?: string;
    limit?: number;
    offset?: number;
  }) => {
    const sp = new URLSearchParams();
    if (params) {
      Object.entries(params).forEach(([k, v]) => {
        if (v !== undefined && v !== null && v !== "") sp.set(k, String(v));
      });
    }
    const q = sp.toString() ? `?${sp.toString()}` : "";
    return requestJson<any>(`/api/v1/players${q}`);
  },
  playerDossier: (id: string) =>
    requestJson<any>(`/api/v1/players/${encodeURIComponent(id)}`),
  maps: (params?: { category?: string; pool_status?: string }) => {
    const sp = new URLSearchParams();
    if (params?.category) sp.set("category", params.category);
    if (params?.pool_status) sp.set("pool_status", params.pool_status);
    const q = sp.toString() ? `?${sp.toString()}` : "";
    return requestJson<any>(`/api/v1/maps${q}`);
  },
  mapPoolHistory: () => requestJson<any>("/api/v1/maps/pool-history"),
  mapDossier: (id: string, params?: { window_days?: number; tier?: string }) => {
    const sp = new URLSearchParams();
    if (params?.window_days) sp.set("window_days", String(params.window_days));
    if (params?.tier) sp.set("tier", params.tier);
    const q = sp.toString() ? `?${sp.toString()}` : "";
    return requestJson<any>(`/api/v1/maps/${encodeURIComponent(id)}${q}`);
  },
  matches: (params?: {
    q?: string;
    event_id?: string;
    team_id?: string;
    player_id?: string;
    map_name?: string;
    best_of?: number;
    status?: string;
    limit?: number;
    offset?: number;
  }) => {
    const sp = new URLSearchParams();
    if (params) {
      Object.entries(params).forEach(([k, v]) => {
        if (v !== undefined && v !== null && v !== "") sp.set(k, String(v));
      });
    }
    const q = sp.toString() ? `?${sp.toString()}` : "";
    return requestJson<any>(`/api/v1/matches${q}`);
  },
  matchDossier: (seriesId: string, includeReplay = false) =>
    requestJson<any>(
      `/api/v1/matches/${encodeURIComponent(seriesId)}?include_replay=${includeReplay}`
    ),
  search: (q: string, limit = 30) =>
    requestJson<any>(`/api/v1/search?q=${encodeURIComponent(q)}&limit=${limit}`),
  preview: (entityType: string, entityId: string) =>
    requestJson<any>(
      `/api/v1/preview/${encodeURIComponent(entityType)}/${encodeURIComponent(entityId)}`
    ),
  favorites: (entityType?: string) =>
    requestJson<any>(
      entityType
        ? `/api/v1/favorites?entity_type=${encodeURIComponent(entityType)}`
        : "/api/v1/favorites"
    ),
  setFavorite: (entity_type: string, entity_id: string, active: boolean) =>
    requestJson<any>("/api/v1/favorites", {
      method: "POST",
      body: JSON.stringify({ entity_type, entity_id, active }),
    }),
  assetRegistry: (entityType?: string) =>
    requestJson<any>(
      entityType
        ? `/api/v1/assets/registry?entity_type=${encodeURIComponent(entityType)}`
        : "/api/v1/assets/registry"
    ),
  compareTeams: (body: { team_a: string; team_b: string; model_id?: string }) =>
    requestJson<any>("/api/v1/compare/teams", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  comparePlayers: (body: { player_a: string; player_b: string }) =>
    requestJson<any>("/api/v1/compare/players", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  compareRosters: (body: {
    team_a?: string;
    players_a?: string[];
    team_b?: string;
    players_b?: string[];
  }) =>
    requestJson<any>("/api/v1/compare/rosters", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  predict: (
    body: {
      team_a: string;
      team_b: string;
      best_of: number;
      event_id?: string | null;
      known_veto?: string[] | null;
      model_id?: string;
      with_intel?: boolean;
      lan_flag?: boolean;
      veto_mode?: string;
      veto_inference?: string;
      wb_winner_map_advantage?: number;
      quality_mode?: string;
      device?: string;
      scenario?: string;
      series_id?: string | null;
      research_replay?: boolean;
    },
    signal?: AbortSignal
  ) =>
    requestJson<any>("/api/v1/predict", {
      method: "POST",
      body: JSON.stringify(body),
      signal,
    }),
  simulate: (body: {
    event_id: string;
    stage_id?: string | null;
    n_sims?: number;
    seed?: number;
    locked_matches?: string[];
    model_id?: string;
    research_replay?: boolean;
    precision_mode?: string;
    device?: string;
    scenario?: string;
  }) =>
    requestJson<any>("/api/v1/simulate", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  bracketEvaluate: (
    body: {
      event_id: string;
      stage_id?: string | null;
      picks?: Record<string, string>;
      mode?: "standard" | "counterfactual";
      model_id?: string;
      auto_fill?: string | null;
      n_sims?: number;
      seed?: number;
      include_mc?: boolean;
    },
    signal?: AbortSignal
  ) =>
    requestJson<any>("/api/v1/bracket/evaluate", {
      method: "POST",
      body: JSON.stringify(body),
      signal,
    }),
  bracketScenarios: (eventId?: string, stageId?: string) => {
    const sp = new URLSearchParams();
    if (eventId) sp.set("event_id", eventId);
    if (stageId) sp.set("stage_id", stageId);
    const q = sp.toString() ? `?${sp.toString()}` : "";
    return requestJson<any>(`/api/v1/bracket/scenarios${q}`);
  },
  saveBracketScenario: (body: {
    scenario_id?: string;
    name: string;
    event_id: string;
    stage_id: string;
    model_id: string;
    mode: string;
    picks: Record<string, string>;
  }) =>
    requestJson<any>("/api/v1/bracket/scenarios", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  deleteBracketScenario: (scenarioId: string) =>
    requestJson<any>(`/api/v1/bracket/scenarios/${encodeURIComponent(scenarioId)}`, {
      method: "DELETE",
    }),
  pickem: (body: {
    event_id: string;
    stage_id?: string | null;
    goal?: string;
    n_sims?: number;
    seed?: number;
    lock_30?: string[];
    lock_03?: string[];
    lock_adv?: string[];
    scenario_locks?: string[];
    model_id?: string;
  }) =>
    requestJson<any>("/api/v1/pickem/optimize", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  pickemExact: (body: {
    event_id: string;
    stage_id: string;
    model_id: string;
    n_sims: number;
    lock_30: string[];
    lock_adv: string[];
    scenario_locks?: string[];
    lock_03: string[];
  }) =>
    requestJson<{ job_id: string }>("/api/v1/pickem/optimize/jobs", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  cancelJob: (jobId: string) =>
    requestJson("/api/v1/jobs/" + encodeURIComponent(jobId) + "/cancel", { method: "POST" }),
  pickemPrepare: (body: {
    event_id: string;
    stage_id?: string | null;
    model_id?: string;
    n_sims?: number;
    seed?: number;
    projected_team_ids?: string[];
  }) =>
    requestJson<any>("/api/v1/pickem/prepare", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  pickemEvaluate: (
    body: {
      event_id: string;
      stage_id?: string | null;
      picks_30?: string[];
      picks_adv?: string[];
      picks_03?: string[];
      locked_30?: string[];
      locked_adv?: string[];
      locked_03?: string[];
      qf_winners?: string[];
      sf_winners?: string[];
      champion?: string | null;
      goal?: string;
      model_id?: string;
      n_sims?: number;
      seed?: number;
      include_swaps?: boolean;
      include_optimal_comparison?: boolean;
      scenario_locks?: string[];
      projected_team_ids?: string[];
    },
    signal?: AbortSignal
  ) =>
    requestJson<any>("/api/v1/pickem/evaluate", {
      method: "POST",
      body: JSON.stringify(body),
      signal,
    }),
  pickemSheets: (eventId?: string, stageId?: string) => {
    const sp = new URLSearchParams();
    if (eventId) sp.set("event_id", eventId);
    if (stageId) sp.set("stage_id", stageId);
    const q = sp.toString() ? `?${sp.toString()}` : "";
    return requestJson<any>(`/api/v1/pickem/sheets${q}`);
  },
  savePickemSheet: (body: {
    sheet_id?: string;
    name: string;
    event_id: string;
    stage_id: string;
    picks: any;
    locked?: any;
    model_id?: string;
    is_submitted_snapshot?: boolean;
  }) =>
    requestJson<any>("/api/v1/pickem/sheets", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  deletePickemSheet: (sheetId: string) =>
    requestJson<any>(`/api/v1/pickem/sheets/${encodeURIComponent(sheetId)}`, {
      method: "DELETE",
    }),
  trackPickemSheet: (
    sheetId: string,
    body?: { counterfactual_locks?: string[]; model_id?: string; n_sims?: number }
  ) =>
    requestJson<any>(`/api/v1/pickem/sheets/${encodeURIComponent(sheetId)}/track`, {
      method: "POST",
      body: JSON.stringify(body || {}),
    }),
  models: () => requestJson<any>("/api/v1/models"),
  trainModel: (body: { model_id: string; calibrator: string }) =>
    requestJson<any>("/api/v1/models/train", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  backtestRuns: () => requestJson<any>("/api/v1/backtest/runs"),
  runBacktest: (body: {
    window_mode?: string;
    model_ids?: string[];
    ablate_feature?: string | null;
    calibrator?: string;
    include_pickem_replay?: boolean;
  }) =>
    requestJson<any>("/api/v1/backtest/run", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  intelList: () => requestJson<any>("/api/v1/intel/adjustments"),
  intelAdd: (body: {
    team: string;
    event_type: string;
    logit_delta: number;
    reason: string;
    reliability: number;
    source_url?: string;
    ttl_days?: number;
  }) =>
    requestJson<any>("/api/v1/intel/adjustments", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  conflicts: () => requestJson<any>("/api/v1/conflicts"),
  resolveConflict: (seriesId: string) =>
    requestJson<any>(`/api/v1/conflicts/${encodeURIComponent(seriesId)}/resolve`, {
      method: "POST",
    }),
  sync: (source = "all") =>
    requestJson<any>("/api/v1/sync", {
      method: "POST",
      body: JSON.stringify({ source }),
    }),
  settings: () => requestJson<any>("/api/v1/settings"),
  shutdown: () =>
    requestJson<any>("/api/v1/shutdown", {
      method: "POST",
    }),
  // --- Custom Tournament Designer & Simulator ---
  customTemplates: () => requestJson<any>("/api/v1/tournaments/custom/templates"),
  saveCustomTemplate: (body: {
    template_id?: string;
    name?: string;
    description?: string;
    spec: any;
  }) =>
    requestJson<any>("/api/v1/tournaments/custom/templates", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  selectCustomTeams: (body: {
    mode: string;
    n?: number;
    region?: string | null;
    team_ids?: string[];
    seed_by?: string;
    random_seed?: number;
    locked_slots?: Record<string, string>;
    query?: string;
  }) =>
    requestJson<any>("/api/v1/tournaments/custom/teams/select", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  validateCustomTournament: (spec: any) =>
    requestJson<any>("/api/v1/tournaments/custom/validate", {
      method: "POST",
      body: JSON.stringify(spec),
    }),
  customTournaments: () => requestJson<any>("/api/v1/tournaments/custom"),
  saveCustomTournament: (spec: any) =>
    requestJson<any>("/api/v1/tournaments/custom", {
      method: "POST",
      body: JSON.stringify(spec),
    }),
  getCustomTournament: (tournamentId: string) =>
    requestJson<any>(`/api/v1/tournaments/custom/${encodeURIComponent(tournamentId)}`),
  deleteCustomTournament: (tournamentId: string) =>
    requestJson<any>(`/api/v1/tournaments/custom/${encodeURIComponent(tournamentId)}`, {
      method: "DELETE",
    }),
  simulateCustomTournament: (body: {
    tournament_id?: string | null;
    spec?: any;
    n_sims?: number;
    adaptive_target_se?: number | null;
    seed?: number;
    model_id?: string | null;
    model_mode?: string;
    precision_mode?: string;
    device?: string;
    what_if_locks?: Record<string, string>;
    label?: string;
    scenario?: string;
  }) =>
    requestJson<any>("/api/v1/tournaments/custom/simulate", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  compareCustomRuns: (runIds: string[]) =>
    requestJson<any>("/api/v1/tournaments/custom/runs/compare", {
      method: "POST",
      body: JSON.stringify({ run_ids: runIds }),
    }),
  importCustomTournament: (raw: string) =>
    requestJson<any>("/api/v1/tournaments/custom/import", {
      method: "POST",
      body: JSON.stringify({ raw }),
    }),
  exportCustomTournament: (tournamentId: string, fmt: "yaml" | "json" = "yaml") =>
    requestJson<any>(
      `/api/v1/tournaments/custom/${encodeURIComponent(tournamentId)}/export?fmt=${fmt}`
    ),
  // --- Model Lab / Features / GPU ---
  modelCatalog: () => requestJson<any>("/api/v1/models/catalog"),
  modelRegistry: () => requestJson<any>("/api/v1/models/registry"),
  modelExperiments: (limit = 40) =>
    requestJson<any>(`/api/v1/models/experiments?limit=${limit}`),
  trainModelLab: (body: {
    model_id: string;
    calibrator_kind?: string;
    device?: string;
    hyperparams?: Record<string, any>;
    promote_if_best?: boolean;
  }) =>
    requestJson<any>("/api/v1/models/lab/train", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  walkForwardLab: (body: {
    model_ids?: string[];
    device?: string;
    n_splits?: number;
  }) =>
    requestJson<any>("/api/v1/models/lab/walk-forward", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  hpoModelLab: (body: {
    model_id: string;
    n_trials?: number;
    device?: string;
  }) =>
    requestJson<any>("/api/v1/models/lab/hpo", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  promoteModel: (entryId: string) =>
    requestJson<any>(`/api/v1/models/registry/${encodeURIComponent(entryId)}/promote`, {
      method: "POST",
    }),
  rollbackModel: () =>
    requestJson<any>("/api/v1/models/registry/rollback", { method: "POST" }),
  decayConfig: () => requestJson<any>("/api/v1/models/decay-config"),
  experimentDecay: (body: {
    model_id?: string;
    device?: string;
    decay_overrides?: Record<string, any>;
    weighting_overrides?: Record<string, any>;
    shrinkage_overrides?: Record<string, any>;
    enable_h2h?: boolean;
    enable_residuals?: boolean;
  }) =>
    requestJson<any>("/api/v1/models/lab/experiment-decay", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  optimizeDecay: (body: { model_id?: string; n_trials?: number; device?: string }) =>
    requestJson<any>("/api/v1/models/lab/optimize-decay", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  featuresList: () => requestJson<any>("/api/v1/features/list"),
  featuresBuild: () =>
    requestJson<any>("/api/v1/features/build", { method: "POST" }),
  featureInspect: (teamId: string) =>
    requestJson<any>(`/api/v1/features/inspect/${encodeURIComponent(teamId)}`),
  gpuStatus: (refresh = false) =>
    requestJson<any>(`/api/v1/gpu/status?refresh=${refresh}`),
  gpuBenchmark: (nSims = 50000, nPickemCands = 512) =>
    requestJson<any>("/api/v1/gpu/benchmark", {
      method: "POST",
      body: JSON.stringify({ n_sims: nSims, n_pickem_cands: nPickemCands }),
    }),
  // --- Data Governance / Agent Hub / Predictions Overview ---
  dataStatus: () => requestJson<any>("/api/v1/data/status"),
  dataConflicts: (status = "open") =>
    requestJson<any>(`/api/v1/data/conflicts?status=${encodeURIComponent(status)}`),
  dataBatches: (limit = 30) =>
    requestJson<any>(`/api/v1/data/batches?limit=${limit}`),
  dryRunDataBatch: (payload: any) =>
    requestJson<any>("/api/v1/data/batches/dry-run", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  importDataBatch: (payload: any, approve_review = false, batch_id?: string) =>
    requestJson<any>("/api/v1/data/batches/import", {
      method: "POST",
      body: JSON.stringify({ payload, approve_review, batch_id }),
    }),
  rollbackDataBatch: (batchId: string) =>
    requestJson<any>(`/api/v1/data/batches/${encodeURIComponent(batchId)}/rollback`, {
      method: "POST",
    }),
  getSchema: (schemaName: string) =>
    requestJson<any>(`/api/v1/schemas/${encodeURIComponent(schemaName)}`),
  predictionsOverview: () => requestJson<any>("/api/v1/predictions/overview"),
  // --- Live Intelligence Engine & Real-time Tracking ---
  liveMatches: (params?: {
    status?: string;
    tournament_id?: string;
    date_filter?: string;
    tier?: string;
    followed_only?: boolean;
    limit?: number;
  }) => {
    const qs = new URLSearchParams();
    if (params?.status) qs.set("status", params.status);
    if (params?.tournament_id) qs.set("tournament_id", params.tournament_id);
    if (params?.date_filter) qs.set("date_filter", params.date_filter);
    if (params?.tier) qs.set("tier", params.tier);
    if (params?.followed_only) qs.set("followed_only", "true");
    if (params?.limit) qs.set("limit", String(params.limit));
    return requestJson<any>(`/api/v1/live/matches${qs.toString() ? `?${qs}` : ""}`);
  },
  liveSync: (domain = "live", target_id?: string | null, asyncMode = false) =>
    requestJson<any>("/api/v1/live/sync", {
      method: "POST",
      body: JSON.stringify({ domain, target_id: target_id || null, async: asyncMode }),
    }),
  liveSyncCancel: (task_key?: string) =>
    requestJson<any>("/api/v1/live/sync/cancel", {
      method: "POST",
      body: JSON.stringify({ task_key: task_key || null }),
    }),
  liveTimeline: (params?: {
    entity_type?: string;
    entity_id?: string;
    event_type?: string;
    verification_status?: string;
    followed_only?: boolean;
    limit?: number;
  }) => {
    const qs = new URLSearchParams();
    if (params?.entity_type) qs.set("entity_type", params.entity_type);
    if (params?.entity_id) qs.set("entity_id", params.entity_id);
    if (params?.event_type) qs.set("event_type", params.event_type);
    if (params?.verification_status) qs.set("verification_status", params.verification_status);
    if (params?.followed_only) qs.set("followed_only", "true");
    if (params?.limit) qs.set("limit", String(params.limit));
    return requestJson<any>(`/api/v1/live/timeline${qs.toString() ? `?${qs}` : ""}`);
  },
  liveSources: () => requestJson<any>("/api/v1/live/sources"),
  toggleLiveSource: (sourceId: string, enabled: boolean) =>
    requestJson<any>(`/api/v1/live/sources/${encodeURIComponent(sourceId)}/toggle`, {
      method: "POST",
      body: JSON.stringify({ enabled }),
    }),
  setLiveSourceKey: (sourceId: string, apiKey: string, autoEnable = true) =>
    requestJson<any>(`/api/v1/live/sources/${encodeURIComponent(sourceId)}/key`, {
      method: "POST",
      body: JSON.stringify({ api_key: apiKey, auto_enable: autoEnable }),
    }),
  liveScheduler: () => requestJson<any>("/api/v1/live/scheduler"),
  updateLiveScheduler: (body: {
    auto_enabled?: boolean;
    paused?: boolean;
    domain_intervals?: Record<string, number>;
    domain_enabled?: Record<string, boolean>;
    tier_filter?: string[];
  }) =>
    requestJson<any>("/api/v1/live/scheduler", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  dataCenter: () => requestJson<any>("/api/v1/data/center"),
  resolveDataConflict: (conflictId: string, status: "resolved" | "ignored" = "resolved", note?: string) =>
    requestJson<any>(`/api/v1/data/conflicts/${encodeURIComponent(conflictId)}/resolve`, {
      method: "POST",
      body: JSON.stringify({ status, note }),
    }),
  refreshTeam: (teamId: string) =>
    requestJson<any>(`/api/v1/teams/${encodeURIComponent(teamId)}/refresh`, { method: "POST" }),
  refreshPlayer: (playerId: string) =>
    requestJson<any>(`/api/v1/players/${encodeURIComponent(playerId)}/refresh`, { method: "POST" }),
  refreshEvent: (tournamentId: string) =>
    requestJson<any>(`/api/v1/events/${encodeURIComponent(tournamentId)}/refresh`, { method: "POST" }),
  refreshMaps: () =>
    requestJson<any>("/api/v1/maps/refresh", { method: "POST" }),
  // --- Roster Intelligence Engine & Roster Lab ---
  rosterTeam: (teamId: string, mapName?: string) => {
    const qs = mapName ? `?map_name=${encodeURIComponent(mapName)}` : "";
    return requestJson<any>(`/api/v1/roster/team/${encodeURIComponent(teamId)}${qs}`);
  },
  rosterTeamTransitions: (teamId: string) =>
    requestJson<any>(`/api/v1/roster/team/${encodeURIComponent(teamId)}/transitions`),
  rosterPlayer: (playerId: string) =>
    requestJson<any>(`/api/v1/roster/player/${encodeURIComponent(playerId)}`),
  rosterCounterfactual: (body: {
    team_id: string;
    remove_players?: string[];
    add_players?: string[];
    new_lineup?: string[];
    new_igl?: string | null;
    new_coach?: string | null;
    role_overrides?: Record<string, any>;
    opponent_team_id?: string | null;
    best_of?: number;
    is_standin?: boolean;
    model_id?: string;
  }) =>
    requestJson<any>("/api/v1/roster/counterfactual", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  rosterBacktest: (refresh = false) =>
    requestJson<any>("/api/v1/roster/backtest", {
      method: "POST",
      body: JSON.stringify({ refresh }),
    }),
};
