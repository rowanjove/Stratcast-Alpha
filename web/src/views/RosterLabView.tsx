import { useEffect, useMemo, useState } from "react";
import {
  ArrowRight,
  ChevronDown,
  ChevronUp,
  FlaskConical,
  History,
  Layers,
  Plus,
  RotateCcw,
  Search,
  Trash2,
} from "lucide-react";
import { api } from "../api/client";
import { EChartBox } from "../components/EChartBox";
import { EntityLogo } from "../components/EntityLogo";
import {
  Badge,
  Button,
  DataTableWrapper,
  ErrorBanner,
  PageHeader,
  Panel,
  SectionHeader,
  SkeletonBlock,
} from "../components/ui/Primitives";
import { useNav } from "../context/NavigationContext";
import { getChartPalette } from "../lib/chartTheme";

const ROLE_OPTIONS = [
  { value: "", label: "自动/默认角色" },
  { value: "igl", label: "主指挥 (IGL)" },
  { value: "awp", label: "主狙 (AWP)" },
  { value: "rifler", label: "步枪手 (Rifler)" },
  { value: "unknown", label: "未知/通用" },
];

export function RosterLabView({ dark }: { dark: boolean }) {
  const { route, navigateTo } = useNav();
  const [teams, setTeams] = useState<any[]>([]);
  const [playersPool, setPlayersPool] = useState<any[]>([]);
  const [playerQuery, setPlayerQuery] = useState("");
  const [selectedTeamId, setSelectedTeamId] = useState<string>(
    route.payload?.teamId || route.entityId || "team:vitality"
  );

  const [baseIntel, setBaseIntel] = useState<any>(null);
  const [transitions, setTransitions] = useState<any[]>([]);
  const [selectedTransition, setSelectedTransition] = useState<any>(null);

  const [newLineup, setNewLineup] = useState<string[]>([]);
  const [newIgl, setNewIgl] = useState<string>("");
  const [newCoach, setNewCoach] = useState<string>("");
  const [roleOverrides, setRoleOverrides] = useState<Record<string, string>>({});
  const [opponentTeamId, setOpponentTeamId] = useState<string>("");
  const [bestOf, setBestOf] = useState<number>(3);
  const [isStandin, setIsStandin] = useState<boolean>(false);

  const [cfResult, setCfResult] = useState<any>(null);
  const [loadingBase, setLoadingBase] = useState(false);
  const [runningCf, setRunningCf] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showAdvanced, setShowAdvanced] = useState(false);

  useEffect(() => {
    if (route.payload?.teamId) {
      setSelectedTeamId(route.payload.teamId);
    }
  }, [route.payload?.teamId]);

  useEffect(() => {
    api.teams("", 160).then((r) => setTeams(r.data.teams || [])).catch(() => {});
  }, []);

  useEffect(() => {
    const t = window.setTimeout(() => {
      api
        .players({ q: playerQuery, limit: 80, sort_by: "openskill_mu", sort_dir: "desc" })
        .then((r) => setPlayersPool(r.data.players || []))
        .catch(() => {});
    }, 150);
    return () => window.clearTimeout(t);
  }, [playerQuery]);

  const loadTeamBaseline = (tid: string) => {
    if (!tid) return;
    setLoadingBase(true);
    setError(null);
    setCfResult(null);
    setSelectedTransition(null);
    Promise.all([api.rosterTeam(tid), api.rosterTeamTransitions(tid)])
      .then(([intelRes, trRes]) => {
        const d = intelRes.data;
        setBaseIntel(d);
        setNewLineup(d.lineup || []);
        setNewIgl(d.igl_id || "");
        setNewCoach(d.coach_id || "");
        setRoleOverrides({});
        setTransitions(trRes.data?.transitions || []);
      })
      .catch((e) => setError(e.message || "加载战队阵容基线失败"))
      .finally(() => setLoadingBase(false));
  };

  useEffect(() => {
    loadTeamBaseline(selectedTeamId);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedTeamId]);

  const playerLookup = useMemo(() => {
    const map: Record<string, any> = { ...(baseIntel?.player_meta || {}), ...(cfResult?.player_meta || {}) };
    for (const pl of playersPool) {
      if (!map[pl.player_id]) {
        map[pl.player_id] = {
          player_id: pl.player_id,
          handle: pl.canonical_handle,
          country_code: pl.country_code,
          primary_role: pl.primary_role,
          photo_url: `/api/v1/assets/media/player/${pl.player_id}`,
        };
      }
    }
    return map;
  }, [baseIntel?.player_meta, cfResult?.player_meta, playersPool]);

  const runCounterfactual = (overrideLineup?: string[], overrideIgl?: string, overrideCoach?: string) => {
    const targetLineup = overrideLineup || newLineup;
    if (!selectedTeamId || targetLineup.length === 0) return;
    setRunningCf(true);
    setError(null);
    const cleanedRoles: Record<string, string> = {};
    for (const [k, v] of Object.entries(roleOverrides)) {
      if (v) cleanedRoles[k] = v;
    }
    api
      .rosterCounterfactual({
        team_id: selectedTeamId,
        new_lineup: targetLineup,
        new_igl: (overrideIgl !== undefined ? overrideIgl : newIgl) || null,
        new_coach: (overrideCoach !== undefined ? overrideCoach : newCoach) || null,
        role_overrides: Object.keys(cleanedRoles).length > 0 ? cleanedRoles : undefined,
        opponent_team_id: opponentTeamId || null,
        best_of: bestOf,
        is_standin: isStandin,
      })
      .then((res) => setCfResult(res.data))
      .catch((e) => setError(e.message || "反事实阵容模拟失败"))
      .finally(() => setRunningCf(false));
  };

  const handleRemovePlayer = (pid: string) => {
    setNewLineup((prev) => prev.filter((x) => x !== pid));
    if (newIgl === pid) setNewIgl("");
  };

  const handleAddPlayer = (pid: string) => {
    setNewLineup((prev) => {
      if (prev.includes(pid) || prev.length >= 5) return prev;
      return [...prev, pid];
    });
  };

  const handleReset = () => {
    if (!baseIntel) return;
    setNewLineup(baseIntel.lineup || []);
    setNewIgl(baseIntel.igl_id || "");
    setNewCoach(baseIntel.coach_id || "");
    setRoleOverrides({});
    setSelectedTransition(null);
    setCfResult(null);
  };

  const applyHistoricalTransition = (tr: any) => {
    setSelectedTransition(tr);
    const line = tr.new_lineup || [];
    setNewLineup(line);
    setNewIgl(tr.new_igl_id || "");
    setNewCoach(tr.new_coach_id || "");
    runCounterfactual(line, tr.new_igl_id || "", tr.new_coach_id || "");
  };

  const sendToCustomTournament = () => {
    if (!baseIntel) return;
    navigateTo({
      tab: "sandbox",
      payload: {
        hypotheticalParticipant: {
          team_id: selectedTeamId,
          canonical_name: baseIntel.team?.canonical_name || selectedTeamId,
          region: baseIntel.team?.region || "Europe",
          roster_mode: isStandin ? "standin" : "hypothetical",
          custom_player_ids: newLineup,
          label: `${baseIntel.team?.canonical_name || selectedTeamId} (模拟阵容)`,
        },
      },
    });
  };

  const p = getChartPalette(dark);
  const adaptCurve: any[] = cfResult?.adaptation?.curve_points || [];
  const adaptOption = adaptCurve.length
    ? {
        tooltip: { trigger: "axis" as const },
        grid: { left: 48, right: 18, top: 20, bottom: 28 },
        xAxis: {
          type: "category" as const,
          name: "共同比赛图数",
          data: adaptCurve.map((c) => `${c.maps}图`),
        },
        yAxis: { type: "value" as const, scale: true, name: "预期战力 Elo" },
        series: [
          {
            name: "磨合预期战力",
            type: "line" as const,
            smooth: true,
            data: adaptCurve.map((c) => c.expected_elo),
            itemStyle: { color: p.accent },
            areaStyle: { opacity: 0.14 },
          },
        ],
      }
    : {};

  const mapDeltaEntries = Object.entries(cfResult?.map_pool_delta || {}) as [string, any][];
  const mapDeltaOption = mapDeltaEntries.length
    ? {
        tooltip: { trigger: "axis" as const },
        grid: { left: 82, right: 20, top: 14, bottom: 24 },
        xAxis: { type: "value" as const },
        yAxis: {
          type: "category" as const,
          data: mapDeltaEntries.map(([m]) => m),
        },
        series: [
          {
            name: "地图战力变化 (Δμ)",
            type: "bar" as const,
            data: mapDeltaEntries.map(([, v]) => ({
              value: v.delta_mu,
              itemStyle: { color: v.delta_mu >= 0 ? p.win : p.loss },
            })),
            barMaxWidth: 16,
          },
        ],
      }
    : {};

  const coachesPool = useMemo(
    () => playersPool.filter((pl) => pl.primary_role === "coach" || pl.player_id === newCoach),
    [playersPool, newCoach]
  );

  return (
    <div className="space-y-4">
      <PageHeader
        title="阵容变化分析工作台 (Roster Lab)"
        subtitle="基于核心价值保留率、五维实力继承、协同图谱与非单调磨合曲线的反事实换人模拟器"
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="选择目标战队"
              value={selectedTeamId}
              onChange={(e) => setSelectedTeamId(e.target.value)}
              className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2.5 py-1.5 text-xs"
            >
              {teams.map((t) => (
                <option key={t.team_id} value={t.team_id}>
                  {t.vrs_rank ? `#${t.vrs_rank} ` : ""}
                  {t.canonical_name}
                </option>
              ))}
            </select>
            <Button variant="secondary" size="sm" onClick={handleReset}>
              <RotateCcw className="h-3.5 w-3.5" /> 重置为当前阵容
            </Button>
            <Button
              variant="primary"
              size="sm"
              disabled={runningCf || newLineup.length === 0}
              onClick={() => runCounterfactual()}
            >
              <FlaskConical className="h-3.5 w-3.5" />
              {runningCf ? "模拟推演中…" : "评估新阵容影响"}
            </Button>
          </div>
        }
      />

      {error && <ErrorBanner message={error} onRetry={() => runCounterfactual()} />}

      {loadingBase && !baseIntel ? (
        <SkeletonBlock className="h-64" />
      ) : (
        baseIntel && (
          <>
            {/* Builder Row: Current/Hypothetical Lineup + Player Pool + Historical Transitions */}
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
              <Panel className="space-y-3 lg:col-span-7">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2.5">
                    <EntityLogo
                      entityType="team"
                      entityId={selectedTeamId}
                      label={baseIntel.team?.canonical_name}
                      size={32}
                    />
                    <div>
                      <div className="text-sm font-semibold">{baseIntel.team?.canonical_name} · 模拟阵容配置</div>
                      <div className="text-[11px] text-[var(--text-muted)]">
                        当前 5 人基线 Elo: {baseIntel.adaptation?.current_effective_elo} · 核心保留{" "}
                        {Math.round(Number(baseIntel.continuity?.core_value_retention ?? 1) * 100)}%
                      </div>
                    </div>
                  </div>
                  <Badge tone="accent">{newLineup.length} / 5 名首发</Badge>
                </div>

                {/* Selected 5-player slots */}
                <div className="space-y-1.5">
                  {newLineup.map((pid) => {
                    const pm = playerLookup[pid] || {};
                    const isOrig = (baseIntel.lineup || []).includes(pid);
                    return (
                      <div
                        key={pid}
                        className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-2.5 py-2 text-xs"
                      >
                        <div className="flex items-center gap-2">
                          <EntityLogo
                            entityType="player"
                            entityId={pid}
                            label={pm.handle || pid}
                            size={24}
                          />
                          <div>
                            <span className="font-semibold text-[var(--text-main)]">
                              {pm.handle || pid.split(":").pop()}
                            </span>
                            {!isOrig && (
                              <Badge tone="win" className="ml-1.5">
                                新援
                              </Badge>
                            )}
                            {newIgl === pid && (
                              <Badge tone="warn" className="ml-1.5">
                                IGL
                              </Badge>
                            )}
                          </div>
                        </div>
                        <div className="flex items-center gap-1.5">
                          <select
                            aria-label={`设置 ${pm.handle || pid} 假设角色`}
                            value={roleOverrides[pid] || ""}
                            onChange={(e) =>
                              setRoleOverrides((prev) => ({ ...prev, [pid]: e.target.value }))
                            }
                            className="rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-2 py-1 text-[11px]"
                          >
                            {ROLE_OPTIONS.map((ro) => (
                              <option key={ro.value} value={ro.value}>
                                {ro.label}
                              </option>
                            ))}
                          </select>
                          <Button
                            variant={newIgl === pid ? "accent" : "ghost"}
                            size="xs"
                            onClick={() => setNewIgl(newIgl === pid ? "" : pid)}
                            title="设为指挥 IGL"
                          >
                            IGL
                          </Button>
                          <button
                            type="button"
                            onClick={() => handleRemovePlayer(pid)}
                            aria-label={`移除 ${pm.handle || pid}`}
                            className="rounded-sm p-1 text-[var(--text-muted)] hover:bg-[var(--loss-soft)] hover:text-[var(--loss)]"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>

                {/* Leadership / Opponent / Standin Controls */}
                <div className="grid grid-cols-1 gap-2 border-t border-[var(--border-subtle)] pt-2.5 text-xs sm:grid-cols-3">
                  <div>
                    <label className="mb-1 block text-[10px] text-[var(--text-muted)]">更换教练</label>
                    <select
                      aria-label="选择教练"
                      value={newCoach}
                      onChange={(e) => setNewCoach(e.target.value)}
                      className="w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-2 py-1.5 text-xs"
                    >
                      <option value="">保持 / 无教练</option>
                      {coachesPool.map((c) => (
                        <option key={c.player_id} value={c.player_id}>
                          {c.canonical_handle}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="mb-1 block text-[10px] text-[var(--text-muted)]">可选对阵胜率对比</label>
                    <select
                      aria-label="选择模拟对手"
                      value={opponentTeamId}
                      onChange={(e) => setOpponentTeamId(e.target.value)}
                      className="w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-2 py-1.5 text-xs"
                    >
                      <option value="">不对比具体对手</option>
                      {teams
                        .filter((t) => t.team_id !== selectedTeamId)
                        .slice(0, 60)
                        .map((t) => (
                          <option key={t.team_id} value={t.team_id}>
                            {t.vrs_rank ? `#${t.vrs_rank} ` : ""}
                            {t.canonical_name}
                          </option>
                        ))}
                    </select>
                  </div>
                  <div className="flex items-end gap-2">
                    <select
                      aria-label="赛制"
                      value={bestOf}
                      onChange={(e) => setBestOf(Number(e.target.value))}
                      className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-2 py-1.5 text-xs"
                    >
                      <option value={1}>BO1</option>
                      <option value={3}>BO3</option>
                      <option value={5}>BO5</option>
                    </select>
                    <label className="inline-flex cursor-pointer items-center gap-1.5 pb-1.5 text-[11px]">
                      <input
                        type="checkbox"
                        checked={isStandin}
                        onChange={(e) => setIsStandin(e.target.checked)}
                      />
                      临时替补模式
                    </label>
                  </div>
                </div>
              </Panel>

              {/* Right Column: Add Pro Player + Historical Transitions */}
              <div className="space-y-4 lg:col-span-5">
                <Panel>
                  <SectionHeader title="从数据库添加职业选手" meta="按 OpenSkill 排序" />
                  <div className="relative mb-2">
                    <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-[var(--text-muted)]" />
                    <input
                      type="text"
                      value={playerQuery}
                      onChange={(e) => setPlayerQuery(e.target.value)}
                      placeholder="搜索选手代号 (如 ropz, m0NESY, donk)…"
                      className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] py-1.5 pl-8 pr-2.5 text-xs"
                    />
                  </div>
                  <div className="max-h-40 divide-y divide-[var(--border-subtle)] overflow-y-auto text-xs">
                    {playersPool.slice(0, 30).map((pl) => {
                      const already = newLineup.includes(pl.player_id);
                      return (
                        <div
                          key={pl.player_id}
                          className="flex items-center justify-between py-1.5"
                        >
                          <div className="flex items-center gap-2">
                            <EntityLogo
                              entityType="player"
                              entityId={pl.player_id}
                              label={pl.canonical_handle}
                              size={20}
                            />
                            <div>
                              <span className="font-medium">{pl.canonical_handle}</span>
                              <span className="ml-1.5 text-[10px] text-[var(--text-muted)]">
                                {pl.current_team_name || "Free"} · μ{pl.openskill_mu}
                              </span>
                            </div>
                          </div>
                          <Button
                            variant="secondary"
                            size="xs"
                            disabled={already || newLineup.length >= 5}
                            onClick={() => handleAddPlayer(pl.player_id)}
                          >
                            <Plus className="h-3 w-3" /> {already ? "已在阵中" : "加入"}
                          </Button>
                        </div>
                      );
                    })}
                  </div>
                </Panel>

                <Panel>
                  <SectionHeader
                    title="历史换人事件回看"
                    meta={`${transitions.length} 次记录`}
                    actions={<History className="h-3.5 w-3.5 text-[var(--text-muted)]" />}
                  />
                  <div className="max-h-36 space-y-1.5 overflow-y-auto text-xs">
                    {transitions.length === 0 ? (
                      <div className="text-[var(--text-muted)]">该战队暂无记录到的历史换人事件。</div>
                    ) : (
                      transitions.map((tr) => (
                        <button
                          key={tr.change_id}
                          type="button"
                          onClick={() => applyHistoricalTransition(tr)}
                          className={`flex w-full items-center justify-between rounded-sm border px-2.5 py-1.5 text-left transition-colors ${
                            selectedTransition?.change_id === tr.change_id
                              ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                              : "border-[var(--border-subtle)] bg-[var(--bg-inset)] hover:border-[var(--border-strong)]"
                          }`}
                        >
                          <div>
                            <div className="font-medium">
                              {String(tr.effective_at_utc).slice(0, 10)} · {tr.event_type}
                            </div>
                            <div className="text-[10px] text-[var(--text-muted)]">
                              +{(tr.joined_ids || []).map((id: string) => tr.player_handles?.[id] || id).join(", ") || "—"} / -
                              {(tr.departed_ids || []).map((id: string) => tr.player_handles?.[id] || id).join(", ") || "—"}
                            </div>
                          </div>
                          <span className="font-mono text-[10px] text-[var(--accent)]">
                            核心保留 {Math.round(Number(tr.core_value_retention || 1) * 100)}%
                          </span>
                        </button>
                      ))
                    )}
                  </div>
                </Panel>
              </div>
            </div>

            {/* Counterfactual Results Dashboard */}
            {cfResult && (
              <div className="space-y-4">
                <Panel>
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div>
                      <div className="flex items-center gap-2 text-sm font-semibold">
                        <span>反事实评估结论：{cfResult.event_type}</span>
                        <Badge tone={cfResult.strength_summary.short_term_delta_elo >= 0 ? "win" : "loss"}>
                          短期战力 {cfResult.strength_summary.short_term_delta_elo >= 0 ? "+" : ""}
                          {cfResult.strength_summary.short_term_delta_elo} Elo
                        </Badge>
                      </div>
                      <div className="mt-1 text-[11px] text-[var(--text-muted)]">
                        {cfResult.nonlinear_note}
                      </div>
                    </div>
                    <Button variant="accent" size="sm" onClick={sendToCustomTournament}>
                      <Layers className="h-3.5 w-3.5" /> 使用新阵容参加自定义赛事
                      <ArrowRight className="h-3.5 w-3.5" />
                    </Button>
                  </div>

                  <div className="mt-3.5 grid grid-cols-2 gap-2.5 text-xs tabular-nums md:grid-cols-5">
                    <div className="rounded-md bg-[var(--bg-inset)] p-2.5">
                      <div className="text-[10px] text-[var(--text-muted)]">变化前战力</div>
                      <div className="mt-0.5 font-mono text-base font-bold">
                        {cfResult.strength_summary.before_team_elo}
                      </div>
                    </div>
                    <div className="rounded-md bg-[var(--bg-inset)] p-2.5">
                      <div className="text-[10px] text-[var(--text-muted)]">新阵容纸面实力</div>
                      <div className="mt-0.5 font-mono text-base font-bold text-[var(--text-main)]">
                        {cfResult.strength_summary.after_paper_elo}
                      </div>
                    </div>
                    <div className="rounded-md bg-[var(--bg-inset)] p-2.5">
                      <div className="text-[10px] text-[var(--text-muted)]">预计短期实际战力</div>
                      <div className="mt-0.5 font-mono text-base font-bold text-[var(--accent)]">
                        {cfResult.strength_summary.after_short_term_elo}
                      </div>
                    </div>
                    <div className="rounded-md bg-[var(--bg-inset)] p-2.5">
                      <div className="text-[10px] text-[var(--text-muted)]">条件长期潜力</div>
                      <div className="mt-0.5 font-mono text-base font-bold text-[var(--win)]">
                        {cfResult.strength_summary.after_long_term_potential_elo}
                      </div>
                      <div className="text-[10px] text-[var(--text-muted)]">
                        90% CI [{cfResult.adaptation.potential_ci_90?.[0]}, {cfResult.adaptation.potential_ci_90?.[1]}]
                      </div>
                    </div>
                    <div className="rounded-md bg-[var(--bg-inset)] p-2.5">
                      <div className="text-[10px] text-[var(--text-muted)]">核心保留 / 继承系数</div>
                      <div className="mt-0.5 font-mono text-base font-bold">
                        {Math.round(Number(cfResult.core_value_retention || 0) * 100)}% /{" "}
                        {Math.round(Number(cfResult.inheritance_breakdown?.inheritance_factor || 0) * 100)}%
                      </div>
                    </div>
                  </div>

                  {cfResult.matchup_preview && (
                    <div className="mt-3 rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] p-3 text-xs">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span>
                          对阵 <strong>{cfResult.matchup_preview.opponent_name}</strong> (BO
                          {cfResult.matchup_preview.best_of} · {cfResult.matchup_preview.model_id}) 胜率变化：
                        </span>
                        <span className="font-mono font-bold">
                          {(cfResult.matchup_preview.before_series_win_prob * 100).toFixed(1)}% →{" "}
                          <span className="text-[var(--accent)]">
                            {(cfResult.matchup_preview.after_series_win_prob * 100).toFixed(1)}%
                          </span>{" "}
                          ({cfResult.matchup_preview.series_win_prob_delta >= 0 ? "+" : ""}
                          {(cfResult.matchup_preview.series_win_prob_delta * 100).toFixed(1)}%)
                        </span>
                      </div>
                    </div>
                  )}
                </Panel>

                <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
                  <Panel className="lg:col-span-6">
                    <SectionHeader title="动态磨合预期曲线 (0–60 图)" meta="含初始冲击与非线性恢复" />
                    <EChartBox option={adaptOption} height={240} dark={dark} />
                  </Panel>

                  <Panel className="lg:col-span-6">
                    <SectionHeader title="七图地图池战力影响预测 (Δμ)" />
                    <EChartBox option={mapDeltaOption} height={240} dark={dark} />
                  </Panel>
                </div>

                {/* Departure Loss & Newcomer Gain Breakdown */}
                <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                  <Panel>
                    <SectionHeader title="离队选手损失拆解" />
                    {(cfResult.departure_impacts || []).length === 0 ? (
                      <div className="text-xs text-[var(--text-muted)]">本次调整无选手离队。</div>
                    ) : (
                      <DataTableWrapper label="离队影响表" maxHeightClass="max-h-60">
                        <table className="text-left text-xs tabular-nums">
                          <thead>
                            <tr className="text-[11px] text-[var(--text-muted)]">
                              <th className="py-1 pr-2">离队选手</th>
                              <th className="py-1 px-2">火力损失</th>
                              <th className="py-1 px-2">核心占比</th>
                              <th className="py-1 pl-2">协同损失</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-[var(--border-subtle)]">
                            {cfResult.departure_impacts.map((d: any) => (
                              <tr key={d.player_id}>
                                <td className="py-1.5 pr-2 font-medium">
                                  {playerLookup[d.player_id]?.handle || d.player_id}
                                  {d.was_igl && <Badge tone="warn" className="ml-1">IGL</Badge>}
                                </td>
                                <td className="py-1.5 px-2 font-mono">{d.firepower_loss_logit}</td>
                                <td className="py-1.5 px-2 font-mono">{(d.core_share_lost * 100).toFixed(1)}%</td>
                                <td className="py-1.5 pl-2 font-mono">{(d.synergy_familiarity_lost * 100).toFixed(1)}%</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </DataTableWrapper>
                    )}
                  </Panel>

                  <Panel>
                    <SectionHeader title="新援价值与旧协同恢复" />
                    {(cfResult.newcomer_impacts || []).length === 0 ? (
                      <div className="text-xs text-[var(--text-muted)]">本次调整无新援加入。</div>
                    ) : (
                      <DataTableWrapper label="新援评估表" maxHeightClass="max-h-60">
                        <table className="text-left text-xs tabular-nums">
                          <thead>
                            <tr className="text-[11px] text-[var(--text-muted)]">
                              <th className="py-1 pr-2">新援</th>
                              <th className="py-1 px-2">PVI</th>
                              <th className="py-1 px-2">旧队友熟识度</th>
                              <th className="py-1 pl-2">与新IGL共战</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-[var(--border-subtle)]">
                            {cfResult.newcomer_impacts.map((n: any) => (
                              <tr key={n.player_id}>
                                <td className="py-1.5 pr-2 font-medium">
                                  {playerLookup[n.player_id]?.handle || n.player_id}
                                  {n.is_comeback && <Badge tone="warn" className="ml-1">复出</Badge>}
                                </td>
                                <td className="py-1.5 px-2 font-mono text-[var(--accent)]">{n.pvi_score}</td>
                                <td className="py-1.5 px-2 font-mono">
                                  {(n.prior_teammate_familiarity * 100).toFixed(1)}% ({n.reunion_teammate_count}人)
                                </td>
                                <td className="py-1.5 pl-2 font-mono">{n.shared_maps_with_new_igl} 图</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </DataTableWrapper>
                    )}
                  </Panel>
                </div>

                {/* Collapsible Advanced Inheritance & Compatibility Details */}
                <Panel>
                  <button
                    type="button"
                    onClick={() => setShowAdvanced((v) => !v)}
                    className="flex w-full items-center justify-between text-xs font-semibold text-[var(--text-secondary)]"
                  >
                    <span>高级继承拆解与角色兼容性前后对比</span>
                    {showAdvanced ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
                  </button>
                  {showAdvanced && (
                    <div className="mt-3 grid grid-cols-1 gap-3 border-t border-[var(--border-subtle)] pt-3 text-xs md:grid-cols-2">
                      <div className="space-y-1 text-[var(--text-muted)]">
                        <div>核心价值保留: {cfResult.inheritance_breakdown?.core_value_retention}</div>
                        <div>IGL 连续性: {cfResult.inheritance_breakdown?.igl_continuity}</div>
                        <div>协同保留/恢复: {cfResult.inheritance_breakdown?.synergy_continuity}</div>
                        <div>地图与角色延续: {cfResult.inheritance_breakdown?.map_role_continuity}</div>
                        <div>教练连续性: {cfResult.inheritance_breakdown?.coach_continuity}</div>
                      </div>
                      <div className="space-y-1 text-[var(--text-muted)]">
                        <div>
                          角色适配分: {cfResult.role_compatibility_before?.score} →{" "}
                          {cfResult.role_compatibility_after?.score}
                        </div>
                        <div>
                          协同分: {cfResult.synergy_before?.score} → {cfResult.synergy_after?.score}
                        </div>
                        <div>
                          被迫换位代价: {cfResult.role_compatibility_after?.forced_role_shift_cost}
                        </div>
                        <div>初始磨合冲击: {cfResult.adaptation?.initial_disruption}</div>
                      </div>
                    </div>
                  )}
                </Panel>
              </div>
            )}
          </>
        )
      )}
    </div>
  );
}
