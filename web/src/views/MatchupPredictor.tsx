import { useEffect, useRef, useState } from "react";
import {
  ArrowLeftRight,
  ChevronDown,
  ChevronUp,
  Lock,
  RotateCcw,
  Zap,
} from "lucide-react";
import { api } from "../api/client";
import { EChartBox } from "../components/EChartBox";
import { EntityLink } from "../components/EntityLink";
import { EntityLogo } from "../components/EntityLogo";
import { H2HAnalysisPanel } from "../components/H2HAnalysisPanel";
import { ModelSelect } from "../components/ModelSelect";
import {
  Badge,
  Button,
  DataTableWrapper,
  ErrorBanner,
  Panel,
  ProbBar,
  SectionHeader,
  SkeletonBlock,
} from "../components/ui/Primitives";
import { useNav } from "../context/NavigationContext";
import { getChartPalette } from "../lib/chartTheme";

interface Props {
  dark: boolean;
}

export function MatchupPredictor({ dark }: Props) {
  const { route, openPreview } = useNav();
  const [teams, setTeams] = useState<any[]>([]);
  const [teamA, setTeamA] = useState<string>(route.payload?.teamA || "Team Vitality");
  const [teamB, setTeamB] = useState<string>(route.payload?.teamB || "MOUZ");
  const [bestOf, setBestOf] = useState<number>(route.payload?.bestOf || 3);
  const [modelId, setModelId] = useState("CHAMPION");
  const [vetoMode, setVetoMode] = useState<"statistical" | "heuristic" | "ml_sequential">("statistical");
  const [device, setDevice] = useState<"auto" | "cpu" | "cuda">("auto");
  const [wbAdv, setWbAdv] = useState<number>(0);
  const [withIntel, setWithIntel] = useState(false);
  const [knownVeto, setKnownVeto] = useState<string[]>([]);
  const [result, setResult] = useState<any>(null);
  const [meta, setMeta] = useState<any>(null);
  const [profileA, setProfileA] = useState<any>(null);
  const [profileB, setProfileB] = useState<any>(null);
  const [showDetails, setShowDetails] = useState(false);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    api.teams("", 150).then((res) => {
      const list = res.data.teams || [];
      setTeams(list);
      if (list.length >= 2) {
        setTeamA((prev) => prev || list[0].canonical_name);
        setTeamB((prev) => prev || list[1].canonical_name);
      }
    });
  }, []);

  useEffect(() => {
    if (route.tab === "predict" && route.payload?.teamA && route.payload?.teamB) {
      setTeamA(route.payload.teamA);
      setTeamB(route.payload.teamB);
      if (route.payload.bestOf) setBestOf(route.payload.bestOf);
      setKnownVeto([]);
    }
  }, [route]);

  const runPredict = (vetoOverride?: string[], aOverride?: string, bOverride?: string) => {
    const a = aOverride ?? teamA;
    const b = bOverride ?? teamB;
    if (!a || !b || a === b) return;
    const vetoToUse = vetoOverride !== undefined ? vetoOverride : knownVeto;
    if (abortRef.current) abortRef.current.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setLoading(true);
    setError(null);
    api
      .predict(
        {
          team_a: a,
          team_b: b,
          best_of: bestOf,
          event_id: route.payload?.eventId || null,
          series_id: route.payload?.seriesId || null,
          model_id: modelId,
          with_intel: withIntel,
          veto_mode: vetoMode,
          device,
          wb_winner_map_advantage: bestOf >= 5 ? wbAdv : 0,
          known_veto: vetoToUse.length ? vetoToUse : null,
        },
        ctrl.signal
      )
      .then((res) => {
        if (abortRef.current !== ctrl) return;
        setResult(res.data);
        setMeta(res.meta);
      })
      .catch((e) => {
        if (e.name !== "AbortError") setError(e.message);
      })
      .finally(() => {
        if (abortRef.current === ctrl) setLoading(false);
      });
  };

  useEffect(() => {
    if (teamA && teamB && teamA !== teamB) {
      runPredict();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [teamA, teamB, bestOf, modelId, withIntel, vetoMode, device, wbAdv]);

  useEffect(() => {
    if (!result?.team_a?.team_id || !result?.team_b?.team_id) return;
    let cancelled = false;
    Promise.all([
      api.teamProfile(result.team_a.team_id).catch(() => null),
      api.teamProfile(result.team_b.team_id).catch(() => null),
    ]).then(([pa, pb]) => {
      if (cancelled) return;
      if (pa?.data) setProfileA(pa.data);
      if (pb?.data) setProfileB(pb.data);
    });
    return () => {
      cancelled = true;
    };
  }, [result?.team_a?.team_id, result?.team_b?.team_id]);

  const handleSwapTeams = () => {
    setTeamA(teamB);
    setTeamB(teamA);
    setKnownVeto([]);
  };

  const handleLockVetoStep = (mapName: string) => {
    if (!result) return;
    const timeline = result.veto_timeline || [];
    const nextIdx = knownVeto.length;
    if (nextIdx >= timeline.length) return;
    if (knownVeto.some((tok) => tok.split(":")[1] === mapName)) return;
    const nextAct = timeline[nextIdx].action.toLowerCase();
    const updated = [...knownVeto, `${nextAct}:${mapName}`];
    setKnownVeto(updated);
    runPredict(updated);
  };

  const resetVeto = () => {
    setKnownVeto([]);
    runPredict([]);
  };

  const p = getChartPalette(dark);

  const isBlockedLive = Boolean(result && result.prediction_mode === "blocked_live_inplay");
  const hasForecast = Boolean(result && !isBlockedLive && result.team_a && result.team_b && result.score_distribution);

  const scoreOption = hasForecast
    ? {
        tooltip: {
          trigger: "axis",
          valueFormatter: (val: number) => `${(val * 100).toFixed(1)}%`,
        },
        grid: { left: 42, right: 14, top: 18, bottom: 26 },
        xAxis: {
          type: "category" as const,
          data: Object.keys(result.score_distribution),
        },
        yAxis: {
          type: "value" as const,
          axisLabel: {
            formatter: (v: number) => `${Math.round(v * 100)}%`,
          },
        },
        series: [
          {
            type: "bar" as const,
            barMaxWidth: 34,
            data: Object.entries(result.score_distribution).map(([k, v]: [string, any]) => ({
              value: v,
              itemStyle: {
                borderRadius: [3, 3, 0, 0],
                color:
                  k.startsWith("2-") || k.startsWith("3-") || k === "1-0"
                    ? p.accent
                    : p.warn,
              },
            })),
          },
        ],
      }
    : {};

  const waterfallOption = hasForecast
    ? {
        tooltip: {
          trigger: "axis",
          valueFormatter: (val: number) => Number(val).toFixed(3),
        },
        grid: { left: 132, right: 20, top: 10, bottom: 20 },
        xAxis: { type: "value" as const },
        yAxis: {
          type: "category" as const,
          data: [...(result.feature_waterfall || [])]
            .reverse()
            .map((d: any) => d.feature),
        },
        series: [
          {
            type: "bar" as const,
            barMaxWidth: 16,
            data: [...(result.feature_waterfall || [])]
              .reverse()
              .map((d: any) => ({
                value: d.logit_contribution,
                itemStyle: {
                  color: d.logit_contribution >= 0 ? p.win : p.loss,
                },
              })),
          },
        ],
      }
    : {};

  const radarKeys = [
    ["macro_strength", "宏观实力"],
    ["recent_form", "近期状态"],
    ["map_pool_depth", "地图池深度"],
    ["roster_cohesion", "阵容稳定"],
    ["lan_provenness", "LAN表现"],
    ["readiness_meta", "赛前准备"],
  ];

  const radarOption = hasForecast
    ? {
        tooltip: {},
        legend: {
          data: [result.team_a.name, result.team_b.name],
          bottom: 0,
        },
        radar: {
          radius: "62%",
          indicator: radarKeys.map(([, label]) => ({ name: label, max: 100 })),
        },
        series: [
          {
            type: "radar" as const,
            data: [
              {
                value: radarKeys.map(([k]) => result.team_a.radar?.[k] ?? 50),
                name: result.team_a.name,
                itemStyle: { color: p.accent },
                areaStyle: { opacity: 0.16 },
              },
              {
                value: radarKeys.map(([k]) => result.team_b.radar?.[k] ?? 50),
                name: result.team_b.name,
                itemStyle: { color: p.warn },
                areaStyle: { opacity: 0.16 },
              },
            ],
          },
        ],
      }
    : {};

  const topDrivers = [...(result?.feature_waterfall || [])]
    .sort((a: any, b: any) => Math.abs(b.logit_contribution) - Math.abs(a.logit_contribution))
    .slice(0, 4);

  return (
    <div className="space-y-4">
      <Panel className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="选择战队 A"
              value={teamA}
              onChange={(e) => setTeamA(e.target.value)}
              className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-3 py-2 text-xs font-semibold"
            >
              {teams.map((t) => (
                <option key={t.team_id} value={t.canonical_name}>
                  {t.vrs_rank ? `#${t.vrs_rank} ` : ""}
                  {t.canonical_name}
                </option>
              ))}
            </select>
            <Button
              variant="ghost"
              size="xs"
              onClick={handleSwapTeams}
              title="交换双方 (A ↔ B)"
              aria-label="交换双方战队"
            >
              <ArrowLeftRight className="h-3.5 w-3.5" />
            </Button>
            <select
              aria-label="选择战队 B"
              value={teamB}
              onChange={(e) => setTeamB(e.target.value)}
              className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-3 py-2 text-xs font-semibold"
            >
              {teams.map((t) => (
                <option key={t.team_id} value={t.canonical_name}>
                  {t.vrs_rank ? `#${t.vrs_rank} ` : ""}
                  {t.canonical_name}
                </option>
              ))}
            </select>

            <div className="inline-flex items-center gap-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-0.5">
              {[1, 3, 5].map((bo) => (
                <button
                  key={bo}
                  type="button"
                  onClick={() => setBestOf(bo)}
                  className={`rounded-sm px-2.5 py-1 font-mono text-xs font-semibold transition-colors ${
                    bestOf === bo
                      ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                      : "text-[var(--text-muted)] hover:text-[var(--text-main)]"
                  }`}
                >
                  BO{bo}
                </button>
              ))}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <Button
              variant="ghost"
              size="sm"
              onClick={() => setShowAdvanced((v) => !v)}
            >
              {showAdvanced ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
              <span>高级设置</span>
            </Button>
            <Button variant="tactical" size="md" onClick={() => runPredict()} disabled={loading}>
              <Zap className="h-3.5 w-3.5" />
              {loading ? "推演中…" : "开始预测"}
            </Button>
          </div>
        </div>

        {showAdvanced && (
          <div className="motion-fade-in flex flex-wrap items-center gap-2.5 border-t border-[var(--border-subtle)] pt-3 text-xs">
            <label className="flex items-center gap-1.5 text-[var(--text-muted)]">
              <span>预测模型</span>
              <ModelSelect
                ariaLabel="选择预测模型"
                value={modelId}
                onChange={setModelId}
                className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2 py-1 text-[var(--text-main)]"
              />
            </label>
            <label className="flex items-center gap-1.5 text-[var(--text-muted)]">
              <span>BP 引擎</span>
              <select
                aria-label="BP模拟模式"
                value={vetoMode}
                onChange={(e) => setVetoMode(e.target.value as any)}
                className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2 py-1 text-[var(--text-main)]"
              >
                <option value="statistical">统计 BP（推荐）</option>
                <option value="heuristic">启发式 BP</option>
                <option value="ml_sequential">序列模型 BP</option>
              </select>
            </label>
            <label className="flex items-center gap-1.5 text-[var(--text-muted)]">
              <span>计算设备</span>
              <select
                aria-label="计算设备"
                value={device}
                onChange={(e) => setDevice(e.target.value as any)}
                className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2 py-1 font-mono text-[var(--text-main)]"
              >
                <option value="auto">自动 (auto)</option>
                <option value="cpu">CPU</option>
                <option value="cuda">GPU (CUDA · M8–M12)</option>
              </select>
            </label>
            {bestOf >= 5 && (
              <label className="flex items-center gap-1.5 text-[var(--text-muted)]">
                <span>胜者组图优</span>
                <select
                  aria-label="胜者组决赛地图优势"
                  value={wbAdv}
                  onChange={(e) => setWbAdv(Number(e.target.value))}
                  className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2 py-1 text-[var(--text-main)]"
                >
                  <option value={0}>无图差</option>
                  <option value={1}>A 队 1:0 先导</option>
                </select>
              </label>
            )}
            <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-2.5 py-1 text-[var(--text-secondary)]">
              <input
                type="checkbox"
                checked={withIntel}
                onChange={(e) => setWithIntel(e.target.checked)}
              />
              <span>应用突发情景调整</span>
            </label>
          </div>
        )}
      </Panel>

      {error && <ErrorBanner message={error} onRetry={() => runPredict()} />}

      {result?.data_health && result.data_health.freshness_status && result.data_health.freshness_status !== "FRESH" && (
        <div className="rounded-md border border-[var(--warn-border)] bg-[var(--warn-soft)] px-3 py-2 text-xs text-[var(--warn)]">
          数据健康度提醒 ({result.data_health.freshness_status})：
          {(result.data_health.warnings || []).join("；") || "部分源数据时效性需关注"}
        </div>
      )}

      {!result && loading && <SkeletonBlock className="h-44" />}

      {isBlockedLive && (
        <Panel className="border-[var(--warn-border)] bg-[var(--warn-soft)]">
          <div className="space-y-1.5 text-xs">
            <div className="flex items-center gap-2 font-semibold text-[var(--warn)]">
              <Badge tone="warn">进行中对局 · 禁用伪实时赔率</Badge>
              {result.series_id && <span className="font-mono text-[11px]">{result.series_id}</span>}
            </div>
            <p className="text-[var(--text-main)]">
              {result.message || "该比赛正在进行中且无经验证的局内实时状态流，系统按预测边界规则禁用伪实时胜率计算。"}
            </p>
          </div>
        </Panel>
      )}

      {hasForecast && (
        <>
          {/* Head-to-Head Matchup Banner */}
          <Panel>
            <div className="grid grid-cols-1 items-center gap-4 md:grid-cols-12">
              {/* Team A */}
              <div className="flex items-center gap-3 md:col-span-5">
                <EntityLogo
                  entityType="team"
                  entityId={result.team_a.team_id}
                  label={result.team_a.name}
                  size={52}
                />
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <EntityLink
                      entityType="team"
                      entityId={result.team_a.team_id}
                      label={result.team_a.name}
                      showLogo={false}
                      showPreview
                      className="text-base font-semibold"
                    />
                    {profileA?.basic_info?.vrs_rank && (
                      <Badge tone="accent">VRS #{profileA.basic_info.vrs_rank}</Badge>
                    )}
                  </div>
                  <div className="mt-0.5 font-mono text-[11px] text-[var(--text-muted)] tabular-nums">
                    Glicko {result.team_a.glicko_mu} · Core {result.team_a.core_id}
                  </div>
                </div>
                <div className="text-right font-mono text-2xl font-bold text-[var(--accent)] tabular-nums">
                  {(result.win_prob_a * 100).toFixed(1)}%
                </div>
              </div>

              {/* Center Meta */}
              <div className="flex flex-col items-center justify-center text-center text-xs tabular-nums md:col-span-2">
                <Badge>BO{result.best_of}</Badge>
                <div className="mt-1.5 text-[10px] text-[var(--text-muted)]">
                  95% 认知置信区间
                </div>
                <div className="font-mono text-[11px] font-medium text-[var(--text-main)]">
                  [{(result.epistemic_ci_95[0] * 100).toFixed(1)}%,{" "}
                  {(result.epistemic_ci_95[1] * 100).toFixed(1)}%]
                </div>
                {result.intel_applied && (
                  <div className="mt-1 text-[10px] text-[var(--warn)]">
                    情景调参基准 {(result.base_win_prob_a * 100).toFixed(1)}%
                  </div>
                )}
              </div>

              {/* Team B */}
              <div className="flex items-center justify-between gap-3 md:col-span-5">
                <div className="font-mono text-2xl font-bold text-[var(--warn)] tabular-nums">
                  {(result.win_prob_b * 100).toFixed(1)}%
                </div>
                <div className="min-w-0 flex-1 text-right">
                  <div className="flex flex-wrap items-center justify-end gap-2">
                    {profileB?.basic_info?.vrs_rank && (
                      <Badge tone="warn">VRS #{profileB.basic_info.vrs_rank}</Badge>
                    )}
                    <EntityLink
                      entityType="team"
                      entityId={result.team_b.team_id}
                      label={result.team_b.name}
                      showLogo={false}
                      showPreview
                      className="text-base font-semibold"
                    />
                  </div>
                  <div className="mt-0.5 font-mono text-[11px] text-[var(--text-muted)] tabular-nums">
                    Glicko {result.team_b.glicko_mu} · Core {result.team_b.core_id}
                  </div>
                </div>
                <EntityLogo
                  entityType="team"
                  entityId={result.team_b.team_id}
                  label={result.team_b.name}
                  size={52}
                />
              </div>
            </div>

            <div className="mt-3.5">
              <ProbBar probA={result.win_prob_a} height={10} showCenterTick />
            </div>

            {/* Lineups & Recent Form Strip */}
            <div className="mt-3.5 grid grid-cols-1 gap-3 border-t border-[var(--border-subtle)] pt-3 text-xs md:grid-cols-2">
              {[
                { prof: profileA, name: result.team_a.name, tone: "accent" as const },
                { prof: profileB, name: result.team_b.name, tone: "warn" as const },
              ].map((side, idx) => (
                <div
                  key={idx}
                  className="flex flex-wrap items-center justify-between gap-2 rounded-md bg-[var(--bg-inset)] px-3 py-2"
                >
                  <div className="flex flex-wrap items-center gap-1.5">
                    {(side.prof?.players || []).slice(0, 5).map((pl: any) => (
                      <button
                        key={pl.player_id}
                        type="button"
                        onClick={() => openPreview("player", pl.player_id)}
                        className="inline-flex items-center gap-1 rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-1.5 py-0.5 text-[11px] hover:border-[var(--accent)]"
                      >
                        <EntityLogo
                          entityType="player"
                          entityId={pl.player_id}
                          label={pl.handle}
                          size={16}
                        />
                        <span>{pl.handle}</span>
                      </button>
                    ))}
                  </div>
                  {side.prof?.recent_matches?.length > 0 && (
                    <div className="flex items-center gap-1">
                      <span className="text-[10px] text-[var(--text-muted)]">近5:</span>
                      {side.prof.recent_matches.slice(0, 5).map((rm: any) => {
                        const won = rm.winner_team_id === side.prof.team.team_id;
                        return (
                          <span
                            key={rm.series_id}
                            title={`${rm.team1_name} ${rm.team1_score}:${rm.team2_score} ${rm.team2_name}`}
                            className={`inline-flex h-4 w-4 items-center justify-center rounded-sm font-mono text-[10px] font-semibold ${
                              won
                                ? "bg-[var(--win-soft)] text-[var(--win)]"
                                : "bg-[var(--loss-soft)] text-[var(--loss)]"
                            }`}
                          >
                            {won ? "W" : "L"}
                          </span>
                        );
                      })}
                    </div>
                  )}
                </div>
              ))}
            </div>

            {/* Freshness & Key Basis Bar */}
            <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--text-muted)] tabular-nums">
              <div className="flex flex-wrap items-center gap-2">
                <span>
                  模型 <strong className="font-mono text-[var(--text-main)]">{result.model_id}</strong>
                </span>
                {meta?.freshness && (
                  <Badge tone={meta.freshness === "FRESH" ? "win" : "warn"}>
                    数据 {meta.freshness}
                  </Badge>
                )}
                {result.mr12_top_map && (
                  <span>
                    代表图 {result.mr12_top_map.map_name} MR12 期望:{" "}
                    <strong className="font-mono text-[var(--text-main)]">
                      {result.mr12_top_map.expected_rounds_a.toFixed(1)} :{" "}
                      {result.mr12_top_map.expected_rounds_b.toFixed(1)}
                    </strong>{" "}
                    (OT {(result.mr12_top_map.overtime_prob * 100).toFixed(1)}%)
                  </span>
                )}
              </div>
              <Button
                variant="ghost"
                size="xs"
                onClick={() => setShowDetails((s) => !s)}
              >
                {showDetails ? (
                  <>
                    <ChevronUp className="h-3.5 w-3.5" /> 收起模型详细依据
                  </>
                ) : (
                  <>
                    <ChevronDown className="h-3.5 w-3.5" /> 展开模型依据与雷达
                  </>
                )}
              </Button>
            </div>
          </Panel>

          {/* Interactive Map Pool & Veto Matrix + Score Distribution */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            <Panel className="lg:col-span-7">
              <SectionHeader
                title={`7 图胜率与交互 BP 矩阵 (点击锁定第 ${knownVeto.length + 1} 步)`}
                actions={
                  knownVeto.length > 0 && (
                    <Button variant="secondary" size="xs" onClick={resetVeto}>
                      <RotateCcw className="h-3 w-3" />
                      重置 BP ({knownVeto.length})
                    </Button>
                  )
                }
              />

              <div className="mb-3 flex flex-wrap gap-1.5 text-[11px]">
                {(result.veto_timeline || []).map((step: any) => (
                  <span
                    key={step.step}
                    className={`rounded-sm border px-2 py-0.5 font-mono ${
                      step.locked_map
                        ? "border-[var(--warn-border)] bg-[var(--warn-soft)] text-[var(--warn)]"
                        : "border-[var(--border-subtle)] bg-[var(--bg-inset)] text-[var(--text-muted)]"
                    }`}
                  >
                    {step.step}. {step.actor === "team_a" ? "A" : "B"} {step.action}
                    {step.locked_map ? `: ${step.locked_map}` : ""}
                  </span>
                ))}
              </div>

              <DataTableWrapper label="7张服役地图BP矩阵" maxHeightClass="max-h-96">
                <table className="text-left text-xs tabular-nums">
                  <thead>
                    <tr className="text-[11px] text-[var(--text-muted)]">
                      <th className="py-1.5 pr-2">地图</th>
                      <th className="py-1.5 px-2">双方胜率</th>
                      <th className="py-1.5 px-2">出场率</th>
                      <th className="py-1.5 px-2">A 首Ban</th>
                      <th className="py-1.5 px-2">B 首Ban</th>
                      <th className="py-1.5 pl-2 text-right">BP</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-subtle)]">
                    {(result.map_matrix || []).map((m: any) => {
                      const isLocked = knownVeto.some(
                        (tok) => tok.split(":")[1] === m.map_name
                      );
                      return (
                        <tr
                          key={m.map_name}
                          onClick={() => handleLockVetoStep(m.map_name)}
                          className={`cursor-pointer transition-colors hover:bg-[var(--bg-hover)] ${
                            isLocked ? "bg-[var(--warn-soft)]" : ""
                          }`}
                        >
                          <td className="py-2 pr-2">
                            <div className="flex items-center gap-2 font-medium">
                              <EntityLogo
                                entityType="map_cover"
                                entityId={m.map_name}
                                label={m.map_name}
                                size={22}
                              />
                              <span>{m.map_name}</span>
                            </div>
                          </td>
                          <td className="py-2 px-2">
                            <div className="flex items-center gap-2">
                              <span
                                className={`w-11 font-mono font-semibold ${
                                  m.p_win_a >= 0.5 ? "text-[var(--win)]" : "text-[var(--loss)]"
                                }`}
                              >
                                {(m.p_win_a * 100).toFixed(1)}%
                              </span>
                              <div className="hidden w-16 sm:block">
                                <ProbBar probA={m.p_win_a} height={5} />
                              </div>
                            </div>
                          </td>
                          <td className="py-2 px-2 font-mono text-[var(--accent)]">
                            {(m.p_play * 100).toFixed(1)}%
                          </td>
                          <td className="py-2 px-2 text-[var(--text-secondary)]">
                            <span>{(m.ban_prob_a * 100).toFixed(0)}%</span>
                            <span className="ml-1 text-[10px] text-[var(--text-muted)]">
                              n={m.team_a_played}
                            </span>
                            {m.team_a_perma_ban && (
                              <Badge tone="loss" className="ml-1">
                                PERMA
                              </Badge>
                            )}
                          </td>
                          <td className="py-2 px-2 text-[var(--text-secondary)]">
                            <span>{(m.ban_prob_b * 100).toFixed(0)}%</span>
                            <span className="ml-1 text-[10px] text-[var(--text-muted)]">
                              n={m.team_b_played}
                            </span>
                            {m.team_b_perma_ban && (
                              <Badge tone="loss" className="ml-1">
                                PERMA
                              </Badge>
                            )}
                          </td>
                          <td className="py-2 pl-2 text-right">
                            {isLocked ? (
                              <Lock className="ml-auto h-3.5 w-3.5 text-[var(--warn)]" />
                            ) : (
                              <span className="text-[10px] text-[var(--text-muted)]">
                                锁定
                              </span>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </DataTableWrapper>
            </Panel>

            <div className="space-y-4 lg:col-span-5">
              <Panel>
                <SectionHeader title={`系列赛比分概率分布 (BO${result.best_of})`} />
                <EChartBox option={scoreOption} height={195} dark={dark} />
              </Panel>

              <Panel>
                <SectionHeader title="主要预测依据摘要" />
                <div className="space-y-1.5 text-xs tabular-nums">
                  {topDrivers.map((d: any) => (
                    <div
                      key={d.feature}
                      className="flex items-center justify-between rounded-sm bg-[var(--bg-inset)] px-2.5 py-1.5"
                    >
                      <span className="text-[var(--text-secondary)]">{d.feature}</span>
                      <span
                        className={`font-mono font-semibold ${
                          d.logit_contribution >= 0
                            ? "text-[var(--win)]"
                            : "text-[var(--loss)]"
                        }`}
                      >
                        {d.logit_contribution >= 0 ? "+" : ""}
                        {Number(d.logit_contribution).toFixed(3)} logit
                      </span>
                    </div>
                  ))}
                </div>
              </Panel>
            </div>
          </div>

          {/* Progressive Disclosure Details */}
          {showDetails && (
            <div className="motion-fade-in space-y-4">
              <Panel>
                <SectionHeader title="多模型口径对比" />
                <div className="flex flex-wrap gap-2 text-xs tabular-nums">
                  {(result.model_comparison || []).map((mc: any) => (
                    <div
                      key={mc.model_id}
                      className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-3 py-1.5"
                    >
                      <span className="font-mono text-[var(--text-muted)]">
                        {mc.model_id}:{" "}
                      </span>
                      <strong className="font-mono text-[var(--text-main)]">
                        {(mc.win_prob_a * 100).toFixed(1)}%
                      </strong>
                    </div>
                  ))}
                </div>
              </Panel>

              <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                <Panel>
                  <SectionHeader title="特征贡献度瀑布图 (Logit Attribution)" />
                  <EChartBox option={waterfallOption} height={260} dark={dark} />
                </Panel>
                <Panel>
                  <SectionHeader title="六维竞技能力雷达对比" />
                  <EChartBox option={radarOption} height={260} dark={dark} />
                </Panel>
              </div>
            </div>
          )}

          {result.h2h_analysis && (
            <H2HAnalysisPanel
              h2h={result.h2h_analysis}
              teamAName={result.team_a.name}
              teamBName={result.team_b.name}
              dark={dark}
            />
          )}
        </>
      )}
    </div>
  );
}
