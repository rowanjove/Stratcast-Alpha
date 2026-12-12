import { useEffect, useMemo, useState } from "react";
import {
  ArrowRight,
  Award,
  Calendar,
  Cpu,
  History,
  Layers,
  Play,
  Radio,
  RefreshCw,
  Swords,
  Wifi,
  WifiOff,
} from "lucide-react";
import { api } from "../api/client";
import { EntityLogo } from "../components/EntityLogo";
import { LiveMatchCard } from "../components/LiveMatchCard";
import {
  Badge,
  Button,
  EmptyState,
  ErrorBanner,
  Panel,
  SectionHeader,
  SkeletonBlock,
} from "../components/ui/Primitives";
import { useLiveData } from "../context/LiveDataContext";
import { useNav } from "../context/NavigationContext";

const VERIFY_BADGE: Record<string, { label: string; tone: "win" | "accent" | "warn" | "loss" }> = {
  official: { label: "官方确认", tone: "win" },
  reliable_third_party: { label: "可靠源", tone: "accent" },
  unconfirmed: { label: "待确认", tone: "warn" },
  conflict: { label: "来源冲突", tone: "loss" },
};

export function HomeWorkbench() {
  const { navigateTo, lastResume, recordLastResume } = useNav();
  const {
    liveMatches,
    timeline,
    sseConnected,
    networkOnline,
    syncingDomains,
    changedSeriesIds,
    dataVersion,
    triggerSync,
  } = useLiveData();

  const [events, setEvents] = useState<any[]>([]);
  const [teams, setTeams] = useState<any[]>([]);
  const [sheets, setSheets] = useState<any[]>([]);
  const [customTournaments, setCustomTournaments] = useState<any[]>([]);
  const [champion, setChampion] = useState<any>(null);
  const [gpuInfo, setGpuInfo] = useState<any>(null);
  const [health, setHealth] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [quickA, setQuickA] = useState("Team Vitality");
  const [quickB, setQuickB] = useState("MOUZ");
  const [quickBo, setQuickBo] = useState(3);

  const loadData = () => {
    setError(null);
    Promise.all([
      api.events(),
      api.teams("", 40),
      api.predictionsOverview().catch(() => null),
      api.modelRegistry().catch(() => null),
      api.gpuStatus(false).catch(() => null),
      api.health().catch(() => null),
    ])
      .then(([evRes, tRes, ovRes, regRes, gpuRes, hRes]) => {
        setEvents(evRes.data?.events || []);
        const tList = tRes.data?.teams || [];
        setTeams(tList);
        if (tList.length >= 2) {
          setQuickA((prev) =>
            tList.some((x: any) => x.canonical_name === prev) ? prev : tList[0].canonical_name
          );
          setQuickB((prev) =>
            tList.some((x: any) => x.canonical_name === prev) ? prev : tList[1].canonical_name
          );
        }
        setSheets(ovRes?.data?.pickem_sheets || []);
        setCustomTournaments(ovRes?.data?.custom_tournaments || []);
        setChampion(regRes?.data?.champion || null);
        setGpuInfo(gpuRes?.data || null);
        setHealth(hRes?.meta || null);
      })
      .catch((e) => setError(e.message || "加载首页工作台失败"))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    loadData();
  }, [dataVersion]);

  const activeLiveMatches = useMemo(
    () =>
      liveMatches.filter((m) =>
        ["live", "paused", "map_break", "starting_soon"].includes(m.live_status)
      ),
    [liveMatches]
  );

  const upcomingMatches = useMemo(
    () =>
      liveMatches
        .filter((m) => ["upcoming", "delayed"].includes(m.live_status))
        .slice(0, 6),
    [liveMatches]
  );

  const recentFinished = useMemo(
    () =>
      liveMatches
        .filter((m) => ["finished", "forfeit"].includes(m.live_status))
        .slice(0, 4),
    [liveMatches]
  );

  const spotlightEvent = useMemo(() => {
    const ongoing = events.find((e) => e.status === "ongoing");
    const upcoming = events.find((e) => e.status === "upcoming");
    return ongoing || upcoming || events[0] || null;
  }, [events]);

  const spotlightStage = useMemo(() => {
    if (!spotlightEvent) return null;
    const stages = spotlightEvent.stages || [];
    return (
      stages.find((s: any) => s.status === "ongoing") ||
      stages.find((s: any) => s.stage_type === "swiss" && s.seeds_count === 16) ||
      stages[0] ||
      null
    );
  }, [spotlightEvent]);

  const isSyncingLive = syncingDomains.includes("live") || syncingDomains.includes("all");

  const startQuickPredict = () => {
    if (!quickA || !quickB || quickA === quickB) return;
    const targetRoute = {
      tab: "predict" as const,
      subTab: "match",
      payload: { teamA: quickA, teamB: quickB, bestOf: quickBo },
    };
    recordLastResume({
      kind: "match",
      label: `${quickA} vs ${quickB} (BO${quickBo})`,
      route: targetRoute,
    });
    navigateTo(targetRoute);
  };

  if (loading) {
    return (
      <div className="space-y-4">
        <SkeletonBlock className="h-36" />
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <SkeletonBlock className="h-64 lg:col-span-8" />
          <SkeletonBlock className="h-64 lg:col-span-4" />
        </div>
      </div>
    );
  }

  const deviceLabel = gpuInfo?.cuda_available
    ? `GPU · ${gpuInfo.device_name || "CUDA"}`
    : "CPU 本地计算";

  return (
    <div className="motion-page-in space-y-4">
      {error && <ErrorBanner message={error} onRetry={loadData} />}

      {/* PRIORITY 1: LIVE MATCHES + FEATURED TOURNAMENT */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="space-y-3 lg:col-span-8">
          <Panel className="border-t-2 border-t-[var(--accent)]">
            <SectionHeader
              title={
                <span className="inline-flex items-center gap-2">
                  <Radio className="h-3.5 w-3.5 text-[var(--live)]" />
                  <span>正在进行与今日焦点赛况</span>
                </span>
              }
              meta={`${activeLiveMatches.length} 场活跃 · ${upcomingMatches.length} 场待开赛`}
              actions={
                <div className="flex items-center gap-1.5">
                  <Button
                    variant="secondary"
                    size="xs"
                    disabled={isSyncingLive}
                    onClick={() => triggerSync("live")}
                  >
                    <RefreshCw className={`h-3 w-3 ${isSyncingLive ? "motion-spin" : ""}`} />
                    <span>{isSyncingLive ? "同步中…" : "刷新比分"}</span>
                  </Button>
                  <Button
                    variant="ghost"
                    size="xs"
                    onClick={() => navigateTo({ tab: "events", subTab: "live" })}
                  >
                    <span>全部赛事</span>
                    <ArrowRight className="h-3 w-3" />
                  </Button>
                </div>
              }
            />

            {activeLiveMatches.length > 0 ? (
              <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
                {activeLiveMatches.slice(0, 4).map((m) => (
                  <LiveMatchCard
                    key={m.series_id}
                    match={m}
                    compact
                    flashTimestamp={changedSeriesIds[m.series_id]}
                    onPredict={(match) =>
                      navigateTo({
                        tab: "predict",
                        subTab: "match",
                        payload: {
                          teamA: match.team1_name,
                          teamB: match.team2_name,
                          bestOf: match.best_of,
                          eventId: match.tournament_id,
                          seriesId: match.series_id,
                        },
                      })
                    }
                    onInspect={(match) =>
                      navigateTo({
                        tab: "events",
                        subTab: "live",
                        entityId: match.tournament_id,
                        subId: match.series_id,
                      })
                    }
                  />
                ))}
              </div>
            ) : upcomingMatches.length > 0 ? (
              <div className="space-y-2.5">
                <div className="flex items-center justify-between rounded-sm bg-[var(--bg-inset)] px-3 py-1.5 text-[11px] text-[var(--text-muted)]">
                  <span>当前无正在进行中的职业比赛，以下为最近即将开赛对局：</span>
                </div>
                <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
                  {upcomingMatches.slice(0, 4).map((m) => (
                    <LiveMatchCard
                      key={m.series_id}
                      match={m}
                      compact
                      onPredict={(match) =>
                        navigateTo({
                          tab: "predict",
                          subTab: "match",
                          payload: {
                            teamA: match.team1_name,
                            teamB: match.team2_name,
                            bestOf: match.best_of,
                            eventId: match.tournament_id,
                            seriesId: match.series_id,
                          },
                        })
                      }
                      onInspect={(match) =>
                        navigateTo({
                          tab: "events",
                          subTab: "upcoming",
                          entityId: match.tournament_id,
                          subId: match.series_id,
                        })
                      }
                    />
                  ))}
                </div>
              </div>
            ) : recentFinished.length > 0 ? (
              <div className="space-y-2">
                <div className="rounded-sm bg-[var(--bg-inset)] px-3 py-1.5 text-[11px] text-[var(--text-muted)]">
                  今日暂无未开赛对局，展示最近已确认赛果（历史赛果不可普通预测）：
                </div>
                <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
                  {recentFinished.slice(0, 4).map((m) => (
                    <LiveMatchCard
                      key={m.series_id}
                      match={m}
                      compact
                      onInspect={(match) =>
                        navigateTo({
                          tab: "events",
                          subTab: "finished",
                          entityId: match.tournament_id,
                          subId: match.series_id,
                        })
                      }
                    />
                  ))}
                </div>
              </div>
            ) : (
              <EmptyState
                title="暂无活跃赛事赛程"
                description="点击右上角刷新最新赛果，或直接创建自定义赛事开始预测。"
                action={
                  <Button variant="primary" size="sm" onClick={() => triggerSync("live")}>
                    同步实时赛程
                  </Button>
                }
              />
            )}
          </Panel>

          {/* Featured Ongoing / Upcoming Tournament Card */}
          {spotlightEvent && (
            <Panel className="border-l-2 border-l-[var(--accent)]">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex min-w-0 items-center gap-3">
                  <EntityLogo
                    entityType="event"
                    entityId={spotlightEvent.tournament_id}
                    label={spotlightEvent.name}
                    size={42}
                  />
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <Badge
                        tone={
                          spotlightEvent.status === "ongoing"
                            ? "live"
                            : spotlightEvent.status === "upcoming"
                            ? "accent"
                            : "neutral"
                        }
                      >
                        {spotlightEvent.status === "ongoing"
                          ? "进行中重点赛事"
                          : spotlightEvent.status === "upcoming"
                          ? "即将开赛"
                          : "近期赛事"}
                      </Badge>
                      <Badge tone="accent">{spotlightEvent.tier}-Tier</Badge>
                      <Badge>{spotlightEvent.environment}</Badge>
                    </div>
                    <div className="mt-1 truncate text-sm font-semibold text-[var(--text-main)]">
                      {spotlightEvent.name}
                    </div>
                    <div className="mt-0.5 flex flex-wrap items-center gap-2.5 text-[11px] text-[var(--text-muted)] tabular-nums">
                      <span className="inline-flex items-center gap-1">
                        <Calendar className="h-3 w-3" />
                        {spotlightEvent.start_date_utc?.slice(0, 10)} →{" "}
                        {spotlightEvent.end_date_utc?.slice(0, 10) || "TBD"}
                      </span>
                      {spotlightStage && <span>当前阶段: {spotlightStage.stage_name}</span>}
                    </div>
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <Button
                    variant="secondary"
                    size="sm"
                    onClick={() =>
                      navigateTo({
                        tab: "events",
                        entityId: spotlightEvent.tournament_id,
                      })
                    }
                  >
                    赛事赛程
                  </Button>
                  {spotlightEvent.status !== "completed" && (
                    <Button
                      variant="tactical"
                      size="sm"
                      onClick={() =>
                        navigateTo({
                          tab: "predict",
                          subTab: "tournament",
                          entityId: spotlightEvent.tournament_id,
                          subId: spotlightStage?.stage_id,
                        })
                      }
                    >
                      <Play className="h-3.5 w-3.5" /> 推演剩余赛程
                    </Button>
                  )}
                  {spotlightStage && (
                    <Button
                      variant="accent"
                      size="sm"
                      onClick={() =>
                        navigateTo({
                          tab: "pickem",
                          entityId: spotlightEvent.tournament_id,
                          subId: spotlightStage.stage_id,
                        })
                      }
                    >
                      <Award className="h-3.5 w-3.5" /> Major Pick&apos;Em
                    </Button>
                  )}
                </div>
              </div>
            </Panel>
          )}
        </div>

        {/* PRIORITY 2: INSTANT PREDICTION & CORE TASK LAUNCHPAD */}
        <div className="space-y-3 lg:col-span-4">
          <Panel>
            <SectionHeader
              title="快速单场预测"
              meta="10 秒出结果"
            />
            <div className="space-y-2.5 text-xs">
              <div className="grid grid-cols-1 gap-2">
                <select
                  aria-label="选择战队 A"
                  value={quickA}
                  onChange={(e) => setQuickA(e.target.value)}
                  className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2.5 py-2 text-xs font-medium"
                >
                  {teams.map((t) => (
                    <option key={t.team_id} value={t.canonical_name}>
                      {t.vrs_rank ? `#${t.vrs_rank} ` : ""}
                      {t.canonical_name}
                    </option>
                  ))}
                </select>
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-[10px] uppercase tracking-widest text-[var(--text-muted)]">
                    VS
                  </span>
                  <div className="flex items-center gap-1">
                    {[1, 3, 5].map((bo) => (
                      <button
                        key={bo}
                        type="button"
                        onClick={() => setQuickBo(bo)}
                        className={`rounded-sm border px-2 py-0.5 font-mono text-[11px] font-semibold transition-colors ${
                          quickBo === bo
                            ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                            : "border-[var(--border-subtle)] bg-[var(--bg-inset)] text-[var(--text-muted)] hover:text-[var(--text-main)]"
                        }`}
                      >
                        BO{bo}
                      </button>
                    ))}
                  </div>
                </div>
                <select
                  aria-label="选择战队 B"
                  value={quickB}
                  onChange={(e) => setQuickB(e.target.value)}
                  className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2.5 py-2 text-xs font-medium"
                >
                  {teams.map((t) => (
                    <option key={t.team_id} value={t.canonical_name}>
                      {t.vrs_rank ? `#${t.vrs_rank} ` : ""}
                      {t.canonical_name}
                    </option>
                  ))}
                </select>
              </div>
              <Button
                variant="tactical"
                size="md"
                className="w-full"
                disabled={!quickA || !quickB || quickA === quickB}
                onClick={startQuickPredict}
              >
                <Swords className="h-3.5 w-3.5" /> 开始预测胜率与地图对抗
              </Button>
            </div>
          </Panel>

          <Panel>
            <SectionHeader title="常用工作流入口" />
            <div className="grid grid-cols-1 gap-2">
              <button
                type="button"
                onClick={() => navigateTo({ tab: "sandbox" })}
                className="card-interactive flex items-center justify-between rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-3 py-2.5 text-left hover:border-[var(--accent)]"
              >
                <div className="flex items-center gap-2.5">
                  <Layers className="h-4 w-4 text-[var(--ct)]" />
                  <div>
                    <div className="text-xs font-semibold text-[var(--text-main)]">创建自定义赛事</div>
                    <div className="text-[11px] text-[var(--text-muted)]">
                      6 步向导搭建瑞士轮、单败或双败模拟
                    </div>
                  </div>
                </div>
                <ArrowRight className="h-3.5 w-3.5 text-[var(--text-muted)]" />
              </button>

              <button
                type="button"
                onClick={() => navigateTo({ tab: "pickem" })}
                className="card-interactive flex items-center justify-between rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-3 py-2.5 text-left hover:border-[var(--accent)]"
              >
                <div className="flex items-center gap-2.5">
                  <Award className="h-4 w-4 text-[var(--accent)]" />
                  <div>
                    <div className="text-xs font-semibold text-[var(--text-main)]">Major Pick&apos;Em 作业</div>
                    <div className="text-[11px] text-[var(--text-muted)]">
                      Logo 拖拽摆放 · 实时评估通过率与替换建议
                    </div>
                  </div>
                </div>
                <ArrowRight className="h-3.5 w-3.5 text-[var(--text-muted)]" />
              </button>

              {lastResume && (
                <button
                  type="button"
                  onClick={() => navigateTo(lastResume.route)}
                  className="card-interactive flex items-center justify-between rounded-md border border-[var(--accent-border)] bg-[var(--accent-soft)] px-3 py-2 text-left"
                >
                  <div className="flex min-w-0 items-center gap-2.5">
                    <History className="h-4 w-4 shrink-0 text-[var(--accent)]" />
                    <div className="min-w-0">
                      <div className="text-[11px] font-semibold text-[var(--accent)]">继续上次预测</div>
                      <div className="truncate text-xs text-[var(--text-main)]">{lastResume.label}</div>
                    </div>
                  </div>
                  <ArrowRight className="h-3.5 w-3.5 shrink-0 text-[var(--accent)]" />
                </button>
              )}
            </div>
          </Panel>
        </div>
      </div>

      {/* PRIORITY 3: INTEL TIMELINE + SAVED PREDICTIONS */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <Panel className="lg:col-span-7">
          <SectionHeader
            title="最新竞技情报与阵容变动"
            meta={`${timeline.length} 条动态`}
            actions={
              <Button
                variant="ghost"
                size="xs"
                onClick={() => navigateTo({ tab: "data_center", subTab: "timeline" })}
              >
                全部情报 <ArrowRight className="h-3 w-3" />
              </Button>
            }
          />
          {timeline.length === 0 ? (
            <div className="py-6 text-center text-xs text-[var(--text-muted)]">
              暂无最新竞技情报动态。
            </div>
          ) : (
            <div className="space-y-1.5">
              {timeline.slice(0, 6).map((ev) => {
                const vb = VERIFY_BADGE[ev.verification_status] || VERIFY_BADGE.official;
                return (
                  <div
                    key={ev.event_id}
                    className="flex items-start justify-between gap-3 rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-3 py-2 text-xs"
                  >
                    <div className="min-w-0 space-y-0.5">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <Badge tone={vb.tone}>{vb.label}</Badge>
                        <span className="font-medium text-[var(--text-main)]">{ev.title}</span>
                      </div>
                      <p className="line-clamp-1 text-[11px] text-[var(--text-muted)]">{ev.summary}</p>
                    </div>
                    <span className="shrink-0 font-mono text-[10px] text-[var(--text-muted)] tabular-nums">
                      {String(ev.published_at_utc || "").slice(5, 16).replace("T", " ")}
                    </span>
                  </div>
                );
              })}
            </div>
          )}
        </Panel>

        <Panel className="lg:col-span-5">
          <SectionHeader
            title="我保存的作业与赛事沙盒"
            meta={`${sheets.length + customTournaments.length} 项`}
            actions={
              <Button
                variant="ghost"
                size="xs"
                onClick={() => navigateTo({ tab: "predict", subTab: "saved" })}
              >
                查看全部 <ArrowRight className="h-3 w-3" />
              </Button>
            }
          />
          {sheets.length === 0 && customTournaments.length === 0 ? (
            <EmptyState
              title="尚未保存作业或自定义赛事"
              description="在 Major Pick'Em 或赛事沙盒中保存你的预测方案后，将在此一键直达。"
            />
          ) : (
            <div className="space-y-2 text-xs">
              {sheets.slice(0, 3).map((sh) => (
                <button
                  key={sh.sheet_id}
                  type="button"
                  onClick={() =>
                    navigateTo({
                      tab: "pickem",
                      entityId: sh.tournament_id,
                      subId: sh.stage_id,
                    })
                  }
                  className="flex w-full items-center justify-between rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-3 py-2 text-left hover:border-[var(--accent)]"
                >
                  <div className="min-w-0">
                    <div className="truncate font-medium text-[var(--text-main)]">{sh.name}</div>
                    <div className="text-[11px] text-[var(--text-muted)]">
                      Pick&apos;Em 作业 · 更新于 {String(sh.updated_at_utc || "").slice(0, 10)}
                    </div>
                  </div>
                  <Badge tone="accent">Pick&apos;Em</Badge>
                </button>
              ))}
              {customTournaments.slice(0, 3).map((ct) => (
                <button
                  key={ct.tournament_id}
                  type="button"
                  onClick={() => navigateTo({ tab: "sandbox", entityId: ct.tournament_id })}
                  className="flex w-full items-center justify-between rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-3 py-2 text-left hover:border-[var(--accent)]"
                >
                  <div className="min-w-0">
                    <div className="truncate font-medium text-[var(--text-main)]">{ct.name}</div>
                    <div className="text-[11px] text-[var(--text-muted)]">
                      自定义赛事 · 更新于 {String(ct.updated_at_utc || "").slice(0, 10)}
                    </div>
                  </div>
                  <Badge tone="ct">沙盒</Badge>
                </button>
              ))}
            </div>
          )}
        </Panel>
      </div>

      {/* BOTTOM COMPACT STATUS STRIP */}
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-3.5 py-2 text-[11px] text-[var(--text-muted)]">
        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={() => navigateTo({ tab: "data_center" })}
            className="inline-flex items-center gap-1.5 hover:text-[var(--text-main)]"
          >
            <span
              className={`h-2 w-2 rounded-full ${
                health?.freshness === "FRESH" ? "bg-[var(--win)]" : "bg-[var(--warn)]"
              }`}
            />
            <span>数据状态：{health?.freshness || "FRESH"}</span>
            {health?.data_cutoff_utc && (
              <span className="font-mono opacity-80">({health.data_cutoff_utc.slice(0, 16)}Z)</span>
            )}
          </button>
          <span className="opacity-30">|</span>
          <span className="inline-flex items-center gap-1">
            <Cpu className="h-3 w-3 text-[var(--accent)]" />
            正式模型：{champion?.model_id || "M5_SymLogit"} · {deviceLabel}
          </span>
        </div>

        <div className="flex items-center gap-2 font-mono">
          {networkOnline && sseConnected ? (
            <span className="inline-flex items-center gap-1 text-[var(--win)]">
              <Wifi className="h-3 w-3" /> 实时通道已连接
            </span>
          ) : (
            <span className="inline-flex items-center gap-1 text-[var(--warn)]">
              <WifiOff className="h-3 w-3" /> {networkOnline ? "重连实时通道…" : "离线降级模式"}
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
