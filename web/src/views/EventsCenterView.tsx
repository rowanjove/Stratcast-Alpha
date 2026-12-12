import { useEffect, useMemo, useState } from "react";
import {
  Award,
  Calendar,
  Play,
  Radio,
  RefreshCw,
  Star,
  Swords,
  X,
} from "lucide-react";
import { api } from "../api/client";
import { EntityLogo } from "../components/EntityLogo";
import { LiveMatchCard } from "../components/LiveMatchCard";
import {
  Badge,
  Button,
  EmptyState,
  ErrorBanner,
  PageHeader,
  Panel,
  SectionHeader,
  SegmentedControl,
  SkeletonBlock,
} from "../components/ui/Primitives";
import { useLiveData } from "../context/LiveDataContext";
import { useNav } from "../context/NavigationContext";

export function EventsCenterView() {
  const { route, navigateTo } = useNav();
  const { changedSeriesIds, syncingDomains, dataVersion, triggerSync } = useLiveData();

  const [statusTab, setStatusTab] = useState<"live" | "upcoming" | "finished">(
    (route.subTab as any) === "upcoming" || (route.subTab as any) === "finished"
      ? (route.subTab as any)
      : "live"
  );
  const [dateFilter, setDateFilter] = useState<string>("all");
  const [customDate, setCustomDate] = useState<string>("");
  const [tierFilter, setTierFilter] = useState<string>("all");
  const [followedOnly, setFollowedOnly] = useState<boolean>(
    Boolean(route.payload?.followedOnly)
  );
  const [selectedEventId, setSelectedEventId] = useState<string>(route.entityId || "");

  const [matches, setMatches] = useState<any[]>([]);
  const [events, setEvents] = useState<any[]>([]);
  const [favorites, setFavorites] = useState<Set<string>>(new Set());
  const [inspectedMatch, setInspectedMatch] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [refreshingEventId, setRefreshingEventId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (route.subTab === "live" || route.subTab === "upcoming" || route.subTab === "finished") {
      setStatusTab(route.subTab);
    }
    if (route.entityId) setSelectedEventId(route.entityId);
    if (route.payload?.followedOnly !== undefined) {
      setFollowedOnly(Boolean(route.payload.followedOnly));
    }
  }, [route.subTab, route.entityId, route.payload]);

  const loadData = () => {
    setError(null);
    const activeDate = dateFilter === "custom" ? customDate : dateFilter === "all" ? undefined : dateFilter;
    Promise.all([
      api.liveMatches({
        status: statusTab,
        tournament_id: selectedEventId || undefined,
        date_filter: activeDate || undefined,
        tier: tierFilter === "all" ? undefined : tierFilter,
        followed_only: followedOnly,
        limit: 120,
      }),
      api.events(),
      api.favorites().catch(() => null),
    ])
      .then(([mRes, evRes, favRes]) => {
        const list = mRes.data?.matches || [];
        setMatches(list);
        setEvents(evRes.data?.events || []);
        const favSet = new Set<string>();
        for (const f of favRes?.data?.favorites || []) {
          if (f.entity_type === "event") favSet.add(f.entity_id);
        }
        setFavorites(favSet);
        if (route.subId) {
          const found = list.find((x: any) => x.series_id === route.subId);
          if (found) setInspectedMatch(found);
        }
      })
      .catch((e) => setError(e.message || "加载赛事中心失败"))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    loadData();
  }, [statusTab, dateFilter, customDate, tierFilter, followedOnly, selectedEventId, dataVersion]);

  const toggleFollowEvent = async (tournamentId: string) => {
    const isFav = favorites.has(tournamentId);
    try {
      await api.setFavorite("event", tournamentId, !isFav);
      setFavorites((prev) => {
        const next = new Set(prev);
        if (isFav) next.delete(tournamentId);
        else next.add(tournamentId);
        return next;
      });
    } catch {
      // ignore
    }
  };

  const handleRefreshSingleEvent = async (tournamentId: string) => {
    setRefreshingEventId(tournamentId);
    try {
      await api.refreshEvent(tournamentId);
      loadData();
    } finally {
      setRefreshingEventId(null);
    }
  };

  const filteredEvents = useMemo(() => {
    return events.filter((e) => {
      if (tierFilter !== "all" && e.tier !== tierFilter) return false;
      if (followedOnly && !favorites.has(e.tournament_id)) return false;
      if (statusTab === "live") return e.status === "ongoing" || e.status === "upcoming";
      if (statusTab === "upcoming") return e.status === "upcoming" || e.status === "ongoing";
      return e.status === "completed";
    });
  }, [events, tierFilter, followedOnly, favorites, statusTab]);

  const selectedEventObj = useMemo(
    () => events.find((e) => e.tournament_id === selectedEventId) || null,
    [events, selectedEventId]
  );

  const isSyncing = syncingDomains.includes("live") || syncingDomains.includes("events");

  return (
    <div className="motion-page-in space-y-4">
      <PageHeader
        title="赛事中心"
        subtitle="实时比分追踪、赛程日历与阶段晋级监控；仅未开始比赛提供预测入口，已结束比赛展示确认赛果与地图统计。"
        actions={
          <div className="flex flex-wrap items-center gap-2">
            <Button
              variant="secondary"
              size="sm"
              disabled={isSyncing}
              onClick={() => triggerSync("live", selectedEventId || undefined)}
            >
              <RefreshCw className={`h-3.5 w-3.5 ${isSyncing ? "motion-spin" : ""}`} />
              <span>{isSyncing ? "正在同步…" : "刷新实时比分"}</span>
            </Button>
            <Button
              variant="tactical"
              size="sm"
              onClick={() => navigateTo({ tab: "sandbox" })}
            >
              新建自定义赛事
            </Button>
          </div>
        }
      />

      {error && <ErrorBanner message={error} onRetry={loadData} />}

      {/* Top Status & Filter Control Bar */}
      <Panel className="flex flex-wrap items-center justify-between gap-2.5 p-2.5">
        <SegmentedControl
          value={statusTab}
          onChange={(v) => {
            setStatusTab(v);
            setInspectedMatch(null);
          }}
          options={[
            {
              value: "live",
              label: (
                <span className="inline-flex items-center gap-1.5">
                  <Radio className="h-3 w-3 text-[var(--live)]" /> 正在进行
                </span>
              ),
            },
            { value: "upcoming", label: "即将开始" },
            { value: "finished", label: "已结束" },
          ]}
        />

        <div className="flex flex-wrap items-center gap-1.5 text-xs">
          {[
            { id: "all", label: "全部日期" },
            { id: "today", label: "今日" },
            { id: "tomorrow", label: "明日" },
            { id: "week", label: "本周" },
          ].map((d) => (
            <button
              key={d.id}
              type="button"
              onClick={() => setDateFilter(d.id)}
              className={`rounded-sm border px-2 py-1 text-[11px] font-medium transition-colors ${
                dateFilter === d.id
                  ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                  : "border-[var(--border-subtle)] bg-[var(--bg-inset)] text-[var(--text-secondary)] hover:text-[var(--text-main)]"
              }`}
            >
              {d.label}
            </button>
          ))}

          <input
            type="date"
            aria-label="自定义日期筛选"
            value={customDate}
            onChange={(e) => {
              setCustomDate(e.target.value);
              setDateFilter(e.target.value ? "custom" : "all");
            }}
            className="rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-2 py-0.5 font-mono text-[11px] text-[var(--text-secondary)]"
          />

          <select
            aria-label="赛事等级筛选"
            value={tierFilter}
            onChange={(e) => setTierFilter(e.target.value)}
            className="rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-2 py-1 text-[11px]"
          >
            <option value="all">全部等级 (默认 S/A)</option>
            <option value="S">仅 S-Tier</option>
            <option value="A">仅 A-Tier</option>
            <option value="B">仅 B-Tier</option>
          </select>

          <button
            type="button"
            onClick={() => setFollowedOnly((v) => !v)}
            className={`inline-flex items-center gap-1 rounded-sm border px-2 py-1 text-[11px] font-medium transition-colors ${
              followedOnly
                ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                : "border-[var(--border-subtle)] bg-[var(--bg-inset)] text-[var(--text-secondary)]"
            }`}
          >
            <Star className={`h-3 w-3 ${followedOnly ? "fill-current" : ""}`} />
            关注
          </button>
        </div>
      </Panel>

      {/* Main Broadcast Grid: Event Directory + Match Stream + Optional Inspector */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {/* Left: Tournament Directory */}
        <Panel className="lg:col-span-4">
          <SectionHeader
            title="赛事目录"
            meta={`${filteredEvents.length} 项`}
            actions={
              selectedEventId ? (
                <Button variant="ghost" size="xs" onClick={() => setSelectedEventId("")}>
                  显示全部
                </Button>
              ) : null
            }
          />
          <div className="max-h-[560px] space-y-1.5 overflow-y-auto pr-1">
            {filteredEvents.length === 0 ? (
              <div className="py-6 text-center text-xs text-[var(--text-muted)]">
                当前筛选条件下暂无赛事。
              </div>
            ) : (
              filteredEvents.map((ev) => {
                const active = ev.tournament_id === selectedEventId;
                const isFav = favorites.has(ev.tournament_id);
                return (
                  <div
                    key={ev.tournament_id}
                    className={`rounded-md border p-2.5 transition-colors ${
                      active
                        ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                        : "border-[var(--border-subtle)] bg-[var(--bg-inset)] hover:border-[var(--border-strong)]"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <button
                        type="button"
                        onClick={() => setSelectedEventId(active ? "" : ev.tournament_id)}
                        className="flex min-w-0 flex-1 items-center gap-2.5 text-left"
                      >
                        <EntityLogo
                          entityType="event"
                          entityId={ev.tournament_id}
                          label={ev.name}
                          size={30}
                        />
                        <div className="min-w-0">
                          <div className="truncate text-xs font-semibold text-[var(--text-main)]">
                            {ev.name}
                          </div>
                          <div className="mt-0.5 flex flex-wrap items-center gap-1.5 text-[10px] text-[var(--text-muted)]">
                            <span className="font-mono text-[var(--accent)]">{ev.tier}-Tier</span>
                            <span>·</span>
                            <span>{ev.environment}</span>
                            <span>·</span>
                            <span className="font-mono">{String(ev.start_date_utc || "").slice(0, 10)}</span>
                          </div>
                        </div>
                      </button>

                      <div className="flex shrink-0 items-center gap-1">
                        <button
                          type="button"
                          aria-label={isFav ? "取消关注赛事" : "关注赛事"}
                          onClick={() => toggleFollowEvent(ev.tournament_id)}
                          className="rounded p-1 text-[var(--text-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--accent)]"
                        >
                          <Star
                            className={`h-3.5 w-3.5 ${
                              isFav ? "fill-[var(--accent)] text-[var(--accent)]" : ""
                            }`}
                          />
                        </button>
                        <button
                          type="button"
                          aria-label="刷新该赛事"
                          disabled={refreshingEventId === ev.tournament_id}
                          onClick={() => handleRefreshSingleEvent(ev.tournament_id)}
                          className="rounded p-1 text-[var(--text-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-main)]"
                        >
                          <RefreshCw
                            className={`h-3 w-3 ${
                              refreshingEventId === ev.tournament_id ? "motion-spin" : ""
                            }`}
                          />
                        </button>
                      </div>
                    </div>

                    {active && ev.status !== "completed" && (
                      <div className="mt-2 flex flex-wrap items-center gap-1.5 border-t border-[var(--border-subtle)] pt-2">
                        <Button
                          variant="accent"
                          size="xs"
                          onClick={() =>
                            navigateTo({
                              tab: "predict",
                              subTab: "tournament",
                              entityId: ev.tournament_id,
                              subId: ev.stages?.[0]?.stage_id,
                            })
                          }
                        >
                          <Play className="h-3 w-3" /> 预测本赛事
                        </Button>
                        {(ev.stages || []).some(
                          (s: any) => s.stage_type === "swiss" && s.seeds_count === 16
                        ) && (
                          <Button
                            variant="secondary"
                            size="xs"
                            onClick={() =>
                              navigateTo({
                                tab: "pickem",
                                entityId: ev.tournament_id,
                                subId: ev.stages.find((s: any) => s.stage_type === "swiss")?.stage_id,
                              })
                            }
                          >
                            <Award className="h-3 w-3" /> Pick&apos;Em
                          </Button>
                        )}
                      </div>
                    )}
                  </div>
                );
              })
            )}
          </div>
        </Panel>

        {/* Right: Live & Scheduled / Finished Match Cards */}
        <div className="space-y-3 lg:col-span-8">
          {selectedEventObj && (
            <Panel className="flex flex-wrap items-center justify-between gap-2 bg-[var(--bg-elevated)] p-3">
              <div className="flex items-center gap-2.5 text-xs">
                <Calendar className="h-4 w-4 text-[var(--accent)]" />
                <span className="font-semibold text-[var(--text-main)]">{selectedEventObj.name}</span>
                <Badge tone="accent">{selectedEventObj.tier}-Tier</Badge>
                <span className="font-mono text-[11px] text-[var(--text-muted)]">
                  {selectedEventObj.start_date_utc?.slice(0, 10)} →{" "}
                  {selectedEventObj.end_date_utc?.slice(0, 10) || "TBD"}
                </span>
              </div>
              <Button variant="ghost" size="xs" onClick={() => setSelectedEventId("")}>
                <X className="h-3 w-3" /> 清除赛事筛选
              </Button>
            </Panel>
          )}

          {loading ? (
            <div className="space-y-2.5">
              <SkeletonBlock className="h-28" />
              <SkeletonBlock className="h-28" />
            </div>
          ) : matches.length === 0 ? (
            <EmptyState
              title={
                statusTab === "live"
                  ? "当前没有正在进行中的比赛"
                  : statusTab === "upcoming"
                  ? "当前筛选条件下没有即将开始的比赛"
                  : "当前筛选条件下没有已结束比赛"
              }
              description="可切换上方状态标签或放宽日期/关注筛选，也可以点击「刷新实时比分」从数据源拉取最新赛程。"
              action={
                <div className="flex gap-2">
                  <Button variant="primary" size="sm" onClick={() => triggerSync("live")}>
                    刷新实时赛程
                  </Button>
                  {statusTab === "live" && (
                    <Button variant="secondary" size="sm" onClick={() => setStatusTab("finished")}>
                      查看最近已完赛
                    </Button>
                  )}
                </div>
              }
            />
          ) : (
            <div className="space-y-2.5">
              {matches.map((m) => (
                <LiveMatchCard
                  key={m.series_id}
                  match={m}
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
                  onInspect={(match) => setInspectedMatch(match)}
                />
              ))}
            </div>
          )}

          {/* Selected Match Detail Panel */}
          {inspectedMatch && (
            <Panel className="motion-fade-in border-[var(--accent-border)] bg-[var(--bg-elevated)]">
              <div className="flex items-center justify-between border-b border-[var(--border-subtle)] pb-2">
                <div className="flex items-center gap-2 text-xs font-semibold">
                  <span>对局详情：{inspectedMatch.team1_name} vs {inspectedMatch.team2_name}</span>
                  <Badge tone="neutral">BO{inspectedMatch.best_of}</Badge>
                  <Badge tone="neutral">来源: {inspectedMatch.source_id}</Badge>
                </div>
                <button
                  type="button"
                  aria-label="关闭详情"
                  onClick={() => setInspectedMatch(null)}
                  className="rounded p-1 text-[var(--text-muted)] hover:bg-[var(--bg-hover)]"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
              <div className="mt-3 grid grid-cols-1 gap-3 text-xs md:grid-cols-2">
                <div className="space-y-1.5">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                    地图比分明细
                  </div>
                  {(inspectedMatch.map_scores || []).length === 0 ? (
                    <div className="text-[var(--text-muted)]">暂无地图级比分记录。</div>
                  ) : (
                    inspectedMatch.map_scores.map((mp: any) => (
                      <div
                        key={mp.map_number}
                        className="flex items-center justify-between rounded-sm bg-[var(--bg-inset)] px-2.5 py-1.5 font-mono tabular-nums"
                      >
                        <span>
                          M{mp.map_number} · {mp.map_name}
                        </span>
                        <span className="font-semibold">
                          {mp.t1_rounds ?? "-"} : {mp.t2_rounds ?? "-"}
                        </span>
                      </div>
                    ))
                  )}
                </div>
                <div className="space-y-1.5">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                    状态与追踪元信息
                  </div>
                  <div className="space-y-1 rounded-sm bg-[var(--bg-inset)] p-2.5 text-[11px] text-[var(--text-secondary)]">
                    <div>阶段：{inspectedMatch.tournament_name} · {inspectedMatch.stage_name || inspectedMatch.round_label}</div>
                    <div>修订序号：#{inspectedMatch.revision_seq} · {inspectedMatch.is_provisional ? "临时实时数据" : "已确认最终赛果"}</div>
                    <div>最近接收：{inspectedMatch.last_received_utc || "N/A"}</div>
                    {inspectedMatch.latency_sec != null && (
                      <div>估计数据延迟：{Math.round(inspectedMatch.latency_sec)} 秒</div>
                    )}
                  </div>
                  {inspectedMatch.can_predict && (
                    <Button
                      variant="tactical"
                      size="sm"
                      onClick={() =>
                        navigateTo({
                          tab: "predict",
                          subTab: "match",
                          payload: {
                            teamA: inspectedMatch.team1_name,
                            teamB: inspectedMatch.team2_name,
                            bestOf: inspectedMatch.best_of,
                            eventId: inspectedMatch.tournament_id,
                            seriesId: inspectedMatch.series_id,
                          },
                        })
                      }
                    >
                      <Swords className="h-3.5 w-3.5" /> 进入单场预测
                    </Button>
                  )}
                </div>
              </div>
            </Panel>
          )}
        </div>
      </div>
    </div>
  );
}
