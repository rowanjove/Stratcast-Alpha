import { useEffect, useMemo, useState } from "react";
import {
  ArrowLeft,
  Calendar,
  LayoutGrid,
  List,
  Play,
  Shield,
  Sparkles,
} from "lucide-react";
import { api } from "../api/client";
import { EntityLink } from "../components/EntityLink";
import { EntityLogo } from "../components/EntityLogo";
import {
  Badge,
  Button,
  DataTableWrapper,
  EmptyState,
  ErrorBanner,
  PageHeader,
  Panel,
  SectionHeader,
  SegmentedControl,
  SkeletonBlock,
} from "../components/ui/Primitives";
import { useNav } from "../context/NavigationContext";

interface Props {
  onNavigateSimulate: (eventId: string, stageId?: string) => void;
  onNavigatePickem: (eventId: string, stageId?: string) => void;
}

export function EventsHub({ onNavigateSimulate, onNavigatePickem }: Props) {
  const { route, navigateTo, recordRecent, setBreadcrumbLabel } = useNav();
  const [events, setEvents] = useState<any[]>([]);
  const [tier, setTier] = useState<string>("");
  const [status, setStatus] = useState<string>("");
  const [series, setSeries] = useState<string>("");
  const [viewMode, setViewMode] = useState<"cards" | "table">("cards");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedEventId, setSelectedEventId] = useState<string | null>(
    (route.tab === "database" || route.tab === "events") && route.entityId
      ? route.entityId
      : null
  );
  const [dossier, setDossier] = useState<any>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [stageFilter, setStageFilter] = useState<string>("all");

  useEffect(() => {
    if ((route.tab === "database" || route.tab === "events") && route.entityId) {
      setSelectedEventId(route.entityId);
    } else if (route.tab === "database" && !route.entityId) {
      setBreadcrumbLabel(null);
    }
  }, [route, setBreadcrumbLabel]);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    api
      .events({
        tier: tier || undefined,
        status: status || undefined,
        series: series || undefined,
      })
      .then((res) => {
        if (!cancelled) setEvents(res.data.events || []);
      })
      .catch((e) => {
        if (!cancelled) setError(e.message);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [tier, status, series]);

  useEffect(() => {
    if (!selectedEventId) {
      setDossier(null);
      setBreadcrumbLabel(null);
      return;
    }
    setDetailLoading(true);
    setStageFilter("all");
    api
      .eventDetail(selectedEventId)
      .then((res) => {
        setDossier(res.data);
        const t = res.data?.tournament;
        if (t) {
          setBreadcrumbLabel(t.name);
          recordRecent({
            entityType: "event",
            entityId: t.tournament_id,
            label: t.name,
            subtitle: `${t.tier}-Tier`,
          });
        }
      })
      .catch(() => {})
      .finally(() => setDetailLoading(false));
  }, [selectedEventId, recordRecent, setBreadcrumbLabel]);

  const filteredSeries = useMemo(() => {
    const rows = dossier?.series || [];
    if (stageFilter === "all") return rows;
    return rows.filter((sr: any) => sr.stage_id === stageFilter);
  }, [dossier, stageFilter]);

  if (selectedEventId) {
    const t = dossier?.tournament;
    const swissStage = (dossier?.stages || []).find(
      (s: any) => s.stage_type === "swiss" && s.seeds?.length === 16
    );
    const firstStage = (dossier?.stages || [])[0];

    return (
      <div className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] pb-3">
          <Button
            variant="secondary"
            onClick={() => {
              setSelectedEventId(null);
              navigateTo({ tab: "events_history" });
            }}
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            返回赛事列表
          </Button>
          {t && (
            <div className="flex flex-wrap items-center gap-2">
              {t.status === "completed" ? (
                <Button
                  variant="secondary"
                  onClick={() => navigateTo({ tab: "backtest" })}
                >
                  <Play className="h-3.5 w-3.5" />
                  历史回测 / 研究重演
                </Button>
              ) : (
                <>
                  <Button
                    variant="accent"
                    onClick={() =>
                      onNavigateSimulate(
                        t.tournament_id,
                        (swissStage || firstStage)?.stage_id
                      )
                    }
                  >
                    <Play className="h-3.5 w-3.5" />
                    进入赛事推演
                  </Button>
                  {swissStage && (
                    <Button
                      variant="primary"
                      onClick={() => onNavigatePickem(t.tournament_id, swissStage.stage_id)}
                    >
                      <Sparkles className="h-3.5 w-3.5" />
                      Pick&apos;Em 编辑器
                    </Button>
                  )}
                </>
              )}
            </div>
          )}
        </div>

        {detailLoading || !t ? (
          <SkeletonBlock className="h-56" />
        ) : (
          <>
            <Panel>
              <div className="flex flex-wrap items-start gap-4">
                <EntityLogo
                  entityType="event"
                  entityId={t.tournament_id}
                  label={t.name}
                  size={52}
                />
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <Badge tone="accent">{t.tier}-Tier</Badge>
                    <Badge>{t.environment}</Badge>
                    <Badge
                      tone={
                        t.status === "ongoing"
                          ? "warn"
                          : t.status === "completed"
                          ? "win"
                          : "neutral"
                      }
                    >
                      {t.status === "ongoing"
                        ? "进行中"
                        : t.status === "completed"
                        ? "已完结"
                        : "未开赛"}
                    </Badge>
                    <span className="text-[11px] text-[var(--text-muted)]">
                      主办: {dossier.organizer || "—"} · 规则{" "}
                      {dossier.rule_preset_meta?.preset_id} v
                      {dossier.rule_preset_meta?.version}
                    </span>
                  </div>
                  <h2 className="mt-1.5 text-base font-semibold text-[var(--text-main)]">
                    {t.name}
                  </h2>
                  <div className="mt-1.5 flex flex-wrap items-center gap-4 text-xs text-[var(--text-muted)] tabular-nums">
                    <span>
                      赛期: {t.start_date_utc?.slice(0, 10)} →{" "}
                      {t.end_date_utc?.slice(0, 10) || "TBD"}
                    </span>
                    <span>地点: {dossier.location || "未录入场馆坐标"}</span>
                    <span>
                      地图池 ({dossier.map_pool_era?.era_id}):{" "}
                      <strong className="text-[var(--text-main)]">
                        {dossier.map_pool_era?.active_maps?.join(", ")}
                      </strong>
                    </span>
                  </div>
                </div>
              </div>
            </Panel>

            <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
              <Panel className="lg:col-span-5">
                <SectionHeader
                  title="参赛战队与赛事阵容"
                  meta={`${dossier.participating_teams?.length || 0} 支`}
                />
                <div className="max-h-[460px] space-y-2 overflow-y-auto pr-1 text-xs">
                  {(dossier.participating_teams || []).map((pt: any) => (
                    <div
                      key={pt.team_id}
                      className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-2.5"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <EntityLink
                          entityType="team"
                          entityId={pt.team_id}
                          label={pt.team_name}
                          showPreview
                        />
                        <span className="shrink-0 font-mono text-[10px] text-[var(--text-muted)]">
                          Seed #{pt.seed} · {pt.stage_name}
                        </span>
                      </div>
                      {pt.roster?.length > 0 && (
                        <div className="mt-1.5 flex flex-wrap gap-1.5 text-[11px] text-[var(--text-muted)]">
                          {pt.roster.map((p: any) => (
                            <EntityLink
                              key={p.player_id}
                              entityType="player"
                              entityId={p.player_id}
                              label={p.handle}
                              showLogo={false}
                              className="rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-1.5 py-0.5 text-[11px]"
                            />
                          ))}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </Panel>

              <Panel className="lg:col-span-7">
                <SectionHeader
                  title="赛程与对局结果"
                  meta={`${filteredSeries.length} 场`}
                  actions={
                    <select
                      aria-label="按赛段筛选"
                      value={stageFilter}
                      onChange={(e) => setStageFilter(e.target.value)}
                      className="rounded-sm border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2 py-1 text-[11px]"
                    >
                      <option value="all">全部阶段</option>
                      {(dossier.stages || []).map((st: any) => (
                        <option key={st.stage_id} value={st.stage_id}>
                          {st.stage_name}
                        </option>
                      ))}
                    </select>
                  }
                />
                <div className="max-h-[460px] divide-y divide-[var(--border-subtle)] overflow-y-auto text-xs tabular-nums">
                  {filteredSeries.map((sr: any) => (
                    <div
                      key={sr.series_id}
                      className="flex flex-wrap items-center justify-between gap-2 py-2"
                    >
                      <div className="flex min-w-0 flex-1 items-center gap-2">
                        <span className="w-24 shrink-0 truncate font-mono text-[10px] text-[var(--text-muted)]">
                          {sr.round_label} BO{sr.best_of}
                        </span>
                        <EntityLink
                          entityType="match"
                          entityId={sr.series_id}
                          label={`${sr.team1_name} ${sr.team1_score}:${sr.team2_score} ${sr.team2_name}`}
                          showLogo={false}
                        />
                      </div>
                      <div className="flex shrink-0 items-center gap-2">
                        <span className="font-mono text-[10px] text-[var(--text-muted)]">
                          {sr.scheduled_at_utc?.slice(0, 16)}
                        </span>
                        {t.status !== "completed" && sr.status !== "finished" && sr.team1_name && sr.team2_name ? (
                          <Button
                            variant="ghost"
                            size="xs"
                            onClick={() =>
                              navigateTo({
                                tab: "predict",
                                payload: {
                                  teamA: sr.team1_name,
                                  teamB: sr.team2_name,
                                  bestOf: sr.best_of || 3,
                                  eventId: t.tournament_id,
                                  seriesId: sr.series_id,
                                },
                              })
                            }
                          >
                            赛前预测
                          </Button>
                        ) : (
                          <Badge tone="neutral">已完赛</Badge>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              </Panel>
            </div>
          </>
        )}
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <PageHeader
        title="赛事中心"
        subtitle="已同步并绑定精确赛制规则的职业 CS2 赛事目录，支持查看赛程档案、蒙特卡洛推演与 Pick'Em 优化"
        actions={
          <>
            <SegmentedControl
              value={status || "all"}
              onChange={(v) => setStatus(v === "all" ? "" : v)}
              options={[
                { value: "all", label: "全部" },
                { value: "ongoing", label: "进行中" },
                { value: "upcoming", label: "即将开赛" },
                { value: "completed", label: "已完结" },
              ]}
            />
            <select
              aria-label="筛选赛事等级"
              value={tier}
              onChange={(e) => setTier(e.target.value)}
              className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2.5 py-1.5 text-xs"
            >
              <option value="">全部等级</option>
              <option value="S">S-Tier</option>
              <option value="A">A-Tier</option>
            </select>
            <input
              type="text"
              placeholder="系列筛选 (Major / IEM / BLAST)"
              value={series}
              onChange={(e) => setSeries(e.target.value)}
              className="w-48 rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2.5 py-1.5 text-xs placeholder-[var(--text-muted)]"
            />
            <div className="inline-flex rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-0.5">
              <button
                type="button"
                onClick={() => setViewMode("cards")}
                title="卡片视图"
                className={`rounded-sm p-1 ${
                  viewMode === "cards"
                    ? "bg-[var(--bg-panel)] text-[var(--accent)]"
                    : "text-[var(--text-muted)]"
                }`}
              >
                <LayoutGrid className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={() => setViewMode("table")}
                title="紧凑列表视图"
                className={`rounded-sm p-1 ${
                  viewMode === "table"
                    ? "bg-[var(--bg-panel)] text-[var(--accent)]"
                    : "text-[var(--text-muted)]"
                }`}
              >
                <List className="h-3.5 w-3.5" />
              </button>
            </div>
          </>
        }
      />

      {error && <ErrorBanner message={error} />}

      {loading ? (
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
          {[1, 2, 3, 4].map((i) => (
            <SkeletonBlock key={i} className="h-36" />
          ))}
        </div>
      ) : events.length === 0 ? (
        <EmptyState title="当前筛选条件下无赛事记录" description="尝试放宽状态或系列筛选条件。" />
      ) : viewMode === "table" ? (
        <Panel padded={false}>
          <DataTableWrapper label="赛事列表" maxHeightClass="max-h-[680px]">
            <table className="text-left text-xs tabular-nums">
              <thead>
                <tr className="text-[11px] text-[var(--text-muted)]">
                  <th className="px-3 py-2.5">赛事</th>
                  <th className="px-2 py-2.5">等级</th>
                  <th className="px-2 py-2.5">状态</th>
                  <th className="px-2 py-2.5">赛期</th>
                  <th className="px-2 py-2.5">阶段</th>
                  <th className="px-3 py-2.5 text-right">快捷入口</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]">
                {events.map((ev) => {
                  const swissStage = (ev.stages || []).find(
                    (s: any) => s.stage_type === "swiss" && s.seeds_count === 16
                  );
                  const firstStage = (ev.stages || [])[0];
                  return (
                    <tr key={ev.tournament_id} className="hover:bg-[var(--bg-hover)]">
                      <td className="px-3 py-2">
                        <button
                          type="button"
                          onClick={() => setSelectedEventId(ev.tournament_id)}
                          className="flex items-center gap-2 text-left font-medium hover:text-[var(--accent)]"
                        >
                          <EntityLogo
                            entityType="event"
                            entityId={ev.tournament_id}
                            label={ev.name}
                            size={22}
                          />
                          <span>{ev.name}</span>
                        </button>
                      </td>
                      <td className="px-2 py-2">
                        <Badge tone="accent">{ev.tier}-Tier</Badge>
                      </td>
                      <td className="px-2 py-2">
                        <Badge
                          tone={
                            ev.status === "ongoing"
                              ? "warn"
                              : ev.status === "completed"
                              ? "win"
                              : "neutral"
                          }
                        >
                          {ev.status === "ongoing"
                            ? "进行中"
                            : ev.status === "completed"
                            ? "已完结"
                            : "未开赛"}
                        </Badge>
                      </td>
                      <td className="px-2 py-2 font-mono text-[11px] text-[var(--text-muted)]">
                        {ev.start_date_utc?.slice(0, 10)} →{" "}
                        {ev.end_date_utc?.slice(0, 10) || "TBD"}
                      </td>
                      <td className="px-2 py-2 font-mono text-[var(--text-muted)]">
                        {(ev.stages || []).length} 阶段
                      </td>
                      <td className="px-3 py-2 text-right">
                        <div className="inline-flex items-center gap-1.5">
                          <Button
                            variant="secondary"
                            size="xs"
                            onClick={() =>
                              onNavigateSimulate(
                                ev.tournament_id,
                                (swissStage || firstStage)?.stage_id
                              )
                            }
                          >
                            推演
                          </Button>
                          {swissStage && (
                            <Button
                              variant="primary"
                              size="xs"
                              onClick={() =>
                                onNavigatePickem(ev.tournament_id, swissStage.stage_id)
                              }
                            >
                              Pick&apos;Em
                            </Button>
                          )}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </DataTableWrapper>
        </Panel>
      ) : (
        <div className="grid grid-cols-1 gap-3 xl:grid-cols-2">
          {events.map((ev) => {
            const swissStage = (ev.stages || []).find(
              (s: any) => s.stage_type === "swiss" && s.seeds_count === 16
            );
            const firstStage = (ev.stages || [])[0];
            return (
              <Panel
                key={ev.tournament_id}
                className="flex flex-col justify-between transition-colors hover:border-[var(--border-strong)]"
              >
                <div>
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex min-w-0 items-start gap-3">
                      <EntityLogo
                        entityType="event"
                        entityId={ev.tournament_id}
                        label={ev.name}
                        size={38}
                      />
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <Badge tone="accent">{ev.tier}-Tier</Badge>
                          <Badge>{ev.environment}</Badge>
                          <span className="font-mono text-[10px] text-[var(--text-muted)]">
                            {ev.rule_preset_id}
                          </span>
                        </div>
                        <button
                          type="button"
                          onClick={() => setSelectedEventId(ev.tournament_id)}
                          className="mt-1 truncate text-left text-sm font-semibold text-[var(--text-main)] hover:text-[var(--accent)] hover:underline"
                        >
                          {ev.name}
                        </button>
                      </div>
                    </div>
                    <Badge
                      tone={
                        ev.status === "ongoing"
                          ? "warn"
                          : ev.status === "completed"
                          ? "win"
                          : "neutral"
                      }
                    >
                      {ev.status === "ongoing"
                        ? "进行中"
                        : ev.status === "completed"
                        ? "已完结"
                        : "未开赛"}
                    </Badge>
                  </div>

                  <div className="mt-2.5 flex flex-wrap items-center gap-4 text-[11px] text-[var(--text-muted)] tabular-nums">
                    <span className="inline-flex items-center gap-1">
                      <Calendar className="h-3 w-3" />
                      {ev.start_date_utc?.slice(0, 10)} →{" "}
                      {ev.end_date_utc?.slice(0, 10) || "TBD"}
                    </span>
                    {ev.prize_pool_usd && (
                      <span>奖金: ${Number(ev.prize_pool_usd).toLocaleString()}</span>
                    )}
                  </div>

                  <div className="mt-2.5 flex flex-wrap gap-1.5">
                    {(ev.stages || []).map((st: any) => (
                      <span
                        key={st.stage_id}
                        className="rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-2 py-0.5 text-[11px] text-[var(--text-secondary)] tabular-nums"
                      >
                        {st.stage_name} · {st.stage_type} ({st.series_count}场)
                      </span>
                    ))}
                  </div>
                </div>

                <div className="mt-3 flex flex-wrap items-center justify-end gap-2 border-t border-[var(--border-subtle)] pt-2.5">
                  <Button
                    variant="ghost"
                    size="xs"
                    onClick={() => setSelectedEventId(ev.tournament_id)}
                  >
                    赛事档案
                  </Button>
                  <Button
                    variant="secondary"
                    size="xs"
                    onClick={() =>
                      onNavigateSimulate(
                        ev.tournament_id,
                        (swissStage || firstStage)?.stage_id
                      )
                    }
                  >
                    <Play className="h-3 w-3" />
                    赛事推演
                  </Button>
                  {swissStage && (
                    <Button
                      variant="primary"
                      size="xs"
                      onClick={() => onNavigatePickem(ev.tournament_id, swissStage.stage_id)}
                    >
                      <Sparkles className="h-3 w-3" />
                      Pick&apos;Em 助手
                    </Button>
                  )}
                  {!swissStage &&
                    firstStage?.stage_type === "single_elim" &&
                    firstStage?.seeds_count === 8 && (
                      <Button
                        variant="accent"
                        size="xs"
                        onClick={() => onNavigatePickem(ev.tournament_id, firstStage.stage_id)}
                      >
                        <Shield className="h-3 w-3" />
                        淘汰赛 128树
                      </Button>
                    )}
                </div>
              </Panel>
            );
          })}
        </div>
      )}
    </div>
  );
}
