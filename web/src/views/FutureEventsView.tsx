import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Award,
  Calendar,
  ChevronRight,
  Clock,
  Layers,
  MapPin,
  Swords,
  Trophy,
} from "lucide-react";
import { api } from "../api/client";
import { EntityLink } from "../components/EntityLink";
import { useNav } from "../context/NavigationContext";
import {
  Badge,
  Button,
  DataTableWrapper,
  EmptyState,
  ErrorBanner,
  PageHeader,
  Panel,
  SectionHeader,
  SkeletonBlock,
} from "../components/ui/Primitives";

export function FutureEventsView() {
  const { route, navigateTo, setBreadcrumbLabel } = useNav();
  const [events, setEvents] = useState<any[]>([]);
  const [selectedId, setSelectedId] = useState<string>(route.entityId || "");
  const [detail, setDetail] = useState<any>(null);
  const [health, setHealth] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [detailLoading, setDetailLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadEvents = async () => {
    setLoading(true);
    setError(null);
    try {
      const [evRes, healthRes] = await Promise.all([
        api.events(),
        api.dataStatus().catch(() => null),
      ]);
      const all = (evRes.data?.events || []) as any[];
      const active = all.filter(
        (e) => e.status === "ongoing" || e.status === "upcoming" || e.can_predict
      );
      setEvents(active);
      if (healthRes?.data?.health) {
        setHealth(healthRes.data.health);
      }
      if (!selectedId && active.length > 0) {
        setSelectedId(active[0].tournament_id);
      } else if (selectedId && !active.some((e) => e.tournament_id === selectedId) && active.length > 0) {
        setSelectedId(active[0].tournament_id);
      }
    } catch (e: any) {
      setError(e.message || "加载未来赛事失败");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadEvents();
  }, []);

  useEffect(() => {
    if (route.tab === "events" && route.entityId && route.entityId !== selectedId) {
      setSelectedId(route.entityId);
    }
  }, [route]);

  useEffect(() => {
    if (!selectedId) {
      setDetail(null);
      return;
    }
    setDetailLoading(true);
    api
      .eventDetail(selectedId)
      .then((res) => {
        setDetail(res.data);
        setBreadcrumbLabel(res.data?.tournament?.name || selectedId);
      })
      .catch((e: any) => setError(e.message))
      .finally(() => setDetailLoading(false));
  }, [selectedId]);

  const ongoingEvents = useMemo(
    () => events.filter((e) => e.status === "ongoing"),
    [events]
  );
  const upcomingEvents = useMemo(
    () => events.filter((e) => e.status !== "ongoing"),
    [events]
  );

  const stages = (detail?.stages || []) as any[];
  const matches = (detail?.series || detail?.matches || []) as any[];
  const pendingMatches = useMemo(
    () =>
      matches.filter(
        (m) =>
          m.status !== "finished" &&
          m.status !== "completed" &&
          !m.winner_team_id
      ),
    [matches]
  );
  const resolvedMatches = useMemo(
    () =>
      matches.filter(
        (m) =>
          m.status === "finished" ||
          m.status === "completed" ||
          !!m.winner_team_id
      ),
    [matches]
  );

  return (
    <div className="space-y-4">
      <PageHeader
        title="未来与进行中赛事"
        subtitle="仅针对未开赛对局与锁定已发生赛果的进行中赛事剩余赛程进行预测与模拟；对已完赛赛事请前往历史赛事归档。"
        actions={
          <div className="flex items-center gap-2">
            <Button
              variant="secondary"
              size="sm"
              onClick={() => navigateTo({ tab: "custom_tournament" })}
            >
              <Layers className="h-3.5 w-3.5" />
              <span>新建自定义赛事</span>
            </Button>
            <Button
              variant="ghost"
              size="sm"
              onClick={() => navigateTo({ tab: "events_history" })}
            >
              <span>历史赛事归档</span>
              <ChevronRight className="h-3.5 w-3.5" />
            </Button>
          </div>
        }
      />

      {error && <ErrorBanner message={error} onRetry={loadEvents} />}

      {health && health.freshness_status && health.freshness_status !== "FRESH" && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-[var(--warn-border)] bg-[var(--warn-soft)] px-3 py-2 text-xs text-[var(--warn)]">
          <div className="flex items-center gap-2">
            <AlertTriangle className="h-4 w-4 shrink-0" />
            <span>
              数据新鲜度提示：当前状态为 <strong>{health.freshness_status}</strong>
              {health.warnings?.length ? `（${health.warnings.slice(0, 2).join("；")}）` : ""}
            </span>
          </div>
          <Button variant="secondary" size="xs" onClick={() => navigateTo({ tab: "data_mgmt" })}>
            检查数据健康度
          </Button>
        </div>
      )}

      {loading ? (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <SkeletonBlock className="h-80 lg:col-span-4" />
          <SkeletonBlock className="h-80 lg:col-span-8" />
        </div>
      ) : events.length === 0 ? (
        <EmptyState
          title="当前暂无可预测的未来或进行中真实赛事"
          description="可通过“数据管理”同步或由 AI Agent 导入最新赛程，或立即使用“自定义赛事”创建虚拟推演赛程。"
          action={
            <div className="flex gap-2">
              <Button variant="primary" size="sm" onClick={() => navigateTo({ tab: "custom_tournament" })}>
                打开自定义赛事沙盒
              </Button>
              <Button variant="secondary" size="sm" onClick={() => navigateTo({ tab: "data_mgmt" })}>
                前往数据管理
              </Button>
            </div>
          }
        />
      ) : (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          {/* Left Event Directory */}
          <div className="space-y-3 lg:col-span-4">
            {ongoingEvents.length > 0 && (
              <Panel>
                <SectionHeader
                  title="正在进行 · 锁定已完赛推演"
                  meta={`${ongoingEvents.length} 项`}
                />
                <div className="space-y-2">
                  {ongoingEvents.map((ev) => {
                    const active = ev.tournament_id === selectedId;
                    return (
                      <button
                        key={ev.tournament_id}
                        type="button"
                        onClick={() => setSelectedId(ev.tournament_id)}
                        className={`w-full rounded-md border p-2.5 text-left transition-colors ${
                          active
                            ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                            : "border-[var(--border-subtle)] bg-[var(--bg-inset)] hover:border-[var(--border-strong)]"
                        }`}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="min-w-0">
                            <div className="truncate text-xs font-semibold text-[var(--text-main)]">
                              {ev.name}
                            </div>
                            <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[11px] text-[var(--text-muted)]">
                              <span>{ev.tier || "S"}-Tier</span>
                              <span>·</span>
                              <span className="font-mono">
                                {String(ev.start_date_utc || "").slice(0, 10)}
                              </span>
                            </div>
                          </div>
                          <Badge tone="win">进行中</Badge>
                        </div>
                      </button>
                    );
                  })}
                </div>
              </Panel>
            )}

            <Panel>
              <SectionHeader
                title="即将举行 · 赛前预测"
                meta={`${upcomingEvents.length} 项`}
              />
              {upcomingEvents.length === 0 ? (
                <div className="text-xs text-[var(--text-muted)]">暂无即将开赛赛事。</div>
              ) : (
                <div className="max-h-[480px] space-y-2 overflow-y-auto pr-1">
                  {upcomingEvents.map((ev) => {
                    const active = ev.tournament_id === selectedId;
                    return (
                      <button
                        key={ev.tournament_id}
                        type="button"
                        onClick={() => setSelectedId(ev.tournament_id)}
                        className={`w-full rounded-md border p-2.5 text-left transition-colors ${
                          active
                            ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                            : "border-[var(--border-subtle)] bg-[var(--bg-inset)] hover:border-[var(--border-strong)]"
                        }`}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="min-w-0">
                            <div className="truncate text-xs font-semibold text-[var(--text-main)]">
                              {ev.name}
                            </div>
                            <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[11px] text-[var(--text-muted)]">
                              <span>{ev.tier || "S"}-Tier</span>
                              {ev.location && (
                                <>
                                  <span>·</span>
                                  <span>{ev.location}</span>
                                </>
                              )}
                              <span>·</span>
                              <span className="font-mono">
                                {String(ev.start_date_utc || "").slice(0, 10)}
                              </span>
                            </div>
                          </div>
                          <Badge tone="accent">未开赛</Badge>
                        </div>
                      </button>
                    );
                  })}
                </div>
              )}
            </Panel>
          </div>

          {/* Right Event Detail & Actions */}
          <div className="space-y-4 lg:col-span-8">
            {detailLoading ? (
              <SkeletonBlock className="h-96" />
            ) : !detail?.tournament ? (
              <EmptyState title="请选择左侧一项未来或进行中赛事" />
            ) : (
              <>
                <Panel>
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div>
                      <div className="flex flex-wrap items-center gap-2">
                        <Trophy className="h-4 w-4 text-[var(--accent)]" />
                        <h2 className="text-sm font-semibold text-[var(--text-main)]">
                          {detail.tournament.name}
                        </h2>
                        <Badge tone={detail.tournament.status === "ongoing" ? "win" : "accent"}>
                          {detail.tournament.status === "ongoing" ? "进行中" : "未开赛"}
                        </Badge>
                        {detail.tournament.is_major ? <Badge tone="violet">Valve Major</Badge> : null}
                      </div>
                      <div className="mt-1.5 flex flex-wrap items-center gap-3 text-xs text-[var(--text-muted)]">
                        <span className="inline-flex items-center gap-1">
                          <Calendar className="h-3.5 w-3.5" />
                          {String(detail.tournament.start_date_utc || "").slice(0, 10)}
                          {detail.tournament.end_date_utc
                            ? ` ~ ${String(detail.tournament.end_date_utc).slice(0, 10)}`
                            : ""}
                        </span>
                        {detail.tournament.location && (
                          <span className="inline-flex items-center gap-1">
                            <MapPin className="h-3.5 w-3.5" />
                            {detail.tournament.location}
                          </span>
                        )}
                        <span className="font-mono">{detail.tournament.tier}-Tier</span>
                      </div>
                    </div>

                    <div className="flex flex-wrap gap-2">
                      {stages.length > 0 && (
                        <>
                          <Button
                            variant="primary"
                            size="sm"
                            onClick={() =>
                              navigateTo({
                                tab: "simulate",
                                entityId: detail.tournament.tournament_id,
                                subId: stages[stages.length - 1]?.stage_id,
                              })
                            }
                          >
                            <Activity className="h-3.5 w-3.5" />
                            <span>
                              {detail.tournament.status === "ongoing"
                                ? "推演剩余赛程"
                                : "全赛程蒙特卡洛模拟"}
                            </span>
                          </Button>
                          <Button
                            variant="secondary"
                            size="sm"
                            onClick={() =>
                              navigateTo({
                                tab: "pickem",
                                entityId: detail.tournament.tournament_id,
                                subId: stages[stages.length - 1]?.stage_id,
                              })
                            }
                          >
                            <Award className="h-3.5 w-3.5" />
                            <span>Pick&apos;Em 作业优化</span>
                          </Button>
                        </>
                      )}
                    </div>
                  </div>

                  {/* Stages overview */}
                  {stages.length > 0 && (
                    <div className="mt-4 grid grid-cols-1 gap-2 sm:grid-cols-2">
                      {stages.map((st) => (
                        <div
                          key={st.stage_id}
                          className="flex items-center justify-between gap-2 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-3 py-2"
                        >
                          <div className="min-w-0">
                            <div className="truncate text-xs font-medium text-[var(--text-main)]">
                              {st.stage_name}
                            </div>
                            <div className="text-[11px] text-[var(--text-muted)]">
                              {st.stage_type || st.format_type} · {st.seeds?.length || st.team_count || "?"} 队
                            </div>
                          </div>
                          <div className="flex gap-1.5">
                            <Button
                              variant="accent"
                              size="xs"
                              onClick={() =>
                                navigateTo({
                                  tab: "simulate",
                                  entityId: detail.tournament.tournament_id,
                                  subId: st.stage_id,
                                })
                              }
                            >
                              模拟
                            </Button>
                            <Button
                              variant="secondary"
                              size="xs"
                              onClick={() =>
                                navigateTo({
                                  tab: "pickem",
                                  entityId: detail.tournament.tournament_id,
                                  subId: st.stage_id,
                                })
                              }
                            >
                              Pick&apos;Em
                            </Button>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </Panel>

                {/* Pending / Predictable Fixtures */}
                <Panel>
                  <SectionHeader
                    title="未开赛与待定对局（允许赛前预测）"
                    meta={`${pendingMatches.length} 场`}
                  />
                  {pendingMatches.length === 0 ? (
                    <div className="rounded-md border border-dashed border-[var(--border-subtle)] p-4 text-xs text-[var(--text-muted)]">
                      该赛事当前阶段尚未公布具体对阵，或所有未决席位需通过蒙特卡洛动态配对推演。
                      可使用上方“推演剩余赛程 / 全赛程蒙特卡洛模拟”生成动态轮次概率与晋级分布。
                    </div>
                  ) : (
                    <DataTableWrapper label="未来可预测对局">
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>阶段 / 轮次</th>
                            <th>战队 A</th>
                            <th>战队 B</th>
                            <th>BO</th>
                            <th>状态</th>
                            <th className="text-right">操作</th>
                          </tr>
                        </thead>
                        <tbody>
                          {pendingMatches.map((m) => {
                            const t1Id = m.team1_id || m.team_a_id || "";
                            const t2Id = m.team2_id || m.team_b_id || "";
                            const t1Name = m.team1_name || m.team_a_name || t1Id;
                            const t2Name = m.team2_name || m.team_b_name || t2Id;
                            return (
                              <tr key={m.series_id}>
                                <td className="font-mono text-[11px] text-[var(--text-muted)]">
                                  {m.round_label || m.stage_id} · R{m.round_number || "?"}
                                </td>
                                <td>
                                  <EntityLink entityType="team" entityId={t1Id} label={t1Name} logoSize={16} />
                                </td>
                                <td>
                                  <EntityLink entityType="team" entityId={t2Id} label={t2Name} logoSize={16} />
                                </td>
                                <td className="font-mono">BO{m.best_of || 3}</td>
                                <td>
                                  {m.status === "live" ? (
                                    <Badge tone="warn">进行中 · 禁用伪实时赔率</Badge>
                                  ) : (
                                    <Badge tone="accent">未开赛</Badge>
                                  )}
                                </td>
                                <td className="text-right">
                                  <Button
                                    variant="primary"
                                    size="xs"
                                    disabled={m.status === "live" || !t1Id || !t2Id}
                                    onClick={() =>
                                      navigateTo({
                                        tab: "predict",
                                        payload: {
                                          teamA: t1Name || t1Id,
                                          teamB: t2Name || t2Id,
                                          bestOf: m.best_of || 3,
                                          eventId: detail.tournament.tournament_id,
                                          seriesId: m.series_id,
                                        },
                                      })
                                    }
                                  >
                                    <Swords className="h-3 w-3" />
                                    <span>赛前预测</span>
                                  </Button>
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </DataTableWrapper>
                  )}
                </Panel>

                {/* Locked Completed Matches (If Ongoing Event) */}
                {resolvedMatches.length > 0 && (
                  <Panel>
                    <SectionHeader
                      title="已锁定赛果（仅用于推演剩余赛程，禁止重新预测）"
                      meta={`${resolvedMatches.length} 场`}
                    />
                    <DataTableWrapper label="已完赛对局锁定列表" maxHeightClass="max-h-64">
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>阶段 / 轮次</th>
                            <th>对阵</th>
                            <th>真实比分</th>
                            <th>状态</th>
                          </tr>
                        </thead>
                        <tbody>
                          {resolvedMatches.map((m) => (
                            <tr key={m.series_id}>
                              <td className="font-mono text-[11px] text-[var(--text-muted)]">
                                {m.round_label || m.stage_id}
                              </td>
                              <td>
                                <span className="font-medium text-[var(--text-main)]">
                                  {m.team1_name || m.team_a_name || m.team1_id || m.team_a_id}
                                </span>
                                <span className="mx-1.5 text-[var(--text-muted)]">vs</span>
                                <span className="font-medium text-[var(--text-main)]">
                                  {m.team2_name || m.team_b_name || m.team2_id || m.team_b_id}
                                </span>
                              </td>
                              <td className="font-mono font-semibold tabular-nums">
                                {m.team1_score ?? m.team_a_score}:{m.team2_score ?? m.team_b_score}
                              </td>
                              <td>
                                <Badge tone="neutral">
                                  <Clock className="h-3 w-3" />
                                  已锁定结果
                                </Badge>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </DataTableWrapper>
                  </Panel>
                )}
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
