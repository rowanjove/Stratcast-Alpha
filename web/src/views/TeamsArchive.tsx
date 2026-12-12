import { useEffect, useState } from "react";
import { Layers, LayoutGrid, List, RefreshCw, Search, Star, Users } from "lucide-react";
import { api } from "../api/client";
import { EChartBox } from "../components/EChartBox";
import { EntityLink } from "../components/EntityLink";
import { EntityLogo } from "../components/EntityLogo";
import { RosterIntelligencePanel } from "../components/RosterIntelligencePanel";
import {
  Badge,
  Button,
  DataTableWrapper,
  EmptyState,
  PageHeader,
  Panel,
  SectionHeader,
  SegmentedControl,
  SkeletonBlock,
} from "../components/ui/Primitives";
import { useNav } from "../context/NavigationContext";
import { getChartPalette } from "../lib/chartTheme";

interface Props {
  dark: boolean;
}

export function TeamsArchive({ dark }: Props) {
  const { route, navigateTo, recordRecent, setBreadcrumbLabel } = useNav();
  const [query, setQuery] = useState("");
  const [region, setRegion] = useState("all");
  const [activeOnly, setActiveOnly] = useState(false);
  const [favOnly, setFavOnly] = useState(false);
  const [sortBy, setSortBy] = useState("vrs_rank");
  const [viewMode, setViewMode] = useState<"list" | "grid">("list");
  const [teams, setTeams] = useState<any[]>([]);
  const [total, setTotal] = useState(0);
  const [selectedId, setSelectedId] = useState<string>(route.entityId || "team:vitality");
  const [profile, setProfile] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [refreshingOne, setRefreshingOne] = useState(false);
  const [subTab, setSubTab] = useState<"overview" | "roster_intel" | "perf" | "maps" | "predict">("overview");

  useEffect(() => {
    if (route.tab === "database" && route.subTab === "teams" && route.entityId) {
      setSelectedId(route.entityId);
    }
  }, [route]);

  const refreshCurrentTeam = async () => {
    if (!selectedId) return;
    setRefreshingOne(true);
    try {
      await api.refreshTeam(selectedId);
      const res = await api.teamProfile(selectedId);
      setProfile(res.data);
      loadTeams();
    } finally {
      setRefreshingOne(false);
    }
  };

  const loadTeams = () => {
    api
      .teamsRich({
        q: query,
        region,
        active_only: activeOnly,
        favorite_only: favOnly,
        sort_by: sortBy,
        sort_dir: sortBy === "vrs_rank" ? "asc" : "desc",
        limit: 120,
      })
      .then((res) => {
        const list = res.data.teams || [];
        setTeams(list);
        setTotal(res.data.total || list.length);
        if (list.length > 0 && !selectedId) {
          setSelectedId(list[0].team_id);
        }
      })
      .catch(() => {});
  };

  useEffect(() => {
    const t = setTimeout(loadTeams, 150);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [query, region, activeOnly, favOnly, sortBy]);

  useEffect(() => {
    if (!selectedId) return;
    setLoading(true);
    api
      .teamProfile(selectedId)
      .then((res) => {
        setProfile(res.data);
        const tm = res.data?.team;
        if (tm) {
          setBreadcrumbLabel(tm.canonical_name);
          recordRecent({
            entityType: "team",
            entityId: tm.team_id,
            label: tm.canonical_name,
            subtitle: res.data?.basic_info?.vrs_rank
              ? `VRS #${res.data.basic_info.vrs_rank}`
              : tm.region,
          });
        }
      })
      .catch(() => {})
      .finally(() => setLoading(false));
  }, [selectedId, recordRecent, setBreadcrumbLabel]);

  const toggleFav = (tid: string, nextVal: boolean) => {
    api.setFavorite("team", tid, nextVal).then(() => {
      loadTeams();
      if (profile?.team?.team_id === tid) {
        setProfile((p: any) =>
          p ? { ...p, basic_info: { ...p.basic_info, is_favorite: nextVal } } : p
        );
      }
    });
  };

  const p = getChartPalette(dark);

  const vrsOption = profile?.vrs_history?.length
    ? {
        tooltip: { trigger: "axis" },
        grid: { left: 48, right: 18, top: 18, bottom: 26 },
        xAxis: {
          type: "category" as const,
          data: profile.vrs_history.map((v: any) => v.snapshot_date),
        },
        yAxis: { type: "value" as const, scale: true },
        series: [
          {
            name: "VRS Points",
            type: "line" as const,
            smooth: true,
            showSymbol: false,
            data: profile.vrs_history.map((v: any) => v.vrs_points),
            itemStyle: { color: p.accent },
            areaStyle: { opacity: 0.12 },
          },
        ],
      }
    : {};

  const glickoOption = profile?.performance?.glicko_history?.length
    ? {
        tooltip: { trigger: "axis" },
        grid: { left: 48, right: 18, top: 18, bottom: 26 },
        xAxis: {
          type: "category" as const,
          data: profile.performance.glicko_history.map((g: any) => g.date),
        },
        yAxis: { type: "value" as const, scale: true },
        series: [
          {
            name: "Glicko-2 μ",
            type: "line" as const,
            smooth: true,
            showSymbol: false,
            data: profile.performance.glicko_history.map((g: any) => g.mu),
            itemStyle: { color: p.win },
          },
        ],
      }
    : {};

  const mapPoolList: any[] = profile?.map_analysis || [];
  const activeMapList = mapPoolList.filter((m) => m.is_active_duty);
  const mapRadarOption = activeMapList.length
    ? {
        tooltip: {},
        radar: {
          indicator: activeMapList.map((m) => ({
            name: `${m.map_name} (${m.played})`,
            max: 1900,
            min: 1100,
          })),
        },
        series: [
          {
            type: "radar" as const,
            data: [
              {
                value: activeMapList.map((m) => m.shrunk_mu),
                name: profile?.team?.canonical_name || "Team",
                itemStyle: { color: p.accent },
                areaStyle: { opacity: 0.16 },
              },
            ],
          },
        ],
      }
    : {};

  const info = profile?.basic_info;
  const perf = profile?.performance;
  const pred = profile?.prediction_analysis;

  return (
    <div className="space-y-4">
      <PageHeader
        title="战队资料库"
        subtitle="整合 VRS 排名、Margin-Glicko-2 实力轨迹、五人核心阵容及收缩地图池评估"
        actions={
          <>
            <div className="relative w-48">
              <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-[var(--text-muted)]" />
              <input
                type="text"
                placeholder="搜索战队或别名…"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] py-1.5 pl-8 pr-2.5 text-xs"
              />
            </div>
            <select
              aria-label="地区筛选"
              value={region}
              onChange={(e) => setRegion(e.target.value)}
              className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2 py-1.5"
            >
              <option value="all">全部地区</option>
              <option value="Europe">Europe</option>
              <option value="Americas">Americas</option>
              <option value="Asia">Asia</option>
            </select>
            <select
              aria-label="排序方式"
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value)}
              className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2 py-1.5"
            >
              <option value="vrs_rank">按 VRS 排名</option>
              <option value="glicko_mu">按 Glicko-2</option>
              <option value="recent_win_rate">按近期胜率</option>
              <option value="name">按名称</option>
            </select>
            <label className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-2 py-1.5">
              <input
                type="checkbox"
                checked={activeOnly}
                onChange={(e) => setActiveOnly(e.target.checked)}
              />
              仅活跃
            </label>
            <label className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-2 py-1.5">
              <input
                type="checkbox"
                checked={favOnly}
                onChange={(e) => setFavOnly(e.target.checked)}
              />
              仅收藏
            </label>
            <span className="font-mono text-[11px] text-[var(--text-muted)] tabular-nums">
              {total} 支
            </span>
            <div className="inline-flex rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-0.5">
              <button
                type="button"
                onClick={() => setViewMode("list")}
                title="紧凑列表"
                className={`rounded-sm p-1 ${
                  viewMode === "list"
                    ? "bg-[var(--bg-panel)] text-[var(--accent)]"
                    : "text-[var(--text-muted)]"
                }`}
              >
                <List className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={() => setViewMode("grid")}
                title="视觉网格"
                className={`rounded-sm p-1 ${
                  viewMode === "grid"
                    ? "bg-[var(--bg-panel)] text-[var(--accent)]"
                    : "text-[var(--text-muted)]"
                }`}
              >
                <LayoutGrid className="h-3.5 w-3.5" />
              </button>
            </div>
          </>
        }
      />

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {/* Left Team List */}
        <Panel padded={false} className="overflow-hidden lg:col-span-4">
          {teams.length === 0 ? (
            <div className="p-4">
              <EmptyState title="未找到匹配战队" />
            </div>
          ) : viewMode === "grid" ? (
            <div className="grid max-h-[720px] grid-cols-2 gap-2 overflow-y-auto p-2.5 text-xs tabular-nums">
              {teams.map((t) => {
                const active = selectedId === t.team_id;
                return (
                  <button
                    key={t.team_id}
                    type="button"
                    onClick={() => setSelectedId(t.team_id)}
                    className={`flex flex-col items-center gap-1.5 rounded-md border p-2.5 text-center transition-colors ${
                      active
                        ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                        : "border-[var(--border-subtle)] bg-[var(--bg-inset)] hover:border-[var(--border-strong)]"
                    }`}
                  >
                    <EntityLogo
                      entityType="team"
                      entityId={t.team_id}
                      label={t.canonical_name}
                      size={32}
                    />
                    <div className="w-full truncate font-semibold text-[var(--text-main)]">
                      {t.canonical_name}
                    </div>
                    <div className="font-mono text-[10px] text-[var(--text-muted)]">
                      {t.vrs_rank ? `#${t.vrs_rank}` : "—"} · μ{t.glicko_mu}
                    </div>
                  </button>
                );
              })}
            </div>
          ) : (
            <div className="max-h-[720px] divide-y divide-[var(--border-subtle)] overflow-y-auto text-xs tabular-nums">
              {teams.map((t) => {
                const active = selectedId === t.team_id;
                return (
                  <div
                    key={t.team_id}
                    onClick={() => setSelectedId(t.team_id)}
                    className={`flex cursor-pointer items-center justify-between gap-2 px-3 py-2 transition-colors ${
                      active
                        ? "border-l-2 border-l-[var(--accent)] bg-[var(--accent-soft)]"
                        : "hover:bg-[var(--bg-hover)]"
                    }`}
                  >
                    <div className="flex min-w-0 items-center gap-2.5">
                      <button
                        type="button"
                        aria-label={t.is_favorite ? "取消收藏" : "收藏战队"}
                        onClick={(e) => {
                          e.stopPropagation();
                          toggleFav(t.team_id, !t.is_favorite);
                        }}
                        className={
                          t.is_favorite
                            ? "text-[var(--warn)]"
                            : "text-[var(--text-muted)] hover:text-[var(--warn)]"
                        }
                      >
                        <Star
                          className="h-3.5 w-3.5"
                          fill={t.is_favorite ? "currentColor" : "none"}
                        />
                      </button>
                      <EntityLogo
                        entityType="team"
                        entityId={t.team_id}
                        label={t.canonical_name}
                        size={26}
                      />
                      <div className="min-w-0">
                        <div className="truncate font-semibold text-[var(--text-main)]">
                          {t.canonical_name}
                        </div>
                        <div className="truncate text-[10px] text-[var(--text-muted)]">
                          {t.region} · {t.roster_handles?.slice(0, 5).join(", ") || "暂无阵容"}
                        </div>
                      </div>
                    </div>
                    <div className="shrink-0 text-right font-mono">
                      <div className="font-medium text-[var(--text-main)]">
                        {t.vrs_rank ? `#${t.vrs_rank}` : "—"} · μ{t.glicko_mu}
                      </div>
                      <div className="text-[10px] text-[var(--text-muted)]">
                        {t.recent_form_wl || "—"}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </Panel>

        {/* Right Team Dossier */}
        <div className="space-y-4 lg:col-span-8">
          {loading || !profile ? (
            <SkeletonBlock className="h-72" />
          ) : (
            <>
              <Panel>
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="flex items-center gap-3.5">
                    <EntityLogo
                      entityType="team"
                      entityId={profile.team.team_id}
                      label={profile.team.canonical_name}
                      size={52}
                    />
                    <div>
                      <div className="flex flex-wrap items-center gap-2">
                        <h2 className="text-base font-semibold text-[var(--text-main)]">
                          {profile.team.canonical_name}
                        </h2>
                        <Badge>
                          {profile.team.region}
                          {info?.country_code ? ` · ${info.country_code}` : ""}
                        </Badge>
                        <Badge tone={info?.status === "active" ? "win" : "neutral"}>
                          {info?.status || "unknown"}
                        </Badge>
                      </div>
                      <div className="mt-1.5 flex flex-wrap items-center gap-3 text-xs text-[var(--text-muted)] tabular-nums">
                        <span>
                          VRS:{" "}
                          <strong className="font-mono text-[var(--text-main)]">
                            {info?.vrs_rank
                              ? `#${info.vrs_rank} (${info.vrs_points} pts)`
                              : "暂无"}
                          </strong>
                        </span>
                        <span>
                          Glicko-2:{" "}
                          <strong className="font-mono text-[var(--accent)]">
                            {profile.radar_summary.glicko_mu}
                          </strong>{" "}
                          (±{profile.radar_summary.glicko_phi})
                        </span>
                        <span>
                          Core: <code className="text-[var(--text-main)]">{profile.radar_summary.core_id}</code>
                        </span>
                        <span>
                          共同出战: <strong>{profile.roster?.shared_series_count || 0} 场</strong>
                        </span>
                      </div>
                      {info?.aliases?.length > 0 && (
                        <div className="mt-1 text-[11px] text-[var(--text-muted)]">
                          别名: {info.aliases.map((a: any) => a.alias_name).slice(0, 6).join(" · ")}
                        </div>
                      )}
                      <div className="mt-1 flex flex-wrap items-center gap-2.5 text-[10px] text-[var(--text-muted)]">
                        <span>数据完整度: {Math.round((info?.data_completeness || 0) * 100)}%</span>
                        {info?.last_verified_at_utc && (
                          <span>· 最后核实: {String(info.last_verified_at_utc).slice(0, 16).replace("T", " ")}Z</span>
                        )}
                      </div>
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5">
                    <Button
                      variant="secondary"
                      size="xs"
                      disabled={refreshingOne}
                      onClick={refreshCurrentTeam}
                    >
                      <RefreshCw className={`h-3 w-3 ${refreshingOne ? "motion-spin" : ""}`} />
                      {refreshingOne ? "刷新中…" : "刷新战队"}
                    </Button>
                    <Button
                      variant="secondary"
                      size="xs"
                      onClick={() => navigateTo({ tab: "sandbox", payload: { seedTeamId: profile.team.team_id } })}
                    >
                      <Layers className="h-3 w-3" /> 加入沙盒
                    </Button>
                    <Button
                      variant="secondary"
                      size="xs"
                      onClick={() => toggleFav(profile.team.team_id, !info?.is_favorite)}
                    >
                      <Star
                        className="h-3.5 w-3.5 text-[var(--warn)]"
                        fill={info?.is_favorite ? "currentColor" : "none"}
                      />
                      {info?.is_favorite ? "已收藏" : "收藏"}
                    </Button>
                    <Button
                      variant="accent"
                      size="xs"
                      onClick={() =>
                        navigateTo({
                          tab: "compare",
                          entityId: profile.team.team_id,
                          payload: { kind: "teams", teamA: profile.team.canonical_name },
                        })
                      }
                    >
                      对比分析
                    </Button>
                  </div>
                </div>

                <div className="mt-3.5 border-t border-[var(--border-subtle)] pt-3">
                  <SegmentedControl
                    value={subTab}
                    onChange={setSubTab}
                    options={[
                      { value: "overview", label: "基本资料与阵容" },
                      { value: "roster_intel", label: "阵容智能分析" },
                      { value: "perf", label: "竞技表现与赛程" },
                      { value: "maps", label: "地图池分析" },
                      { value: "predict", label: "特征与不确定性" },
                    ]}
                  />
                </div>
              </Panel>

              {subTab === "roster_intel" && (
                <RosterIntelligencePanel
                  teamId={profile.team.team_id}
                  teamName={profile.team.canonical_name}
                  dark={dark}
                />
              )}

              {subTab === "overview" && (
                <>
                  <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                    <Panel>
                      <SectionHeader
                        title="当前五人阵容 (OpenSkill)"
                        actions={<Users className="h-3.5 w-3.5 text-[var(--text-muted)]" />}
                      />
                      <DataTableWrapper label="战队五人阵容表" maxHeightClass="max-h-72">
                        <table className="text-left text-xs tabular-nums">
                          <thead>
                            <tr className="text-[11px] text-[var(--text-muted)]">
                              <th className="py-1.5 pr-2">选手</th>
                              <th className="py-1.5 px-2">角色</th>
                              <th className="py-1.5 px-2">μ</th>
                              <th className="py-1.5 pl-2">保守评分</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-[var(--border-subtle)]">
                            {(profile.players || []).map((pl: any) => (
                              <tr key={pl.player_id} className="hover:bg-[var(--bg-hover)]">
                                <td className="py-1.5 pr-2">
                                  <EntityLink
                                    entityType="player"
                                    entityId={pl.player_id}
                                    label={pl.handle}
                                    logoSize={20}
                                    showPreview
                                  />
                                </td>
                                <td className="py-1.5 px-2 font-mono text-[var(--text-muted)]">
                                  {pl.role}
                                </td>
                                <td className="py-1.5 px-2 font-mono">{pl.openskill_mu}</td>
                                <td className="py-1.5 pl-2 font-mono font-semibold text-[var(--accent)]">
                                  {pl.conservative_rating}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </DataTableWrapper>
                      <div className="mt-2.5 text-[11px] text-[var(--text-muted)]">
                        教练:{" "}
                        {profile.roster?.coaches?.length
                          ? profile.roster.coaches.map((c: any) => c.handle).join(", ")
                          : "暂无记录"}{" "}
                        · 替补:{" "}
                        {profile.roster?.subs?.length
                          ? profile.roster.subs.map((s: any) => s.handle).join(", ")
                          : "暂无记录"}
                      </div>
                    </Panel>

                    <Panel>
                      <SectionHeader title="基本资料与近期阵容变动" />
                      <div className="mb-3 grid grid-cols-2 gap-2 text-xs">
                        <div className="rounded-sm bg-[var(--bg-inset)] p-2.5">
                          <div className="text-[10px] text-[var(--text-muted)]">所属俱乐部</div>
                          <div className="mt-0.5 font-medium">
                            {info?.club_name || "未录入俱乐部字段"}
                          </div>
                        </div>
                        <div className="rounded-sm bg-[var(--bg-inset)] p-2.5">
                          <div className="text-[10px] text-[var(--text-muted)]">建队年份 / 官网</div>
                          <div className="mt-0.5 truncate font-medium">
                            {info?.founded_year || "未知"} · {info?.website_url || "未知"}
                          </div>
                        </div>
                      </div>
                      <div className="max-h-44 space-y-1 overflow-y-auto text-xs tabular-nums">
                        {(profile.roster?.roster_timeline || [])
                          .slice(-10)
                          .reverse()
                          .map((rt: any, idx: number) => (
                            <div
                              key={idx}
                              className="flex items-center justify-between border-b border-[var(--border-subtle)] py-1.5 last:border-b-0"
                            >
                              <span className="flex items-center gap-2">
                                <code className="text-[10px] text-[var(--text-muted)]">
                                  {rt.date}
                                </code>
                                <EntityLink
                                  entityType="player"
                                  entityId={rt.player_id}
                                  label={rt.handle}
                                  showLogo={false}
                                />
                              </span>
                              <span className="font-mono text-[10px] text-[var(--text-muted)]">
                                {rt.role}
                              </span>
                            </div>
                          ))}
                      </div>
                    </Panel>
                  </div>

                  <Panel>
                    <SectionHeader title="历史比赛记录" meta="最近 12 场" />
                    <div className="divide-y divide-[var(--border-subtle)] text-xs tabular-nums">
                      {(profile.recent_matches || []).slice(0, 12).map((m: any) => {
                        const won = m.winner_team_id === profile.team.team_id;
                        return (
                          <div
                            key={m.series_id}
                            className="flex flex-wrap items-center justify-between gap-2 py-2"
                          >
                            <div className="flex items-center gap-2">
                              <span
                                className={`inline-flex h-5 w-5 items-center justify-center rounded-sm font-mono text-[10px] font-semibold ${
                                  won
                                    ? "bg-[var(--win-soft)] text-[var(--win)]"
                                    : "bg-[var(--loss-soft)] text-[var(--loss)]"
                                }`}
                              >
                                {won ? "W" : "L"}
                              </span>
                              <span className="font-mono text-[10px] text-[var(--text-muted)]">
                                {m.scheduled_at_utc?.slice(0, 10)}
                              </span>
                              <EntityLink
                                entityType="match"
                                entityId={m.series_id}
                                label={`${m.team1_name} ${m.team1_score}:${m.team2_score} ${m.team2_name}`}
                                showLogo={false}
                              />
                            </div>
                            <EntityLink
                              entityType="event"
                              entityId={m.tournament_id}
                              label={m.tournament_name}
                              showLogo={false}
                              className="text-[11px] text-[var(--text-muted)]"
                            />
                          </div>
                        );
                      })}
                    </div>
                  </Panel>
                </>
              )}

              {subTab === "perf" && perf && (
                <div className="space-y-4">
                  <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                    {profile.vrs_history?.length > 0 && (
                      <Panel>
                        <SectionHeader title="VRS 官方积分趋势" />
                        <EChartBox option={vrsOption} height={195} dark={dark} />
                      </Panel>
                    )}
                    {perf.glicko_history?.length > 0 && (
                      <Panel>
                        <SectionHeader title="Glicko-2 实力评级趋势" />
                        <EChartBox option={glickoOption} height={195} dark={dark} />
                      </Panel>
                    )}
                  </div>

                  <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                    <Panel>
                      <SectionHeader title="时间窗口 / 赛制 / 对手质量" />
                      <DataTableWrapper label="战队分段统计表" maxHeightClass="max-h-80">
                        <table className="text-left text-xs tabular-nums">
                          <thead>
                            <tr className="text-[11px] text-[var(--text-muted)]">
                              <th className="py-1.5 pr-2">维度</th>
                              <th className="py-1.5 px-2">场次</th>
                              <th className="py-1.5 px-2">胜-负</th>
                              <th className="py-1.5 px-2">胜率</th>
                              <th className="py-1.5 pl-2">回合差</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-[var(--border-subtle)]">
                            {(
                              [
                                ["近 5 场", perf.windows.last_5],
                                ["近 10 场", perf.windows.last_10],
                                ["近 20 场", perf.windows.last_20],
                                ["近 30 天", perf.windows.days_30],
                                ["近 90 天", perf.windows.days_90],
                                ["近 180 天", perf.windows.days_180],
                                ["BO1", perf.by_best_of.bo1],
                                ["BO3", perf.by_best_of.bo3],
                                ["BO5", perf.by_best_of.bo5],
                                ["LAN 线下", perf.by_environment.lan],
                                ["Online 线上", perf.by_environment.online],
                                ["vs Top 10", perf.by_opponent_tier.top10],
                                ["vs Top 11-30", perf.by_opponent_tier.top11_30],
                              ] as [string, any][]
                            ).map(([lbl, w]) => (
                              <tr key={lbl}>
                                <td className="py-1.5 pr-2">{lbl}</td>
                                <td className="py-1.5 px-2 font-mono">{w.series_played}</td>
                                <td className="py-1.5 px-2 font-mono">
                                  {w.wins}-{w.losses}
                                </td>
                                <td className="py-1.5 px-2 font-mono">
                                  {w.win_rate !== null
                                    ? `${(w.win_rate * 100).toFixed(1)}%`
                                    : "—"}
                                </td>
                                <td className="py-1.5 pl-2 font-mono">
                                  {w.avg_round_diff !== null
                                    ? w.avg_round_diff > 0
                                      ? `+${w.avg_round_diff}`
                                      : w.avg_round_diff
                                    : "—"}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </DataTableWrapper>
                    </Panel>

                    <Panel>
                      <SectionHeader title="历史赛事战绩" />
                      <div className="max-h-80 space-y-1.5 overflow-y-auto text-xs tabular-nums">
                        {(perf.event_results || []).map((ev: any) => (
                          <div
                            key={ev.tournament_id}
                            className="flex items-center justify-between rounded-sm bg-[var(--bg-inset)] px-2.5 py-1.5"
                          >
                            <EntityLink
                              entityType="event"
                              entityId={ev.tournament_id}
                              label={ev.tournament_name}
                              logoSize={16}
                            />
                            <span className="shrink-0 font-mono text-[11px] text-[var(--text-muted)]">
                              {ev.wins}W-{ev.losses}L · {ev.last_stage}
                            </span>
                          </div>
                        ))}
                      </div>
                    </Panel>
                  </div>
                </div>
              )}

              {subTab === "maps" && (
                <div className="grid grid-cols-1 gap-4 md:grid-cols-12">
                  <Panel className="md:col-span-5">
                    <SectionHeader title="服役地图收缩实力 (附样本量)" />
                    <EChartBox option={mapRadarOption} height={265} dark={dark} />
                  </Panel>
                  <Panel className="md:col-span-7">
                    <SectionHeader title="地图池详细矩阵" />
                    <DataTableWrapper label="战队地图池详情表" maxHeightClass="max-h-96">
                      <table className="text-left text-xs tabular-nums">
                        <thead>
                          <tr className="text-[11px] text-[var(--text-muted)]">
                            <th className="py-1.5 pr-2">地图</th>
                            <th className="py-1.5 px-2">场次</th>
                            <th className="py-1.5 px-2">胜率</th>
                            <th className="py-1.5 px-2">收缩 μ (±φ)</th>
                            <th className="py-1.5 px-2">CT / T</th>
                            <th className="py-1.5 px-2">Ban 倾向</th>
                            <th className="py-1.5 pl-2">近5</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[var(--border-subtle)]">
                          {mapPoolList.map((m: any) => (
                            <tr key={m.map_name} className="hover:bg-[var(--bg-hover)]">
                              <td className="py-1.5 pr-2">
                                <EntityLink
                                  entityType="map"
                                  entityId={m.map_id}
                                  label={m.map_name}
                                  logoSize={18}
                                />
                              </td>
                              <td className="py-1.5 px-2 font-mono">
                                {m.played}
                                <span className="ml-1 text-[10px] text-[var(--text-muted)]">
                                  ({m.sample_confidence})
                                </span>
                              </td>
                              <td className="py-1.5 px-2 font-mono">
                                {m.win_rate !== null
                                  ? `${(m.win_rate * 100).toFixed(0)}%`
                                  : "—"}
                              </td>
                              <td className="py-1.5 px-2 font-mono">
                                {m.shrunk_mu} (±{m.eff_phi})
                              </td>
                              <td className="py-1.5 px-2 font-mono">
                                {m.ct_win_rate !== null
                                  ? `${(m.ct_win_rate * 100).toFixed(0)}% / ${(
                                      m.t_win_rate * 100
                                    ).toFixed(0)}%`
                                  : "—"}
                              </td>
                              <td className="py-1.5 px-2 font-mono">
                                {(m.derived_ban_propensity * 100).toFixed(0)}%
                              </td>
                              <td className="py-1.5 pl-2 font-mono text-[10px]">
                                {m.recent_last5 || "—"}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </DataTableWrapper>
                  </Panel>
                </div>
              )}

              {subTab === "predict" && pred && (
                <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                  <Panel>
                    <SectionHeader title="原始统计 vs 派生特征" />
                    <div className="space-y-2.5 text-xs tabular-nums">
                      <div className="rounded-md bg-[var(--bg-inset)] p-2.5">
                        <div className="text-[10px] font-semibold text-[var(--accent)]">
                          原始统计 (Raw Stats)
                        </div>
                        <div className="mt-1">
                          VRS Points: {pred.raw_stats.vrs_points ?? "暂无"} · 近90天:{" "}
                          {pred.raw_stats.recent_series_90d} 场 · 历史总赛次:{" "}
                          {pred.raw_stats.all_time_series} 场
                        </div>
                      </div>
                      <div className="rounded-md bg-[var(--bg-inset)] p-2.5">
                        <div className="text-[10px] font-semibold text-[var(--win)]">
                          派生特征 (Derived Features)
                        </div>
                        <div className="mt-1">
                          对手质量校正 EWMA: {pred.derived_features.opponent_adjusted_form_ewma}
                        </div>
                        <div>
                          阵容磨合指数: {pred.derived_features.roster_cohesion_index} · LAN偏置:{" "}
                          {pred.derived_features.lan_bias}
                        </div>
                      </div>
                      <div className="rounded-md bg-[var(--bg-inset)] p-2.5">
                        <div className="text-[10px] font-semibold text-[var(--warn)]">
                          模型评级与不确定性
                        </div>
                        <div className="mt-1">
                          Glicko-2 μ={pred.model_ratings.glicko_mu} (±
                          {pred.model_ratings.glicko_phi}) · OpenSkill汇总=
                          {pred.model_ratings.openskill_roster_mu}
                        </div>
                        <div className="mt-1 text-[11px] text-[var(--text-muted)]">
                          {pred.model_uncertainty.uncertainty_note}
                        </div>
                      </div>
                    </div>
                  </Panel>

                  <Panel>
                    <SectionHeader title="情景调整记录 (Intel Adjustments)" />
                    {pred.intel_adjustments?.length ? (
                      <div className="space-y-2 text-xs">
                        {pred.intel_adjustments.map((adj: any) => (
                          <div
                            key={adj.adj_id}
                            className="rounded-md border border-[var(--warn-border)] bg-[var(--warn-soft)] p-2.5"
                          >
                            <div className="font-mono font-semibold text-[var(--warn)]">
                              {adj.event_type} · Δlogit={adj.logit_delta}
                            </div>
                            <div className="mt-0.5 text-[var(--text-main)]">{adj.reason}</div>
                          </div>
                        ))}
                      </div>
                    ) : (
                      <EmptyState
                        title="无生效情景调整"
                        description="当前评估完全基于客观历史统计与双时态时点状态。"
                      />
                    )}
                  </Panel>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
