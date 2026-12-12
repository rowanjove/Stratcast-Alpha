import { useEffect, useState } from "react";
import { Info, RefreshCw, Search, Star } from "lucide-react";
import { api } from "../api/client";
import { EntityLink } from "../components/EntityLink";
import { EntityLogo } from "../components/EntityLogo";
import {
  Badge,
  Button,
  DataTableWrapper,
  EmptyState,
  PageHeader,
  Panel,
  SectionHeader,
  SkeletonBlock,
} from "../components/ui/Primitives";
import { useNav } from "../context/NavigationContext";

export function PlayersArchive() {
  const { route, navigateTo, recordRecent, setBreadcrumbLabel } = useNav();
  const [query, setQuery] = useState("");
  const [role, setRole] = useState("all");
  const [activeOnly, setActiveOnly] = useState(false);
  const [sortBy, setSortBy] = useState("rating");
  const [players, setPlayers] = useState<any[]>([]);
  const [total, setTotal] = useState(0);
  const [selectedId, setSelectedId] = useState<string>(route.entityId || "");
  const [dossier, setDossier] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [refreshingOne, setRefreshingOne] = useState(false);

  useEffect(() => {
    if (route.tab === "database" && route.subTab === "players" && route.entityId) {
      setSelectedId(route.entityId);
    }
  }, [route]);

  const refreshCurrentPlayer = async () => {
    if (!selectedId) return;
    setRefreshingOne(true);
    try {
      await api.refreshPlayer(selectedId);
      const res = await api.playerDossier(selectedId);
      setDossier(res.data);
      loadPlayers();
    } finally {
      setRefreshingOne(false);
    }
  };

  const loadPlayers = () => {
    api
      .players({
        q: query,
        role,
        active_only: activeOnly,
        sort_by: sortBy,
        limit: 120,
      })
      .then((res) => {
        const list = res.data.players || [];
        setPlayers(list);
        setTotal(res.data.total || list.length);
        if (!selectedId && list.length > 0) {
          setSelectedId(list[0].player_id);
        }
      })
      .catch(() => {});
  };

  useEffect(() => {
    const t = setTimeout(loadPlayers, 150);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [query, role, activeOnly, sortBy]);

  useEffect(() => {
    if (!selectedId) return;
    setLoading(true);
    api
      .playerDossier(selectedId)
      .then((res) => {
        setDossier(res.data);
        const bi = res.data?.basic_info;
        if (bi) {
          setBreadcrumbLabel(bi.canonical_handle);
          recordRecent({
            entityType: "player",
            entityId: bi.player_id,
            label: bi.canonical_handle,
            subtitle: bi.current_team?.team_name || bi.primary_role,
          });
        }
      })
      .catch(() => {})
      .finally(() => setLoading(false));
  }, [selectedId, recordRecent, setBreadcrumbLabel]);

  const toggleFav = (pid: string, active: boolean) => {
    api.setFavorite("player", pid, active).then(() => {
      loadPlayers();
      if (dossier?.basic_info?.player_id === pid) {
        setDossier((d: any) =>
          d ? { ...d, basic_info: { ...d.basic_info, is_favorite: active } } : d
        );
      }
    });
  };

  const b = dossier?.basic_info;
  const os = dossier?.rating_metrics?.stratcast_openskill_v1;
  const ext = dossier?.rating_metrics?.external_scoreboard_stats;
  const ms = dossier?.match_stats;

  return (
    <div className="space-y-4">
      <PageHeader
        title="选手资料库"
        subtitle="统一头像裁切、职业角色、OpenSkill 保守评级、分图出场胜率与共战队友网络"
        actions={
          <>
            <div className="relative w-52">
              <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-[var(--text-muted)]" />
              <input
                type="text"
                placeholder="搜索选手 ID / 姓名 / 别名…"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] py-1.5 pl-8 pr-2.5 text-xs"
              />
            </div>
            <select
              aria-label="筛选角色"
              value={role}
              onChange={(e) => setRole(e.target.value)}
              className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2 py-1.5"
            >
              <option value="all">全部角色</option>
              <option value="igl">IGL</option>
              <option value="awp">AWP</option>
              <option value="rifler">Rifler</option>
              <option value="coach">Coach</option>
              <option value="unknown">Unknown</option>
            </select>
            <select
              aria-label="排序方式"
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value)}
              className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2 py-1.5"
            >
              <option value="rating">按 OpenSkill 保守评分</option>
              <option value="series_played">按出场数</option>
              <option value="win_rate">按系列赛胜率</option>
              <option value="handle">按选手 ID</option>
            </select>
            <label className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-2 py-1.5">
              <input
                type="checkbox"
                checked={activeOnly}
                onChange={(e) => setActiveOnly(e.target.checked)}
              />
              仅近180天活跃
            </label>
            <span className="font-mono text-[11px] text-[var(--text-muted)] tabular-nums">
              {total} 名
            </span>
          </>
        }
      />

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <Panel padded={false} className="overflow-hidden lg:col-span-4">
          {players.length === 0 ? (
            <div className="p-4">
              <EmptyState title="未找到匹配选手" />
            </div>
          ) : (
            <div className="max-h-[700px] divide-y divide-[var(--border-subtle)] overflow-y-auto text-xs tabular-nums">
              {players.map((p) => {
                const active = selectedId === p.player_id;
                return (
                  <div
                    key={p.player_id}
                    onClick={() => setSelectedId(p.player_id)}
                    className={`flex cursor-pointer items-center justify-between gap-2 px-3 py-2 transition-colors ${
                      active
                        ? "border-l-2 border-l-[var(--accent)] bg-[var(--accent-soft)]"
                        : "hover:bg-[var(--bg-hover)]"
                    }`}
                  >
                    <div className="flex min-w-0 items-center gap-2.5">
                      <EntityLogo
                        entityType="player"
                        variant="avatar"
                        entityId={p.player_id}
                        label={p.canonical_handle}
                        size={30}
                      />
                      <div className="min-w-0">
                        <div className="truncate font-semibold text-[var(--text-main)]">
                          {p.canonical_handle}
                        </div>
                        <div className="truncate text-[10px] text-[var(--text-muted)]">
                          {p.current_team_name || "自由身 / 未知"} · {p.primary_role}
                        </div>
                      </div>
                    </div>
                    <div className="shrink-0 text-right font-mono">
                      <div className="font-semibold text-[var(--accent)]">
                        {p.conservative_rating}
                      </div>
                      <div className="text-[10px] text-[var(--text-muted)]">
                        n={p.series_played}
                        {p.series_win_rate !== null
                          ? ` · ${(p.series_win_rate * 100).toFixed(0)}%`
                          : ""}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </Panel>

        <div className="space-y-4 lg:col-span-8">
          {loading || !dossier ? (
            <SkeletonBlock className="h-64" />
          ) : (
            <>
              <Panel>
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="flex items-center gap-3.5">
                    <EntityLogo
                      entityType="player"
                      variant="avatar"
                      entityId={b.player_id}
                      label={b.canonical_handle}
                      size={64}
                      className="border border-[var(--border-strong)] bg-[var(--bg-inset)]"
                    />
                    <div>
                      <div className="flex flex-wrap items-center gap-2">
                        <h2 className="text-base font-semibold text-[var(--text-main)]">
                          {b.canonical_handle}
                        </h2>
                        {b.real_name && (
                          <span className="text-xs text-[var(--text-muted)]">
                            {b.real_name}
                          </span>
                        )}
                        <Badge tone="accent">{b.primary_role}</Badge>
                      </div>
                      <div className="mt-1.5 flex flex-wrap items-center gap-3 text-xs text-[var(--text-muted)]">
                        <span>
                          战队:{" "}
                          {b.current_team ? (
                            <EntityLink
                              entityType="team"
                              entityId={b.current_team.team_id}
                              label={b.current_team.team_name}
                              showPreview
                            />
                          ) : (
                            "未知"
                          )}
                        </span>
                        <span>国籍: {b.country_code || "未知"}</span>
                        <span>年龄: {b.age ?? "未录入"}</span>
                      </div>
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <Button
                      variant="secondary"
                      size="xs"
                      disabled={refreshingOne}
                      onClick={refreshCurrentPlayer}
                    >
                      <RefreshCw className={`h-3 w-3 ${refreshingOne ? "motion-spin" : ""}`} />
                      {refreshingOne ? "刷新中…" : "刷新选手"}
                    </Button>
                    <Button
                      variant="secondary"
                      size="xs"
                      onClick={() => toggleFav(b.player_id, !b.is_favorite)}
                    >
                      <Star
                        className="h-3.5 w-3.5 text-[var(--warn)]"
                        fill={b.is_favorite ? "currentColor" : "none"}
                      />
                      {b.is_favorite ? "已收藏" : "收藏"}
                    </Button>
                    <Button
                      variant="accent"
                      size="xs"
                      onClick={() =>
                        navigateTo({
                          tab: "compare",
                          payload: { kind: "players", playerA: b.canonical_handle },
                        })
                      }
                    >
                      选手对比
                    </Button>
                  </div>
                </div>

                <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2">
                  <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-3 text-xs tabular-nums">
                    <div className="font-mono text-[11px] font-semibold text-[var(--accent)]">
                      {os.metric_version}
                    </div>
                    <div className="mt-2 grid grid-cols-3 gap-2 font-mono">
                      <div>
                        <div className="text-[10px] text-[var(--text-muted)]">μ / σ</div>
                        <div>
                          {os.mu} / ±{os.sigma}
                        </div>
                      </div>
                      <div>
                        <div className="text-[10px] text-[var(--text-muted)]">保守评级</div>
                        <div className="font-bold text-[var(--win)]">
                          {os.conservative_rating}
                        </div>
                      </div>
                      <div>
                        <div className="text-[10px] text-[var(--text-muted)]">置信度 (n)</div>
                        <div>
                          {os.confidence_label} ({os.series_sample})
                        </div>
                      </div>
                    </div>
                  </div>

                  <div className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-3 text-xs">
                    <div className="flex items-center gap-1.5 font-medium text-[var(--text-secondary)]">
                      <Info className="h-3.5 w-3.5 text-[var(--text-muted)]" />
                      外部记分板统计说明 (HLTV 2.1 / ADR / KAST)
                    </div>
                    <p className="mt-1 text-[11px] leading-relaxed text-[var(--text-muted)]">
                      {ext.reason}
                    </p>
                  </div>
                </div>
              </Panel>

              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                <Panel>
                  <SectionHeader
                    title="地图表现统计"
                    meta={`${ms.maps_played} 张地图`}
                  />
                  <DataTableWrapper label="选手地图胜率表" maxHeightClass="max-h-72">
                    <table className="text-left text-xs tabular-nums">
                      <thead>
                        <tr className="text-[11px] text-[var(--text-muted)]">
                          <th className="py-1.5 pr-2">地图</th>
                          <th className="py-1.5 px-2">场次</th>
                          <th className="py-1.5 px-2">胜场</th>
                          <th className="py-1.5 pl-2">胜率</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-[var(--border-subtle)]">
                        {(ms.by_map || []).map((m: any) => (
                          <tr key={m.map_name} className="hover:bg-[var(--bg-hover)]">
                            <td className="py-1.5 pr-2 font-medium">{m.map_name}</td>
                            <td className="py-1.5 px-2 font-mono">{m.played}</td>
                            <td className="py-1.5 px-2 font-mono">{m.wins}</td>
                            <td className="py-1.5 pl-2 font-mono">
                              {m.win_rate !== null
                                ? `${(m.win_rate * 100).toFixed(1)}%`
                                : "—"}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </DataTableWrapper>
                </Panel>

                <Panel>
                  <SectionHeader title="共战队友 & 历史效力战队" />
                  <div className="mb-2.5 flex flex-wrap gap-1.5">
                    {(b.historical_teams || []).map((ht: any) => (
                      <EntityLink
                        key={ht.team_id}
                        entityType="team"
                        entityId={ht.team_id}
                        label={ht.team_name}
                        logoSize={14}
                        className="rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-2 py-0.5 text-[11px]"
                      />
                    ))}
                  </div>
                  <div className="max-h-52 space-y-1 overflow-y-auto text-xs tabular-nums">
                    {(dossier.teammates || []).map((tm: any) => (
                      <div
                        key={tm.player_id}
                        className="flex items-center justify-between border-b border-[var(--border-subtle)] py-1.5 last:border-b-0"
                      >
                        <EntityLink
                          entityType="player"
                          entityId={tm.player_id}
                          label={tm.handle}
                          logoSize={18}
                        />
                        <span className="font-mono text-[11px] text-[var(--text-muted)]">
                          共战 {tm.shared_series} 场 · {(tm.win_rate * 100).toFixed(0)}%
                        </span>
                      </div>
                    ))}
                  </div>
                </Panel>
              </div>

              <Panel>
                <SectionHeader title="最近比赛记录" />
                <div className="divide-y divide-[var(--border-subtle)] text-xs tabular-nums">
                  {(dossier.recent_matches || []).map((m: any) => (
                    <div
                      key={m.series_id}
                      className="flex flex-wrap items-center justify-between gap-2 py-2"
                    >
                      <div className="flex items-center gap-2">
                        <span
                          className={`inline-flex h-5 w-5 items-center justify-center rounded-sm font-mono text-[10px] font-semibold ${
                            m.won
                              ? "bg-[var(--win-soft)] text-[var(--win)]"
                              : "bg-[var(--loss-soft)] text-[var(--loss)]"
                          }`}
                        >
                          {m.won ? "W" : "L"}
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
                  ))}
                </div>
              </Panel>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
