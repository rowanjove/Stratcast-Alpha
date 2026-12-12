import { useEffect, useState } from "react";
import { History, Search } from "lucide-react";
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
  ProbBar,
  SectionHeader,
  SkeletonBlock,
} from "../components/ui/Primitives";
import { useNav } from "../context/NavigationContext";

export function MatchesArchive() {
  const { route, setBreadcrumbLabel } = useNav();
  const [query, setQuery] = useState("");
  const [bestOf, setBestOf] = useState<string>("");
  const [matches, setMatches] = useState<any[]>([]);
  const [total, setTotal] = useState(0);
  const [selectedId, setSelectedId] = useState<string>(route.entityId || "");
  const [dossier, setDossier] = useState<any>(null);
  const [replayLoading, setReplayLoading] = useState(false);

  useEffect(() => {
    if (route.tab === "database" && route.subTab === "matches" && route.entityId) {
      setSelectedId(route.entityId);
    }
  }, [route]);

  useEffect(() => {
    const t = setTimeout(() => {
      api
        .matches({
          q: query || undefined,
          best_of: bestOf ? Number(bestOf) : undefined,
          limit: 80,
        })
        .then((res) => {
          const list = res.data.matches || [];
          setMatches(list);
          setTotal(res.data.total || list.length);
          if (!selectedId && list.length > 0) {
            setSelectedId(list[0].series_id);
          }
        })
        .catch(() => {});
    }, 150);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [query, bestOf]);

  const loadDossier = (sid: string, includeReplay = false) => {
    if (!sid) return;
    if (includeReplay) setReplayLoading(true);
    api
      .matchDossier(sid, includeReplay)
      .then((res) => {
        setDossier(res.data);
        const m = res.data?.match;
        if (m) {
          setBreadcrumbLabel(`${m.team1_name} vs ${m.team2_name}`);
        }
      })
      .catch(() => {})
      .finally(() => setReplayLoading(false));
  };

  useEffect(() => {
    if (selectedId) loadDossier(selectedId, false);
  }, [selectedId]);

  const m = dossier?.match;
  const lineups = dossier?.lineups;
  const pred = dossier?.prediction;

  return (
    <div className="space-y-4">
      <PageHeader
        title="历史对局档案"
        subtitle="完整职业系列赛比分、单图 CT/T 半场明细、历史赛时五人阵容及严格赛前时点重演"
        actions={
          <>
            <div className="relative w-60">
              <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-[var(--text-muted)]" />
              <input
                type="text"
                placeholder="搜索战队名或赛事名…"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                className="w-full rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] py-1.5 pl-8 pr-2.5 text-xs"
              />
            </div>
            <select
              aria-label="赛制筛选"
              value={bestOf}
              onChange={(e) => setBestOf(e.target.value)}
              className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2.5 py-1.5"
            >
              <option value="">全部赛制 (BO1/3/5)</option>
              <option value="1">BO1</option>
              <option value="3">BO3</option>
              <option value="5">BO5</option>
            </select>
            <span className="font-mono text-[11px] text-[var(--text-muted)] tabular-nums">
              {total} 场
            </span>
          </>
        }
      />

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <Panel padded={false} className="overflow-hidden lg:col-span-5">
          {matches.length === 0 ? (
            <div className="p-4">
              <EmptyState title="暂无匹配对局记录" />
            </div>
          ) : (
            <div className="max-h-[700px] divide-y divide-[var(--border-subtle)] overflow-y-auto text-xs tabular-nums">
              {matches.map((row) => {
                const active = selectedId === row.series_id;
                return (
                  <button
                    key={row.series_id}
                    type="button"
                    onClick={() => setSelectedId(row.series_id)}
                    className={`flex w-full items-center justify-between gap-2 px-3 py-2 text-left transition-colors ${
                      active
                        ? "border-l-2 border-l-[var(--accent)] bg-[var(--accent-soft)]"
                        : "hover:bg-[var(--bg-hover)]"
                    }`}
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center gap-1.5 font-medium">
                        <EntityLogo entityType="team" entityId={row.team1_id || ""} size={18} />
                        <span className="truncate">{row.team1_name}</span>
                        <span className="font-mono font-bold text-[var(--accent)]">
                          {row.team1_score}:{row.team2_score}
                        </span>
                        <span className="truncate">{row.team2_name}</span>
                        <EntityLogo entityType="team" entityId={row.team2_id || ""} size={18} />
                      </div>
                      <div className="mt-0.5 truncate text-[10px] text-[var(--text-muted)]">
                        {row.tournament_name} · {row.round_label} · BO{row.best_of}
                      </div>
                    </div>
                    <span className="shrink-0 font-mono text-[10px] text-[var(--text-muted)]">
                      {row.scheduled_at_utc?.slice(0, 10)}
                    </span>
                  </button>
                );
              })}
            </div>
          )}
        </Panel>

        <div className="space-y-4 lg:col-span-7">
          {!m ? (
            <SkeletonBlock className="h-56" />
          ) : (
            <>
              <Panel>
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-[var(--text-muted)]">
                  <EntityLink
                    entityType="event"
                    entityId={m.tournament_id}
                    label={m.tournament_name}
                  />
                  <div className="flex items-center gap-2">
                    <span className="font-mono">
                      {m.stage_name} · {m.round_label} · BO{m.best_of} ·{" "}
                      {m.scheduled_at_utc?.slice(0, 16)}Z
                    </span>
                    <Badge tone="neutral">历史对局档案 · 仅研究与复盘</Badge>
                  </div>
                </div>

                <div className="mt-4 flex items-center justify-between gap-4">
                  <div className="flex min-w-0 flex-1 items-center gap-3">
                    <EntityLogo entityType="team" entityId={m.team1_id || ""} size={42} />
                    <EntityLink
                      entityType="team"
                      entityId={m.team1_id || ""}
                      label={m.team1_name}
                      showLogo={false}
                      showPreview
                      className="text-base font-semibold"
                    />
                  </div>
                  <div className="shrink-0 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-4 py-1.5 font-mono text-xl font-bold tabular-nums">
                    {m.team1_score} : {m.team2_score}
                  </div>
                  <div className="flex min-w-0 flex-1 items-center justify-end gap-3 text-right">
                    <EntityLink
                      entityType="team"
                      entityId={m.team2_id || ""}
                      label={m.team2_name}
                      showLogo={false}
                      showPreview
                      className="text-base font-semibold"
                    />
                    <EntityLogo entityType="team" entityId={m.team2_id || ""} size={42} />
                  </div>
                </div>

                <div className="mt-4 grid grid-cols-1 gap-3 border-t border-[var(--border-subtle)] pt-3 text-xs md:grid-cols-2">
                  {[
                    { name: m.team1_name, roster: lineups.team1, src: lineups.team1_source },
                    { name: m.team2_name, roster: lineups.team2, src: lineups.team2_source },
                  ].map((side, i) => (
                    <div key={i}>
                      <div className="mb-1.5 text-[10px] text-[var(--text-muted)]">
                        {side.name} 赛时出战阵容 ({side.src})
                      </div>
                      {side.roster?.length ? (
                        <div className="flex flex-wrap gap-1.5">
                          {side.roster.map((pl: any) => (
                            <EntityLink
                              key={pl.player_id}
                              entityType="player"
                              entityId={pl.player_id}
                              label={pl.handle}
                              logoSize={16}
                              className="rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-2 py-0.5"
                            />
                          ))}
                        </div>
                      ) : (
                        <span className="text-[var(--text-muted)]">
                          未记录当时五人阵容（严禁混用当前阵容）
                        </span>
                      )}
                    </div>
                  ))}
                </div>
              </Panel>

              <Panel>
                <SectionHeader
                  title="单图比分与 CT / T 半场明细"
                  meta={`地图池时代: ${m.era_id}`}
                />
                <DataTableWrapper label="单图比分明细表" maxHeightClass="max-h-72">
                  <table className="text-left text-xs tabular-nums">
                    <thead>
                      <tr className="text-[11px] text-[var(--text-muted)]">
                        <th className="py-1.5 pr-2">#</th>
                        <th className="py-1.5 px-2">地图</th>
                        <th className="py-1.5 px-2">{m.team1_name} (CT/T)</th>
                        <th className="py-1.5 px-2">{m.team2_name} (CT/T)</th>
                        <th className="py-1.5 pl-2">OT</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--border-subtle)]">
                      {(dossier.maps || []).map((mp: any) => (
                        <tr key={mp.map_number} className="hover:bg-[var(--bg-hover)]">
                          <td className="py-1.5 pr-2 font-mono">{mp.map_number}</td>
                          <td className="py-1.5 px-2">
                            <EntityLink
                              entityType="map"
                              entityId={mp.map_name}
                              label={mp.map_name}
                              logoSize={18}
                            />
                          </td>
                          <td
                            className={`py-1.5 px-2 font-mono ${
                              mp.winner_slot === 1 ? "font-bold text-[var(--win)]" : ""
                            }`}
                          >
                            {mp.team1_total_rounds} ({mp.team1_ct_rounds ?? "-"}/
                            {mp.team1_t_rounds ?? "-"})
                          </td>
                          <td
                            className={`py-1.5 px-2 font-mono ${
                              mp.winner_slot === 2 ? "font-bold text-[var(--win)]" : ""
                            }`}
                          >
                            {mp.team2_total_rounds} ({mp.team2_ct_rounds ?? "-"}/
                            {mp.team2_t_rounds ?? "-"})
                          </td>
                          <td className="py-1.5 pl-2 font-mono text-[var(--text-muted)]">
                            {mp.overtime_count || 0}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </DataTableWrapper>
                {!dossier.veto_data_available && (
                  <div className="mt-2 text-[11px] text-[var(--text-muted)]">
                    BP 记录状态: 当前数据源页面未包含逐手 Ban/Pick 序列。
                  </div>
                )}
              </Panel>

              <Panel>
                <SectionHeader
                  title="赛前预测与时点回测记录"
                  actions={
                    !pred &&
                    m.team1_id &&
                    m.team2_id && (
                      <Button
                        variant="accent"
                        size="xs"
                        disabled={replayLoading}
                        onClick={() => loadDossier(m.series_id, true)}
                      >
                        <History className="h-3.5 w-3.5" />
                        {replayLoading ? "正在运行 PIT 回放…" : "运行赛前时点重演"}
                      </Button>
                    )
                  }
                />
                {pred ? (
                  <div className="space-y-2 text-xs tabular-nums">
                    <div className="flex flex-wrap items-center gap-2">
                      <Badge tone="warn">
                        {pred.prediction_kind === "saved_pre_match"
                          ? "真实赛前保存快照"
                          : "历史时点重演 (PIT Replay)"}
                      </Badge>
                      <span className="font-mono text-[11px] text-[var(--text-muted)]">
                        {pred.model_id} ({pred.model_version}) @ {pred.as_of_utc}
                      </span>
                    </div>
                    {pred.disclaimer && (
                      <div className="text-[11px] text-[var(--warn)]">{pred.disclaimer}</div>
                    )}
                    <div className="flex items-center justify-between font-mono text-sm font-semibold">
                      <span className="text-[var(--accent)]">
                        {m.team1_name} {(pred.payload.win_prob_a * 100).toFixed(1)}%
                      </span>
                      <span className="text-[var(--warn)]">
                        {(pred.payload.win_prob_b * 100).toFixed(1)}% {m.team2_name}
                      </span>
                    </div>
                    <ProbBar probA={pred.payload.win_prob_a} height={8} showCenterTick />
                  </div>
                ) : (
                  <div className="text-xs text-[var(--text-muted)]">
                    无赛前持久化预测快照（点击右上按钮可执行截止至开赛前 1 分钟的严格无泄露重演）。
                  </div>
                )}
              </Panel>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
