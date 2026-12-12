import { useEffect, useMemo, useState } from "react";
import { Map as MapIcon } from "lucide-react";
import { api } from "../api/client";
import { EntityLink } from "../components/EntityLink";
import { EntityLogo } from "../components/EntityLogo";
import { MapRadarViewer } from "../components/MapRadarViewer";
import {
  Badge,
  DataTableWrapper,
  PageHeader,
  Panel,
  ProbBar,
  SectionHeader,
  SegmentedControl,
} from "../components/ui/Primitives";
import { useNav } from "../context/NavigationContext";

interface Props {
  dark: boolean;
}

export function MapsArchive({ dark }: Props) {
  const { route, recordRecent, setBreadcrumbLabel } = useNav();
  const [poolFilter, setPoolFilter] = useState<"all" | "active" | "historical">("all");
  const [maps, setMaps] = useState<any[]>([]);
  const [poolEras, setPoolEras] = useState<any[]>([]);
  const [selectedMap, setSelectedMap] = useState<string>(route.entityId || "de_mirage");
  const [dossier, setDossier] = useState<any>(null);
  const [windowDays, setWindowDays] = useState<string>("");
  const [tier, setTier] = useState<string>("");

  useEffect(() => {
    if (route.tab === "database" && route.subTab === "maps" && route.entityId) {
      setSelectedMap(route.entityId);
    }
  }, [route]);

  useEffect(() => {
    api
      .maps({ pool_status: poolFilter === "all" ? undefined : poolFilter })
      .then((res) => setMaps(res.data.maps || []))
      .catch(() => {});
  }, [poolFilter]);

  useEffect(() => {
    api
      .mapPoolHistory()
      .then((res) => setPoolEras(res.data.eras || []))
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!selectedMap) return;
    api
      .mapDossier(selectedMap, {
        window_days: windowDays ? Number(windowDays) : undefined,
        tier: tier || undefined,
      })
      .then((res) => {
        setDossier(res.data);
        const bi = res.data?.basic_info;
        if (bi) {
          setBreadcrumbLabel(bi.canonical_name);
          recordRecent({
            entityType: "map",
            entityId: bi.map_id,
            label: bi.canonical_name,
            subtitle: bi.map_id,
          });
        }
      })
      .catch(() => {});
  }, [selectedMap, windowDays, tier, recordRecent, setBreadcrumbLabel]);

  const activeMaps = useMemo(() => maps.filter((m) => m.is_active_duty), [maps]);
  const nonActiveMaps = useMemo(() => maps.filter((m) => !m.is_active_duty), [maps]);

  const b = dossier?.basic_info;
  const ov = dossier?.overview;

  const renderMapGrid = (items: any[]) => (
    <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-7">
      {items.map((m) => {
        const isSelected = selectedMap === m.map_id || selectedMap === m.canonical_name;
        return (
          <button
            key={m.map_id}
            type="button"
            onClick={() => setSelectedMap(m.map_id)}
            className={`flex flex-col overflow-hidden rounded-md border text-left transition-colors ${
              isSelected
                ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                : "border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:border-[var(--border-strong)]"
            }`}
          >
            <div className="flex w-full items-center justify-center bg-[var(--bg-inset)] p-1.5">
              <EntityLogo
                entityType="map_cover"
                variant="cover"
                entityId={m.map_id}
                label={m.canonical_name}
                size={42}
                className="max-w-full"
              />
            </div>
            <div className="flex flex-1 flex-col justify-between p-2.5">
              <div className="flex items-center justify-between gap-1.5">
                <span className="truncate text-xs font-semibold text-[var(--text-main)]">
                  {m.canonical_name}
                </span>
                <Badge tone={m.is_active_duty ? "win" : "neutral"}>
                  {m.is_active_duty ? "服役" : "储备"}
                </Badge>
              </div>
              <div className="mt-1 flex items-center justify-between font-mono text-[10px] text-[var(--text-secondary)] tabular-nums">
                <span>n={m.played_count}</span>
                {m.ct_round_win_rate !== null && (
                  <span>CT {(m.ct_round_win_rate * 100).toFixed(0)}%</span>
                )}
              </div>
            </div>
          </button>
        );
      })}
    </div>
  );

  return (
    <div className="space-y-4">
      <PageHeader
        title="CS2 地图知识库"
        subtitle="区分现役 Active Duty 与历史/储备图池；历史对局与回测严格按开赛时点服役图池隔离"
        actions={
          <SegmentedControl
            value={poolFilter}
            onChange={setPoolFilter}
            options={[
              { value: "all", label: "全部地图" },
              { value: "active", label: "现役 Active Duty" },
              { value: "historical", label: "历史 / 储备" },
            ]}
          />
        }
      />

      {activeMaps.length > 0 && (
        <div className="space-y-2">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
            现役竞技图池 (Active Duty · {activeMaps.length})
          </div>
          {renderMapGrid(activeMaps)}
        </div>
      )}

      {nonActiveMaps.length > 0 && (
        <div className="space-y-2">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
            历史与储备地图 ({nonActiveMaps.length})
          </div>
          {renderMapGrid(nonActiveMaps)}
        </div>
      )}

      {b && (
        <div className="space-y-4">
          <Panel>
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div className="flex items-center gap-3.5">
                <EntityLogo
                  entityType="map_cover"
                  variant="cover"
                  entityId={b.map_id}
                  label={b.canonical_name}
                  size={64}
                />
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h3 className="text-base font-semibold">{b.canonical_name}</h3>
                    <code className="rounded-sm border border-[var(--border-strong)] bg-[var(--bg-inset)] px-1.5 py-0.5 text-[11px]">
                      {b.map_id}
                    </code>
                    <Badge tone="accent">{b.game_versions?.join(" / ")}</Badge>
                  </div>
                  <p className="mt-1 text-xs text-[var(--text-muted)]">{b.summary}</p>
                </div>
              </div>
              <div className="flex items-center gap-2 text-xs">
                <select
                  aria-label="时间窗口"
                  value={windowDays}
                  onChange={(e) => setWindowDays(e.target.value)}
                  className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2.5 py-1.5"
                >
                  <option value="">全部时间窗口</option>
                  <option value="30">近 30 天</option>
                  <option value="90">近 90 天</option>
                  <option value="180">近 180 天</option>
                  <option value="365">近 365 天</option>
                </select>
                <select
                  aria-label="赛事等级"
                  value={tier}
                  onChange={(e) => setTier(e.target.value)}
                  className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2.5 py-1.5"
                >
                  <option value="">全部等级</option>
                  <option value="S">S-Tier</option>
                  <option value="A">A-Tier</option>
                </select>
              </div>
            </div>

            <div className="mt-4 grid grid-cols-2 gap-2.5 text-xs tabular-nums sm:grid-cols-5">
              <div className="rounded-md bg-[var(--bg-inset)] p-2.5">
                <div className="text-[10px] text-[var(--text-muted)]">职业比赛场次</div>
                <div className="mt-0.5 font-mono text-sm font-semibold">
                  {ov.total_played}
                </div>
              </div>
              <div className="rounded-md bg-[var(--bg-inset)] p-2.5">
                <div className="text-[10px] text-[var(--text-muted)]">CT 回合胜率</div>
                <div className="mt-0.5 font-mono text-sm font-semibold text-[var(--accent)]">
                  {ov.ct_round_win_rate !== null
                    ? `${(ov.ct_round_win_rate * 100).toFixed(1)}%`
                    : "—"}
                </div>
              </div>
              <div className="rounded-md bg-[var(--bg-inset)] p-2.5">
                <div className="text-[10px] text-[var(--text-muted)]">T 回合胜率</div>
                <div className="mt-0.5 font-mono text-sm font-semibold text-[var(--warn)]">
                  {ov.t_round_win_rate !== null
                    ? `${(ov.t_round_win_rate * 100).toFixed(1)}%`
                    : "—"}
                </div>
              </div>
              <div className="rounded-md bg-[var(--bg-inset)] p-2.5">
                <div className="text-[10px] text-[var(--text-muted)]">加时概率</div>
                <div className="mt-0.5 font-mono text-sm font-semibold">
                  {ov.overtime_rate !== null
                    ? `${(ov.overtime_rate * 100).toFixed(1)}%`
                    : "—"}
                </div>
              </div>
              <div className="rounded-md bg-[var(--bg-inset)] p-2.5">
                <div className="text-[10px] text-[var(--text-muted)]">场均总回合</div>
                <div className="mt-0.5 font-mono text-sm font-semibold">
                  {ov.avg_total_rounds ?? "—"}
                </div>
              </div>
            </div>

            {ov.ct_round_win_rate !== null && (
              <div className="mt-3">
                <div className="mb-1 flex justify-between font-mono text-[10px] text-[var(--text-muted)]">
                  <span>CT {(ov.ct_round_win_rate * 100).toFixed(1)}%</span>
                  <span>攻防回合胜率平衡条</span>
                  <span>T {(ov.t_round_win_rate * 100).toFixed(1)}%</span>
                </div>
                <ProbBar probA={ov.ct_round_win_rate} height={7} showCenterTick />
              </div>
            )}
          </Panel>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            <div className="lg:col-span-6">
              <MapRadarViewer
                mapName={b.canonical_name}
                radarSpec={dossier.radar_spec}
                callouts={dossier.callouts}
                dark={dark}
              />
            </div>

            <div className="space-y-4 lg:col-span-6">
              <Panel>
                <SectionHeader
                  title="服役与版本变更历史"
                  actions={<MapIcon className="h-3.5 w-3.5 text-[var(--text-muted)]" />}
                />
                <div className="space-y-1.5 text-xs">
                  {(b.pool_history || []).map((h: any, idx: number) => (
                    <div
                      key={idx}
                      className="flex items-center justify-between rounded-sm bg-[var(--bg-inset)] px-2.5 py-1.5"
                    >
                      <span>
                        <code className="mr-2 text-[10px] text-[var(--text-muted)]">
                          {h.date}
                        </code>
                        {h.event}
                      </span>
                      <span className="font-mono text-[10px] text-[var(--accent)]">
                        {h.pool_after}
                      </span>
                    </div>
                  ))}
                </div>
              </Panel>

              <Panel>
                <SectionHeader title="该图实力最强战队 (n ≥ 3)" />
                <DataTableWrapper label="地图强队排行" maxHeightClass="max-h-64">
                  <table className="text-left text-xs tabular-nums">
                    <thead>
                      <tr className="text-[11px] text-[var(--text-muted)]">
                        <th className="py-1 pr-2">战队</th>
                        <th className="py-1 px-2">收缩 μ</th>
                        <th className="py-1 px-2">胜率</th>
                        <th className="py-1 pl-2">样本</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[var(--border-subtle)]">
                      {(dossier.top_teams || []).slice(0, 8).map((t: any) => (
                        <tr key={t.team_id} className="hover:bg-[var(--bg-hover)]">
                          <td className="py-1.5 pr-2">
                            <EntityLink
                              entityType="team"
                              entityId={t.team_id}
                              label={t.team_name}
                              showPreview
                            />
                          </td>
                          <td className="py-1.5 px-2 font-mono">
                            {t.shrunk_mu} (±{t.eff_phi})
                          </td>
                          <td className="py-1.5 px-2 font-mono">
                            {(t.win_rate * 100).toFixed(0)}%
                          </td>
                          <td className="py-1.5 pl-2 font-mono text-[var(--text-muted)]">
                            n={t.played}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </DataTableWrapper>
              </Panel>
            </div>
          </div>

          <Panel>
            <SectionHeader title="CS2 官方服役地图池时代演进 (PIT 隔离基准)" />
            <div className="grid grid-cols-1 gap-2.5 text-xs md:grid-cols-3">
              {poolEras.map((era) => (
                <div
                  key={era.era_id}
                  className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-2.5"
                >
                  <div className="flex items-center justify-between font-mono text-[10px] text-[var(--accent)]">
                    <span>
                      {era.effective_from_utc?.slice(0, 10)} →{" "}
                      {era.effective_to_utc?.slice(0, 10) || "现行"}
                    </span>
                    <span>{era.notes}</span>
                  </div>
                  <div className="mt-1 text-[11px] text-[var(--text-secondary)]">
                    {era.active_maps.join(" · ")}
                  </div>
                </div>
              ))}
            </div>
          </Panel>
        </div>
      )}
    </div>
  );
}
