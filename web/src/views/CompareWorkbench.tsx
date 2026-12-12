import { useEffect, useState } from "react";
import { AlertTriangle, GitCompare } from "lucide-react";
import { api } from "../api/client";
import { EntityLink } from "../components/EntityLink";
import { EntityLogo } from "../components/EntityLogo";
import {
  Button,
  DataTableWrapper,
  ErrorBanner,
  PageHeader,
  Panel,
  ProbBar,
  SectionHeader,
  SegmentedControl,
  SkeletonBlock,
} from "../components/ui/Primitives";
import { useNav } from "../context/NavigationContext";

export function CompareWorkbench() {
  const { route } = useNav();
  const [mode, setMode] = useState<"teams" | "players" | "rosters">(
    route.payload?.kind || "teams"
  );
  const [teams, setTeams] = useState<any[]>([]);
  const [players, setPlayers] = useState<any[]>([]);
  const [teamA, setTeamA] = useState(route.payload?.teamA || "Team Vitality");
  const [teamB, setTeamB] = useState("Team Spirit");
  const [playerA, setPlayerA] = useState(route.payload?.playerA || "ZywOo");
  const [playerB, setPlayerB] = useState("donk");
  const [result, setResult] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.teams("", 120).then((r) => setTeams(r.data.teams || [])).catch(() => {});
    api.players({ limit: 150 }).then((r) => setPlayers(r.data.players || [])).catch(() => {});
  }, []);

  const runCompare = () => {
    setLoading(true);
    setError(null);
    const req =
      mode === "teams"
        ? api.compareTeams({ team_a: teamA, team_b: teamB })
        : mode === "players"
        ? api.comparePlayers({ player_a: playerA, player_b: playerB })
        : api.compareRosters({ team_a: teamA, team_b: teamB });
    req
      .then((res) => setResult(res.data))
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    runCompare();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode]);

  return (
    <div className="space-y-4">
      <PageHeader
        title="对比分析工作台"
        subtitle="支持战队、选手与五人阵容多维量化对比及角色/样本量可比性校验"
        actions={
          <SegmentedControl
            value={mode}
            onChange={(next) => {
              setResult(null);
              setMode(next);
            }}
            options={[
              { value: "teams", label: "战队对比" },
              { value: "players", label: "选手对比" },
              { value: "rosters", label: "阵容对比" },
            ]}
          />
        }
      />

      <Panel className="py-2.5">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          {mode === "players" ? (
            <>
              <select
                aria-label="选择选手 A"
                value={playerA}
                onChange={(e) => setPlayerA(e.target.value)}
                className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2.5 py-1.5"
              >
                {players.map((p) => (
                  <option key={p.player_id} value={p.canonical_handle}>
                    {p.canonical_handle} ({p.current_team_name || "Free"})
                  </option>
                ))}
              </select>
              <span className="font-mono text-[var(--text-muted)]">VS</span>
              <select
                aria-label="选择选手 B"
                value={playerB}
                onChange={(e) => setPlayerB(e.target.value)}
                className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2.5 py-1.5"
              >
                {players.map((p) => (
                  <option key={p.player_id} value={p.canonical_handle}>
                    {p.canonical_handle} ({p.current_team_name || "Free"})
                  </option>
                ))}
              </select>
            </>
          ) : (
            <>
              <select
                aria-label="选择战队 A"
                value={teamA}
                onChange={(e) => setTeamA(e.target.value)}
                className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2.5 py-1.5"
              >
                {teams.map((t) => (
                  <option key={t.team_id} value={t.canonical_name}>
                    {t.vrs_rank ? `#${t.vrs_rank} ` : ""}
                    {t.canonical_name}
                  </option>
                ))}
              </select>
              <span className="font-mono text-[var(--text-muted)]">VS</span>
              <select
                aria-label="选择战队 B"
                value={teamB}
                onChange={(e) => setTeamB(e.target.value)}
                className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2.5 py-1.5"
              >
                {teams.map((t) => (
                  <option key={t.team_id} value={t.canonical_name}>
                    {t.vrs_rank ? `#${t.vrs_rank} ` : ""}
                    {t.canonical_name}
                  </option>
                ))}
              </select>
            </>
          )}
          <Button variant="primary" onClick={runCompare} disabled={loading}>
            <GitCompare className="h-3.5 w-3.5" />
            {loading ? "对比中…" : "开始对比"}
          </Button>
        </div>
      </Panel>

      {error && <ErrorBanner message={error} onRetry={runCompare} />}

      {loading && !result && <SkeletonBlock className="h-56" />}

      {mode === "teams" && result?.team_a && result?.team_b && (
        <div className="space-y-4">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <Panel>
              <div className="flex items-center gap-3">
                <EntityLogo entityType="team" entityId={result.team_a.team.team_id} size={38} />
                <div>
                  <EntityLink
                    entityType="team"
                    entityId={result.team_a.team.team_id}
                    label={result.team_a.team.canonical_name}
                    showLogo={false}
                    className="text-sm font-semibold"
                  />
                  <div className="mt-1 font-mono text-xs text-[var(--text-muted)]">
                    Glicko-2:{" "}
                    <strong className="text-[var(--accent)]">
                      {result.team_a.radar_summary.glicko_mu}
                    </strong>{" "}
                    · VRS #{result.team_a.basic_info.vrs_rank || "—"}
                  </div>
                </div>
              </div>
            </Panel>

            <Panel className="text-center tabular-nums">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                BO1 / BO3 / BO5 模型胜率 ({result.team_a.team.canonical_name})
              </div>
              <div className="mt-2 flex justify-around font-mono text-xs">
                {(["bo1", "bo3", "bo5"] as const).map((k) => (
                  <div key={k}>
                    <div className="text-[10px] text-[var(--text-muted)]">{k.toUpperCase()}</div>
                    <div className="text-sm font-bold text-[var(--accent)]">
                      {(result.series_probabilities[k].win_prob_a * 100).toFixed(1)}%
                    </div>
                  </div>
                ))}
              </div>
              <div className="mt-2">
                <ProbBar
                  probA={result.series_probabilities.bo3.win_prob_a}
                  height={6}
                  showCenterTick
                />
              </div>
              <div className="mt-2 text-[11px] text-[var(--text-muted)]">
                历史交手 H2H: {result.h2h.team_a_wins} - {result.h2h.team_b_wins} (共{" "}
                {result.h2h.total} 场)
              </div>
            </Panel>

            <Panel className="text-right">
              <div className="flex items-center justify-end gap-3">
                <div>
                  <EntityLink
                    entityType="team"
                    entityId={result.team_b.team.team_id}
                    label={result.team_b.team.canonical_name}
                    showLogo={false}
                    className="text-sm font-semibold"
                  />
                  <div className="mt-1 font-mono text-xs text-[var(--text-muted)]">
                    Glicko-2:{" "}
                    <strong className="text-[var(--warn)]">
                      {result.team_b.radar_summary.glicko_mu}
                    </strong>{" "}
                    · VRS #{result.team_b.basic_info.vrs_rank || "—"}
                  </div>
                </div>
                <EntityLogo entityType="team" entityId={result.team_b.team.team_id} size={38} />
              </div>
            </Panel>
          </div>

          <Panel>
            <SectionHeader title="服役地图池逐图对比 (含样本量)" />
            <DataTableWrapper label="战队地图对比表" maxHeightClass="max-h-96">
              <table className="text-left text-xs tabular-nums">
                <thead>
                  <tr className="text-[11px] text-[var(--text-muted)]">
                    <th className="py-1.5 pr-2">地图</th>
                    <th className="py-1.5 px-2">
                      {result.team_a.team.canonical_name} 胜率 / 收缩μ (n)
                    </th>
                    <th className="py-1.5 pl-2">
                      {result.team_b.team.canonical_name} 胜率 / 收缩μ (n)
                    </th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)]">
                  {(result.map_comparison || []).map((mc: any) => (
                    <tr key={mc.map_name} className="hover:bg-[var(--bg-hover)]">
                      <td className="py-2 pr-2 font-medium">{mc.map_name}</td>
                      <td className="py-2 px-2 font-mono">
                        {mc.team_a.win_rate !== null
                          ? `${(mc.team_a.win_rate * 100).toFixed(0)}%`
                          : "—"}{" "}
                        · μ{mc.team_a.shrunk_mu} (n={mc.team_a.played})
                      </td>
                      <td className="py-2 pl-2 font-mono">
                        {mc.team_b.win_rate !== null
                          ? `${(mc.team_b.win_rate * 100).toFixed(0)}%`
                          : "—"}{" "}
                        · μ{mc.team_b.shrunk_mu} (n={mc.team_b.played})
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </DataTableWrapper>
          </Panel>
        </div>
      )}

      {mode === "players" && result?.player_a && result?.player_b && (
        <div className="space-y-4">
          {(result.comparability_warnings || []).length > 0 && (
            <div className="space-y-1 rounded-md border border-[var(--warn-border)] bg-[var(--warn-soft)] p-3 text-xs text-[var(--warn)]">
              {result.comparability_warnings.map((w: string, i: number) => (
                <div key={i} className="flex items-center gap-1.5">
                  <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                  <span>{w}</span>
                </div>
              ))}
            </div>
          )}
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {[result.player_a, result.player_b].map((pl: any, idx: number) => (
              <Panel key={idx} className="text-xs tabular-nums">
                <div className="flex items-center gap-3">
                  <EntityLogo
                    entityType="player"
                    variant="avatar"
                    entityId={pl.basic_info.player_id}
                    label={pl.basic_info.canonical_handle}
                    size={44}
                  />
                  <div>
                    <EntityLink
                      entityType="player"
                      entityId={pl.basic_info.player_id}
                      label={pl.basic_info.canonical_handle}
                      showLogo={false}
                      className="text-sm font-semibold"
                    />
                    <div className="text-[11px] text-[var(--text-muted)]">
                      {pl.basic_info.current_team_name || "未知"} ·{" "}
                      {pl.basic_info.primary_role}
                    </div>
                  </div>
                </div>
                <div className="mt-3 grid grid-cols-3 gap-2 font-mono">
                  <div className="rounded-sm bg-[var(--bg-inset)] p-2.5">
                    <div className="text-[10px] text-[var(--text-muted)]">OpenSkill 保守分</div>
                    <div className="mt-0.5 font-bold text-[var(--accent)]">
                      {pl.rating_metrics.stratcast_openskill_v1.conservative_rating}
                    </div>
                  </div>
                  <div className="rounded-sm bg-[var(--bg-inset)] p-2.5">
                    <div className="text-[10px] text-[var(--text-muted)]">系列赛胜率</div>
                    <div className="mt-0.5">
                      {pl.match_stats.series_win_rate !== null
                        ? `${(pl.match_stats.series_win_rate * 100).toFixed(1)}%`
                        : "—"}
                    </div>
                  </div>
                  <div className="rounded-sm bg-[var(--bg-inset)] p-2.5">
                    <div className="text-[10px] text-[var(--text-muted)]">样本量</div>
                    <div className="mt-0.5">{pl.match_stats.series_played} 场</div>
                  </div>
                </div>
              </Panel>
            ))}
          </div>
        </div>
      )}

      {mode === "rosters" && result?.roster_a && result?.roster_b && (
        <div className="space-y-4">
          <Panel className="text-xs tabular-nums">
            <div className="text-sm font-semibold">
              阵容个人实力对比：{result.roster_a.label} ({result.roster_a.total_openskill_mu}) vs{" "}
              {result.roster_b.label} ({result.roster_b.total_openskill_mu})
            </div>
            <div className="mt-1 text-[var(--text-muted)]">
              纯个人 OpenSkill 胜率倾向:{" "}
              <strong className="font-mono text-[var(--accent)]">
                {(result.roster_skill_only_win_prob_a * 100).toFixed(1)}%
              </strong>{" "}
              · {result.note}
            </div>
            <div className="mt-2.5">
              <ProbBar probA={result.roster_skill_only_win_prob_a} height={7} showCenterTick />
            </div>
          </Panel>
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {[result.roster_a, result.roster_b].map((r: any, idx: number) => (
              <Panel key={idx} className="text-xs">
                <SectionHeader title={`${r.label} (均值 ${r.mean_conservative})`} />
                <div className="space-y-1">
                  {(r.members || []).map((m: any) => (
                    <div
                      key={m.player_id}
                      className="flex items-center justify-between border-b border-[var(--border-subtle)] py-1.5 font-mono last:border-b-0"
                    >
                      <EntityLink
                        entityType="player"
                        entityId={m.player_id}
                        label={m.handle}
                        logoSize={18}
                      />
                      <span className="text-[var(--text-secondary)]">
                        μ={m.openskill_mu} · 保守={m.conservative_rating}
                      </span>
                    </div>
                  ))}
                </div>
              </Panel>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
