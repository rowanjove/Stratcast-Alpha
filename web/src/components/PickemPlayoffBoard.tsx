import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  Crown,
  Download,
  Lock,
  RotateCcw,
  Sparkles,
  Trophy,
  X,
} from "lucide-react";
import { api } from "../api/client";
import { EntityLogo } from "./EntityLogo";
import {
  Badge,
  Button,
  DataTableWrapper,
  Panel,
  SectionHeader,
  SegmentedControl,
} from "./ui/Primitives";

interface Props {
  dark: boolean;
  prep: any;
  teamById: Record<string, any>;
  modelId: string;
  nSims: number;
  projectedTeamIds?: string[] | null;
  onResetProjectedSeeds?: () => void;
  onJumpToSourceStage?: (stageId: string) => void;
  onSavePlayoffSheet: (
    name: string,
    picks: { qf_winners: string[]; sf_winners: string[]; champion: string | null },
    isSubmitted: boolean
  ) => void;
}

export function PickemPlayoffBoard({
  dark,
  prep,
  teamById,
  modelId,
  nSims,
  projectedTeamIds,
  onResetProjectedSeeds,
  onJumpToSourceStage,
  onSavePlayoffSheet,
}: Props) {
  const qfPairs: [string, string][] = prep?.qf_pairs || [];
  const qfMatches: any[] = prep?.qf_matches || [];
  const pairwiseBo3: Record<string, Record<string, number>> = prep?.pairwise_bo3 || {};
  const pairwiseBo5: Record<string, Record<string, number>> = prep?.pairwise_bo5 || {};
  const sfBestOf: number = prep?.sf_best_of || 3;
  const finalBestOf: number = prep?.final_best_of || 3;
  const lockedWinners: Record<string, string> = prep?.playoff_locked_winners || {};

  const [goalMode, setGoalMode] = useState<"gold" | "diamond">("gold");
  const [qfPicks, setQfPicks] = useState<(string | null)[]>([null, null, null, null]);
  const [sfPicks, setSfPicks] = useState<(string | null)[]>([null, null]);
  const [champPick, setChampPick] = useState<string | null>(null);
  const [evalRes, setEvalRes] = useState<any>(null);
  const [evalLoading, setEvalLoading] = useState(false);
  const [saveOpen, setSaveOpen] = useState(false);
  const [sheetName, setSheetName] = useState("");
  const [error, setError] = useState<string | null>(null);

  const pairKey = (a: string, b: string) => (a < b ? `${a}|${b}` : `${b}|${a}`);

  const matchProb = (ta: string | null, tb: string | null, bo: number): number | null => {
    if (!ta || !tb || ta === tb) return null;
    const mat = bo === 5 ? pairwiseBo5 : pairwiseBo3;
    const val = mat?.[ta]?.[tb];
    return typeof val === "number" ? val : null;
  };

  // Initialize from top recommended tree or locked winners whenever stage/model/seeds change
  useEffect(() => {
    const initialQf: (string | null)[] = qfPairs.map(([a, b]) => lockedWinners[pairKey(a, b)] || null);
    const trees: any[] = prep?.optimal_trees_gold || [];
    if (trees.length > 0 && initialQf.every((x) => !x)) {
      const top = trees[0];
      setQfPicks([
        top.qf_winners?.[0] ?? null,
        top.qf_winners?.[1] ?? null,
        top.qf_winners?.[2] ?? null,
        top.qf_winners?.[3] ?? null,
      ]);
      setSfPicks([top.sf_winners?.[0] ?? null, top.sf_winners?.[1] ?? null]);
      setChampPick(top.champion ?? null);
    } else {
      setQfPicks(initialQf.length === 4 ? initialQf : [null, null, null, null]);
      setSfPicks([null, null]);
      setChampPick(null);
    }
    setEvalRes(null);
    setError(null);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [prep?.cache_key]);

  const filledQf = qfPicks.filter(Boolean) as string[];
  const filledSf = sfPicks.filter(Boolean) as string[];
  const filledTotal = filledQf.length + filledSf.length + (champPick ? 1 : 0);

  useEffect(() => {
    if (!prep || prep.mode !== "playoffs_bracket") return;
    if (filledTotal === 0) {
      setEvalRes(null);
      return;
    }
    const ctrl = new AbortController();
    setEvalLoading(true);
    setError(null);
    const timer = setTimeout(() => {
      api
        .pickemEvaluate(
          {
            event_id: prep.tournament_id,
            stage_id: prep.stage_id,
            qf_winners: qfPicks.map((x) => x || ""),
            sf_winners: sfPicks.map((x) => x || ""),
            champion: champPick,
            goal: goalMode,
            model_id: modelId,
            n_sims: nSims,
            projected_team_ids: projectedTeamIds || undefined,
          },
          ctrl.signal
        )
        .then((res) => setEvalRes(res.data))
        .catch((e) => {
          if (e.name !== "AbortError") setError(e.message);
        })
        .finally(() => setEvalLoading(false));
    }, 80);
    return () => {
      clearTimeout(timer);
      ctrl.abort();
    };
  }, [prep, qfPicks, sfPicks, champPick, goalMode, modelId, nSims, projectedTeamIds, filledTotal]);

  const handleSelectQf = (qfIdx: number, teamId: string) => {
    const pair = qfPairs[qfIdx];
    if (!pair) return;
    if (lockedWinners[pairKey(pair[0], pair[1])]) return;

    const nextQf = [...qfPicks];
    const prevWinner = nextQf[qfIdx];
    nextQf[qfIdx] = teamId;

    const sfIdx = Math.floor(qfIdx / 2);
    const nextSf = [...sfPicks];
    let nextChamp = champPick;
    if (prevWinner && prevWinner !== teamId && nextSf[sfIdx] === prevWinner) {
      nextSf[sfIdx] = null;
      if (nextChamp === prevWinner) nextChamp = null;
    }
    setQfPicks(nextQf);
    setSfPicks(nextSf);
    setChampPick(nextChamp);
  };

  const handleSelectSf = (sfIdx: number, teamId: string) => {
    const tA = qfPicks[sfIdx * 2];
    const tB = qfPicks[sfIdx * 2 + 1];
    if (tA && tB && lockedWinners[pairKey(tA, tB)]) return;

    const nextSf = [...sfPicks];
    const prevWinner = nextSf[sfIdx];
    nextSf[sfIdx] = teamId;
    let nextChamp = champPick;
    if (prevWinner && prevWinner !== teamId && nextChamp === prevWinner) {
      nextChamp = null;
    }
    setSfPicks(nextSf);
    setChampPick(nextChamp);
  };

  const handleSelectChampion = (teamId: string) => {
    const tA = sfPicks[0];
    const tB = sfPicks[1];
    if (tA && tB && lockedWinners[pairKey(tA, tB)]) return;
    setChampPick(teamId);
  };

  const applyTree = (tree: any) => {
    if (!tree) return;
    setQfPicks([
      tree.qf_winners?.[0] ?? null,
      tree.qf_winners?.[1] ?? null,
      tree.qf_winners?.[2] ?? null,
      tree.qf_winners?.[3] ?? null,
    ]);
    setSfPicks([tree.sf_winners?.[0] ?? null, tree.sf_winners?.[1] ?? null]);
    setChampPick(tree.champion ?? null);
  };

  const handleClear = () => {
    setQfPicks(qfPairs.map(([a, b]) => lockedWinners[pairKey(a, b)] || null));
    setSfPicks([null, null]);
    setChampPick(null);
  };

  const rankedTrees = useMemo(() => {
    if (evalRes?.optimal_trees?.length) return evalRes.optimal_trees;
    return goalMode === "diamond"
      ? prep?.optimal_trees_diamond || prep?.optimal_trees_gold || []
      : prep?.optimal_trees_gold || [];
  }, [evalRes, goalMode, prep]);

  const sortedTeams = useMemo(
    () =>
      [...(prep?.teams || [])].sort(
        (a: any, b: any) => Number(b.p_champion ?? 0) - Number(a.p_champion ?? 0)
      ),
    [prep]
  );

  const renderMatchTeamRow = (
    teamId: string | null,
    selected: boolean,
    prob: number | null,
    locked: boolean,
    onClick: () => void,
    placeholder: string
  ) => {
    if (!teamId) {
      return (
        <div className="flex min-h-[38px] items-center justify-between px-2.5 py-1.5 text-[11px] text-[var(--text-muted)]">
          <span>{placeholder}</span>
          <span className="font-mono">—</span>
        </div>
      );
    }
    const info = teamById[teamId];
    return (
      <button
        type="button"
        disabled={locked}
        onClick={onClick}
        className={`flex min-h-[38px] w-full items-center justify-between gap-2 px-2.5 py-1.5 text-left text-xs transition-colors ${
          selected
            ? dark
              ? "bg-emerald-500/15 text-emerald-300"
              : "bg-emerald-500/10 text-emerald-700"
            : "hover:bg-[var(--bg-hover)] text-[var(--text-main)]"
        } ${locked ? "cursor-default" : "cursor-pointer"}`}
      >
        <div className="flex min-w-0 items-center gap-2">
          <EntityLogo entityType="team" entityId={teamId} label={info?.team_name} size={20} />
          <span className="truncate font-semibold">{info?.team_name || teamId}</span>
          {info?.seed && (
            <span className="font-mono text-[10px] text-[var(--text-muted)]">#{info.seed}</span>
          )}
        </div>
        <div className="flex shrink-0 items-center gap-1.5 font-mono text-[11px] tabular-nums">
          {prob !== null && (
            <span className={selected ? "font-bold" : "text-[var(--text-muted)]"}>
              {(prob * 100).toFixed(0)}%
            </span>
          )}
          {locked && selected && <Lock className="h-3 w-3 text-amber-400" />}
        </div>
      </button>
    );
  };

  return (
    <div className="space-y-4">
      {/* Projected Seeds Notice */}
      {prep?.is_projected_seeds && (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3.5 py-2.5 text-xs text-amber-200">
          <div className="flex items-start gap-2">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
            <div>
              <span className="font-semibold text-amber-300">
                8 强预演模式（官方 Playoffs 对阵尚未最终锁定）
              </span>
              <span className="ml-1.5 text-[var(--text-secondary)]">
                {prep.projected_source_kind === "user_stage_projection"
                  ? "当前使用你从瑞士轮沙盘带入的 8 支晋级队伍进行淘汰赛预演。"
                  : `当前基于 ${prep.projected_source_stage_name || "Stage 3"} 实时模型晋级概率 Top 8 自动排布对阵；待 Stage 3 完赛同步后将自动切换为官方 8 强对阵。`}
              </span>
            </div>
          </div>
          <div className="flex items-center gap-1.5">
            {prep.projected_source_kind === "user_stage_projection" && onResetProjectedSeeds && (
              <Button type="button" variant="secondary" size="xs" onClick={onResetProjectedSeeds}>
                <RotateCcw className="h-3 w-3" /> 恢复模型 Top 8
              </Button>
            )}
            {prep.projected_source_stage_id && onJumpToSourceStage && (
              <Button
                type="button"
                variant="secondary"
                size="xs"
                onClick={() => onJumpToSourceStage(prep.projected_source_stage_id)}
              >
                返回 {prep.projected_source_stage_name?.split(":").pop()?.trim() || "Stage 3"}
              </Button>
            )}
          </div>
        </div>
      )}

      {/* Top Playoff Pick'Em Summary & Controls */}
      <Panel className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-4">
            <div>
              <div className="text-[11px] text-[var(--text-muted)]">
                Playoffs 作业进度 ({filledTotal}/7)
              </div>
              <div className="mt-0.5 flex items-baseline gap-3 font-mono tabular-nums">
                <span className="text-lg font-extrabold text-[var(--win)]">
                  金牌{" "}
                  {evalLoading
                    ? "…"
                    : evalRes?.p_gold_pass != null
                    ? `${(evalRes.p_gold_pass * 100).toFixed(1)}%`
                    : "—"}
                </span>
                <span className="text-sm font-bold text-[var(--accent)]">
                  钻石{" "}
                  {evalLoading
                    ? "…"
                    : evalRes?.p_diamond_pass != null
                    ? `${(evalRes.p_diamond_pass * 100).toFixed(1)}%`
                    : "—"}
                </span>
                {evalRes?.expected_hits != null && (
                  <span className="text-xs text-[var(--text-muted)]">
                    期望命中 {evalRes.expected_hits.toFixed(2)}/7
                  </span>
                )}
              </div>
            </div>
            <Badge tone="neutral">
              金牌条件：QF ≥ {prep?.rules?.playoff_qf_goal ?? 2} 且 SF ≥{" "}
              {prep?.rules?.playoff_sf_goal ?? 1} · 钻石需加中冠军
            </Badge>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <SegmentedControl
              value={goalMode}
              onChange={(v) => setGoalMode(v as "gold" | "diamond")}
              options={[
                { value: "gold", label: "冲金牌最优" },
                { value: "diamond", label: "冲钻石最优" },
              ]}
            />
            <Button
              type="button"
              variant="accent"
              size="xs"
              onClick={() => applyTree((prep?.optimal_trees_gold || rankedTrees)[0])}
            >
              <Sparkles className="h-3 w-3" /> 金牌最优
            </Button>
            <Button
              type="button"
              variant="secondary"
              size="xs"
              onClick={() => applyTree((prep?.optimal_trees_diamond || rankedTrees)[0])}
            >
              <Crown className="h-3 w-3" /> 钻石最优
            </Button>
            <Button type="button" variant="secondary" size="xs" onClick={handleClear}>
              <X className="h-3 w-3" /> 清空
            </Button>
            <Button
              type="button"
              variant="secondary"
              size="xs"
              onClick={() => setSaveOpen((v) => !v)}
            >
              <Download className="h-3 w-3" /> 保存
            </Button>
          </div>
        </div>

        {error && (
          <div className="rounded-md border border-[var(--loss-border)] bg-[var(--loss-soft)] px-3 py-2 text-xs text-[var(--loss)]">
            {error}
          </div>
        )}

        {saveOpen && (
          <div className="flex flex-wrap items-center gap-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-3 py-2 text-xs">
            <input
              type="text"
              placeholder={`${prep.stage_name} 淘汰赛方案…`}
              value={sheetName}
              onChange={(e) => setSheetName(e.target.value)}
              className="min-h-[30px] flex-1 rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2.5 py-1 text-xs"
            />
            <Button
              type="button"
              variant="secondary"
              size="xs"
              onClick={() => {
                onSavePlayoffSheet(
                  sheetName,
                  {
                    qf_winners: qfPicks.filter(Boolean) as string[],
                    sf_winners: sfPicks.filter(Boolean) as string[],
                    champion: champPick,
                  },
                  false
                );
                setSheetName("");
                setSaveOpen(false);
              }}
            >
              存草稿
            </Button>
            <Button
              type="button"
              variant="primary"
              size="xs"
              disabled={filledTotal < 7}
              onClick={() => {
                onSavePlayoffSheet(
                  sheetName,
                  {
                    qf_winners: qfPicks.filter(Boolean) as string[],
                    sf_winners: sfPicks.filter(Boolean) as string[],
                    champion: champPick,
                  },
                  true
                );
                setSheetName("");
                setSaveOpen(false);
              }}
            >
              锁定正式作业
            </Button>
          </div>
        )}

        {/* Interactive 8-Team Single-Elimination Tree */}
        <div className="grid grid-cols-1 gap-4 pt-2 lg:grid-cols-4">
          {/* Quarterfinals */}
          <div className="space-y-2.5">
            <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
              <span>四分之一决赛 (QF)</span>
              <span className="font-mono">BO{prep?.qf_best_of || 3}</span>
            </div>
            {qfPairs.map(([ta, tb], idx) => {
              const qm = qfMatches[idx];
              const pA =
                typeof qm?.p_a_win === "number"
                  ? qm.p_a_win
                  : matchProb(ta, tb, prep?.qf_best_of || 3);
              const locked = Boolean(lockedWinners[pairKey(ta, tb)]);
              return (
                <div
                  key={`qf-${idx}`}
                  className="overflow-hidden rounded-lg border border-[var(--border-strong)] bg-[var(--bg-inset)]"
                >
                  <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-2.5 py-1 text-[10px] font-mono text-[var(--text-muted)]">
                    <span>QF{idx + 1}</span>
                    {locked && <span className="text-amber-400">官方已完赛</span>}
                  </div>
                  <div className="divide-y divide-[var(--border-subtle)]">
                    {renderMatchTeamRow(
                      ta,
                      qfPicks[idx] === ta,
                      pA,
                      locked,
                      () => handleSelectQf(idx, ta),
                      "待定"
                    )}
                    {renderMatchTeamRow(
                      tb,
                      qfPicks[idx] === tb,
                      pA !== null ? 1 - pA : null,
                      locked,
                      () => handleSelectQf(idx, tb),
                      "待定"
                    )}
                  </div>
                </div>
              );
            })}
          </div>

          {/* Semifinals */}
          <div className="flex flex-col justify-around space-y-3">
            <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
              <span>半决赛 (SF)</span>
              <span className="font-mono">BO{sfBestOf}</span>
            </div>
            {[0, 1].map((sfIdx) => {
              const ta = qfPicks[sfIdx * 2];
              const tb = qfPicks[sfIdx * 2 + 1];
              const pA = matchProb(ta, tb, sfBestOf);
              const locked = Boolean(ta && tb && lockedWinners[pairKey(ta, tb)]);
              return (
                <div
                  key={`sf-${sfIdx}`}
                  className="overflow-hidden rounded-lg border border-[var(--border-strong)] bg-[var(--bg-inset)]"
                >
                  <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-2.5 py-1 text-[10px] font-mono text-[var(--text-muted)]">
                    <span>
                      SF{sfIdx + 1} (QF{sfIdx * 2 + 1} vs QF{sfIdx * 2 + 2})
                    </span>
                    {locked && <span className="text-amber-400">官方已完赛</span>}
                  </div>
                  <div className="divide-y divide-[var(--border-subtle)]">
                    {renderMatchTeamRow(
                      ta,
                      Boolean(ta && sfPicks[sfIdx] === ta),
                      pA,
                      locked,
                      () => ta && handleSelectSf(sfIdx, ta),
                      `点击 QF${sfIdx * 2 + 1} 胜者`
                    )}
                    {renderMatchTeamRow(
                      tb,
                      Boolean(tb && sfPicks[sfIdx] === tb),
                      pA !== null ? 1 - pA : null,
                      locked,
                      () => tb && handleSelectSf(sfIdx, tb),
                      `点击 QF${sfIdx * 2 + 2} 胜者`
                    )}
                  </div>
                </div>
              );
            })}
          </div>

          {/* Grand Final */}
          <div className="flex flex-col justify-center space-y-3">
            <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
              <span>总决赛 (Grand Final)</span>
              <span className="font-mono">BO{finalBestOf}</span>
            </div>
            {(() => {
              const ta = sfPicks[0];
              const tb = sfPicks[1];
              const pA = matchProb(ta, tb, finalBestOf);
              const locked = Boolean(ta && tb && lockedWinners[pairKey(ta, tb)]);
              return (
                <div className="overflow-hidden rounded-lg border border-amber-500/40 bg-[var(--bg-inset)]">
                  <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-2.5 py-1 text-[10px] font-mono text-amber-400">
                    <span>FINAL (SF1 vs SF2)</span>
                    {locked && <span>官方已完赛</span>}
                  </div>
                  <div className="divide-y divide-[var(--border-subtle)]">
                    {renderMatchTeamRow(
                      ta,
                      Boolean(ta && champPick === ta),
                      pA,
                      locked,
                      () => ta && handleSelectChampion(ta),
                      "点击 SF1 胜者"
                    )}
                    {renderMatchTeamRow(
                      tb,
                      Boolean(tb && champPick === tb),
                      pA !== null ? 1 - pA : null,
                      locked,
                      () => tb && handleSelectChampion(tb),
                      "点击 SF2 胜者"
                    )}
                  </div>
                </div>
              );
            })()}
          </div>

          {/* Champion Spotlight */}
          <div className="flex flex-col justify-center space-y-3">
            <div className="text-[11px] font-semibold uppercase tracking-wide text-[var(--text-muted)]">
              Major 总冠军
            </div>
            <div className="flex min-h-[132px] flex-col items-center justify-center rounded-xl border border-amber-500/50 bg-gradient-to-b from-amber-500/10 to-transparent p-4 text-center">
              {champPick ? (
                <>
                  <Trophy className="mb-2 h-5 w-5 text-amber-400" />
                  <EntityLogo
                    entityType="team"
                    entityId={champPick}
                    label={teamById[champPick]?.team_name}
                    size={44}
                  />
                  <div className="mt-2 text-sm font-bold text-[var(--text-main)]">
                    {teamById[champPick]?.team_name || champPick}
                  </div>
                  <div className="mt-0.5 font-mono text-[11px] text-amber-400 tabular-nums">
                    模型夺冠概率 {(Number(teamById[champPick]?.p_champion ?? 0) * 100).toFixed(1)}%
                  </div>
                </>
              ) : (
                <div className="space-y-1 text-xs text-[var(--text-muted)]">
                  <Trophy className="mx-auto h-6 w-6 opacity-40" />
                  <div>点击总决赛胜者</div>
                </div>
              )}
            </div>
          </div>
        </div>
      </Panel>

      {/* Bottom Analytics: 8-Team Odds + 128-Tree Global Optimal Ranking */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <Panel className="lg:col-span-5">
          <SectionHeader
            title="8 强淘汰赛晋级与夺冠概率"
            meta={`N=${(prep?.n_sims_total || 20000).toLocaleString()}`}
          />
          <DataTableWrapper label="淘汰赛8强概率表" maxHeightClass="max-h-96">
            <table className="text-left text-xs tabular-nums">
              <thead>
                <tr className="text-[11px] text-[var(--text-muted)]">
                  <th scope="col" className="py-1.5 pr-2">
                    战队
                  </th>
                  <th scope="col" className="py-1.5 px-2 text-right">
                    进四强
                  </th>
                  <th scope="col" className="py-1.5 px-2 text-right">
                    进决赛
                  </th>
                  <th scope="col" className="py-1.5 pl-2 text-right">
                    总冠军
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]">
                {sortedTeams.map((t: any) => (
                  <tr key={t.team_id} className="hover:bg-[var(--bg-hover)]">
                    <td className="py-2 pr-2">
                      <div className="flex items-center gap-2">
                        <span className="w-4 font-mono text-[10px] text-[var(--text-muted)]">
                          #{t.seed}
                        </span>
                        <EntityLogo
                          entityType="team"
                          entityId={t.team_id}
                          label={t.team_name}
                          size={18}
                        />
                        <span className="truncate font-medium">{t.team_name}</span>
                      </div>
                    </td>
                    <td className="py-2 px-2 text-right font-mono">
                      {(Number(t.p_qf_win ?? 0) * 100).toFixed(1)}%
                    </td>
                    <td className="py-2 px-2 text-right font-mono">
                      {(Number(t.p_sf_win ?? 0) * 100).toFixed(1)}%
                    </td>
                    <td className="py-2 pl-2 text-right font-mono font-semibold text-[var(--warn)]">
                      {(Number(t.p_champion ?? 0) * 100).toFixed(1)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </DataTableWrapper>
        </Panel>

        <Panel className="lg:col-span-7">
          <SectionHeader
            title={`128 树全局枚举最优方案 (${goalMode === "diamond" ? "按钻石全对排序" : "按金牌过关排序"})`}
            meta="点击套用至上方沙盘"
          />
          <DataTableWrapper label="淘汰赛128树最优表" maxHeightClass="max-h-96">
            <table className="text-left text-xs tabular-nums">
              <thead>
                <tr className="text-[11px] text-[var(--text-muted)]">
                  <th scope="col" className="py-1.5 pr-2">
                    #
                  </th>
                  <th scope="col" className="py-1.5 px-2">
                    金牌
                  </th>
                  <th scope="col" className="py-1.5 px-2">
                    钻石
                  </th>
                  <th scope="col" className="py-1.5 px-2">
                    期望
                  </th>
                  <th scope="col" className="py-1.5 px-2">
                    四强
                  </th>
                  <th scope="col" className="py-1.5 px-2">
                    总冠军
                  </th>
                  <th scope="col" className="py-1.5 pl-2 text-right">
                    操作
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)]">
                {rankedTrees.map((t: any, i: number) => (
                  <tr key={i} className="hover:bg-[var(--bg-hover)]">
                    <td className="py-2 pr-2 font-mono">#{i + 1}</td>
                    <td className="py-2 px-2 font-mono text-[var(--win)]">
                      {(t.p_gold_pass * 100).toFixed(1)}%
                    </td>
                    <td className="py-2 px-2 font-mono text-[var(--accent)]">
                      {(t.p_diamond_pass * 100).toFixed(1)}%
                    </td>
                    <td className="py-2 px-2 font-mono">{t.expected_correct.toFixed(2)}</td>
                    <td className="py-2 px-2 text-[11px]">
                      {(t.qf_winners || [])
                        .map((x: string) => teamById[x]?.team_name || x)
                        .join(", ")}
                    </td>
                    <td className="py-2 px-2 font-semibold text-[var(--warn)]">
                      {teamById[t.champion]?.team_name || t.champion}
                    </td>
                    <td className="py-2 pl-2 text-right">
                      <Button
                        type="button"
                        variant="secondary"
                        size="xs"
                        onClick={() => applyTree(t)}
                      >
                        套用
                      </Button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </DataTableWrapper>
        </Panel>
      </div>
    </div>
  );
}
