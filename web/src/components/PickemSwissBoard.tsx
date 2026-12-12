import { useEffect, useState } from "react";
import { ArrowRight, Lock, RotateCcw, Wand2 } from "lucide-react";
import { EntityLogo } from "./EntityLogo";
import type { PickemSlotKey } from "./PickemTopBar";
import { Button } from "./ui/Primitives";

interface ScenarioLockEntry {
  winnerId: string;
  loserId: string;
}

interface Props {
  dark: boolean;
  bracket: any;
  loading: boolean;
  slotByTeam: Record<string, PickemSlotKey>;
  scenarioLocks: Record<string, ScenarioLockEntry>;
  onClickTeamInMatch: (match: any, teamId: string) => void;
  onClickOutcomeTeam: (
    teamId: string,
    bucket: "3-0" | "3-1" | "3-2" | "0-3" | "1-3" | "2-3"
  ) => void;
  onSyncToPickem: () => void;
  onResetBracket: () => void;
  hasCustomClicks: boolean;
}

function formatCountdown(isoUtc: string | null | undefined, nowMs: number): string | null {
  if (!isoUtc) return null;
  const target = Date.parse(isoUtc);
  if (Number.isNaN(target)) return null;
  const diffSec = Math.floor((target - nowMs) / 1000);
  if (diffSec <= 0 || diffSec > 72 * 3600) return null;
  const h = Math.floor(diffSec / 3600);
  const m = Math.floor((diffSec % 3600) / 60);
  const s = diffSec % 60;
  const pad = (n: number) => String(n).padStart(2, "0");
  return h > 0 ? `${h}:${pad(m)}:${pad(s)}` : `${pad(m)}:${pad(s)}`;
}

function pickemUnderlineClass(slot: PickemSlotKey | undefined): string {
  if (slot === "3-0") return "bg-emerald-500 dark:bg-emerald-400";
  if (slot === "adv") return "bg-blue-500 dark:bg-blue-400";
  if (slot === "0-3") return "bg-rose-500 dark:bg-rose-400";
  return "bg-transparent";
}

export function PickemSwissBoard({
  dark,
  bracket,
  loading,
  slotByTeam,
  scenarioLocks,
  onClickTeamInMatch,
  onClickOutcomeTeam,
  onSyncToPickem,
  onResetBracket,
  hasCustomClicks,
}: Props) {
  const [nowMs, setNowMs] = useState(() => Date.now());

  // Tick countdown clock every second only when there are scheduled upcoming matches
  const hasUpcomingTimer = Boolean(
    bracket?.rounds?.some((r: any) =>
      r.buckets?.some((b: any) =>
        b.matches?.some((m: any) => !m.locked_real && m.scheduled_at_utc)
      )
    )
  );

  useEffect(() => {
    if (!hasUpcomingTimer) return;
    const id = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [hasUpcomingTimer]);

  if (!bracket || bracket.stage_type !== "swiss") {
    return null;
  }

  const rounds: any[] = bracket.rounds || [];
  const roundByNum: Record<number, any> = {};
  for (const r of rounds) {
    roundByNum[r.round] = r;
  }

  const finalBuckets: Record<string, any[]> = bracket.final_buckets || {
    "3-0": [],
    "3-1": [],
    "3-2": [],
    "2-3": [],
    "1-3": [],
    "0-3": [],
  };

  const renderOutcomeBox = (
    bucket: "3-0" | "3-1" | "3-2" | "0-3" | "1-3" | "2-3",
    title: string,
    recordLabel: string,
    isAdvance: boolean
  ) => {
    const list: any[] = finalBuckets[bucket] || [];
    const boxStyle = isAdvance
      ? dark
        ? "border-cyan-400/80 bg-[#0f1c2e] shadow-[0_0_16px_rgba(34,211,238,0.16)]"
        : "border-cyan-500/80 bg-cyan-50/70 shadow-sm"
      : dark
      ? "border-rose-500/80 bg-[#1f121b] shadow-[0_0_16px_rgba(244,63,94,0.16)]"
      : "border-rose-400/80 bg-rose-50/70 shadow-sm";

    const headerColor = isAdvance
      ? "text-cyan-600 dark:text-cyan-300"
      : "text-rose-600 dark:text-rose-400";

    const clickable = bucket === "3-0" || bucket === "3-1" || bucket === "3-2" || bucket === "0-3";

    return (
      <div className={`rounded-lg border px-2.5 py-2 transition-colors ${boxStyle}`}>
        <div
          className={`mb-2 flex items-center justify-between text-[11px] font-bold ${headerColor}`}
        >
          <span>{title}</span>
          <span className="font-mono tabular-nums">{recordLabel}</span>
        </div>
        <div className="flex items-center justify-center gap-1.5">
          {list.length > 0 ? (
            list.map((t: any) => {
              const pSlot = slotByTeam[t.team_id];
              return (
                <button
                  key={t.team_id}
                  type="button"
                  disabled={!clickable}
                  onClick={() => clickable && onClickOutcomeTeam(t.team_id, bucket)}
                  title={
                    clickable
                      ? `${t.team_name} (${recordLabel}) — 点击快捷切换至 Pick'Em 对应槽位`
                      : `${t.team_name} (${recordLabel})`
                  }
                  className={`relative flex h-[44px] w-[44px] shrink-0 items-center justify-center overflow-hidden rounded-md p-0.5 transition-transform ${
                    clickable
                      ? "hover:scale-105 hover:bg-black/10 dark:hover:bg-white/10"
                      : "cursor-default opacity-85"
                  }`}
                >
                  <EntityLogo
                    entityType="team"
                    entityId={t.team_id}
                    label={t.team_name}
                    size={36}
                  />
                  {pSlot && (
                    <span
                      className={`pointer-events-none absolute bottom-0 left-1 right-1 h-[3px] rounded-full ${pickemUnderlineClass(pSlot)}`}
                    />
                  )}
                </button>
              );
            })
          ) : (
            <span className="py-1.5 font-mono text-[10px] text-[var(--text-muted)]">
              待定
            </span>
          )}
        </div>
      </div>
    );
  };

  const renderMatchCard = (m: any) => {
    const ta = m.team_a;
    const tb = m.team_b;
    const isReal = Boolean(m.locked_real);
    const lockEntry = scenarioLocks[m.match_key];
    const isScenarioLocked = Boolean(lockEntry && !isReal);
    const winA = m.winner_id === ta.team_id;
    const winB = m.winner_id === tb.team_id;
    const slotA = slotByTeam[ta.team_id];
    const slotB = slotByTeam[tb.team_id];
    const mapScores: any[] = m.map_scores || [];
    const countdown = !isReal ? formatCountdown(m.scheduled_at_utc, nowMs) : null;

    const cardBorder = isReal
      ? dark
        ? "border-cyan-400/80 shadow-[0_0_12px_rgba(34,211,238,0.16)]"
        : "border-cyan-500/80 shadow-sm"
      : isScenarioLocked
      ? dark
        ? "border-amber-400/90 shadow-[0_0_12px_rgba(245,158,11,0.22)]"
        : "border-amber-500 shadow-sm"
      : m.status === "user_pick"
      ? "border-sky-500/60"
      : dark
      ? "border-slate-700/75"
      : "border-[var(--border-subtle)]";

    const halfBg = (isWinner: boolean, isLoser: boolean) => {
      if (isWinner) {
        return dark
          ? "bg-[#13352c] hover:bg-[#184337]"
          : "bg-emerald-500/15 hover:bg-emerald-500/20";
      }
      if (isLoser) {
        return dark
          ? "bg-[#1b1520]/80 opacity-65 hover:opacity-100 hover:bg-[#231b2b]"
          : "bg-rose-500/8 opacity-70 hover:opacity-100 hover:bg-rose-500/12";
      }
      return dark
        ? "bg-[#121926] hover:bg-[#1a2436]"
        : "bg-[var(--bg-inset)] hover:bg-[var(--bg-hover)]";
    };

    const mapBreakdownTitle =
      mapScores.length > 0
        ? mapScores
            .map((ms) => `${ms.map_name.replace(/^de_/, "")} ${ms.score_a}:${ms.score_b}`)
            .join(" / ")
        : "";

    const renderCenter = () => {
      if (isReal) {
        // If BO3 with detailed per-map scores and 3 maps (like Screenshot 2), show compact map rows or series score
        if (mapScores.length === 1) {
          return (
            <div
              className="flex flex-col items-center justify-center font-mono text-[11px] font-bold leading-tight tabular-nums"
              title={mapBreakdownTitle}
            >
              <span>
                <span className={winA ? "text-cyan-500 dark:text-cyan-300" : "text-[var(--text-muted)]"}>
                  {mapScores[0].score_a}
                </span>
                <span className="mx-0.5 text-[var(--text-muted)]">:</span>
                <span className={winB ? "text-cyan-500 dark:text-cyan-300" : "text-[var(--text-muted)]"}>
                  {mapScores[0].score_b}
                </span>
              </span>
            </div>
          );
        }
        return (
          <div
            className="flex flex-col items-center justify-center font-mono text-[11px] font-bold leading-tight tabular-nums"
            title={mapBreakdownTitle || `${ta.name} ${ta.score}:${tb.score} ${tb.name}`}
          >
            <span>
              <span className={winA ? "text-cyan-500 dark:text-cyan-300" : "text-[var(--text-muted)]"}>
                {ta.score}
              </span>
              <span className="mx-0.5 text-[var(--text-muted)]">:</span>
              <span className={winB ? "text-cyan-500 dark:text-cyan-300" : "text-[var(--text-muted)]"}>
                {tb.score}
              </span>
            </span>
          </div>
        );
      }

      if (isScenarioLocked) {
        return (
          <div
            className="flex flex-col items-center justify-center gap-0.5 text-amber-500 dark:text-amber-400"
            title="已锁定该场情景（再次点击胜者可解锁）"
          >
            <Lock className="h-3 w-3" aria-hidden="true" />
            <span className="font-mono text-[9px] font-semibold leading-none">已锁</span>
          </div>
        );
      }

      if (countdown) {
        return (
          <span
            className="font-mono text-[9px] font-medium text-[var(--text-secondary)] tabular-nums"
            title={`预计开赛倒计时 ${countdown}`}
          >
            {countdown}
          </span>
        );
      }

      return (
        <div className="flex flex-col items-center justify-center leading-none">
          <span className="font-mono text-[10px] font-medium text-[var(--text-muted)]">
            vs
          </span>
          {m.best_of === 3 && (
            <span className="mt-0.5 font-mono text-[8px] text-[var(--text-muted)] opacity-75">
              BO3
            </span>
          )}
        </div>
      );
    };

    const actionHint = (team: any, isWinner: boolean) => {
      const prob = `${(Number(team.p_win ?? 0.5) * 100).toFixed(0)}%`;
      if (isReal) return `${team.name} · 已完赛锁定 (赛前模型胜率 ${prob})`;
      if (isWinner && isScenarioLocked) {
        return `${team.name} (模型胜率 ${prob}) · 已锁定情景，再次点击解除锁定`;
      }
      if (isWinner) {
        return `${team.name} (模型胜率 ${prob}) · 当前胜者，再次点击锁定该场情景并重算 Pick'Em`;
      }
      return `${team.name} (模型胜率 ${prob}) · 点击设为胜者并重排后续轮次`;
    };

    return (
      <div
        key={m.match_key}
        className={`grid h-[56px] grid-cols-[1fr_42px_1fr] overflow-hidden rounded-lg border transition-colors ${cardBorder} ${
          dark ? "bg-[#0e1522]" : "bg-[var(--bg-panel)]"
        }`}
      >
        <button
          type="button"
          disabled={isReal}
          aria-pressed={winA}
          aria-label={actionHint(ta, winA)}
          title={actionHint(ta, winA)}
          onClick={() => !isReal && onClickTeamInMatch(m, ta.team_id)}
          className={`relative flex h-full w-full items-center justify-center overflow-hidden p-0.5 transition-colors ${halfBg(
            winA,
            winB
          )} ${isReal ? "cursor-default" : "cursor-pointer"}`}
        >
          <EntityLogo
            entityType="team"
            entityId={ta.team_id}
            label={ta.name}
            size={42}
          />
          {slotA && (
            <span
              className={`pointer-events-none absolute bottom-0.5 left-1.5 right-1.5 h-[3px] rounded-full ${pickemUnderlineClass(slotA)}`}
            />
          )}
        </button>

        <div
          className={`flex items-center justify-center border-x px-0.5 text-center ${
            dark
              ? "border-slate-800/90 bg-[#0b101b]"
              : "border-[var(--border-subtle)] bg-[var(--bg-panel)]"
          }`}
        >
          {renderCenter()}
        </div>

        <button
          type="button"
          disabled={isReal}
          aria-pressed={winB}
          aria-label={actionHint(tb, winB)}
          title={actionHint(tb, winB)}
          onClick={() => !isReal && onClickTeamInMatch(m, tb.team_id)}
          className={`relative flex h-full w-full items-center justify-center overflow-hidden p-0.5 transition-colors ${halfBg(
            winB,
            winA
          )} ${isReal ? "cursor-default" : "cursor-pointer"}`}
        >
          <EntityLogo
            entityType="team"
            entityId={tb.team_id}
            label={tb.name}
            size={42}
          />
          {slotB && (
            <span
              className={`pointer-events-none absolute bottom-0.5 left-1.5 right-1.5 h-[3px] rounded-full ${pickemUnderlineClass(slotB)}`}
            />
          )}
        </button>
      </div>
    );
  };

  const renderRoundBuckets = (roundNum: number) => {
    const rnd = roundByNum[roundNum];
    if (!rnd) return null;
    const buckets: any[] = rnd.buckets || [];
    return (
      <div className="flex flex-col gap-2">
        {buckets.map((bkt: any, bIdx: number) => (
          <div key={bkt.bucket} className="flex flex-col gap-1.5">
            {buckets.length > 1 && bIdx > 0 && (
              <div
                className="my-0.5 flex items-center gap-1.5 px-0.5"
                aria-hidden="true"
              >
                <span className="h-px flex-1 bg-[var(--border-subtle)] opacity-60" />
                <span className="font-mono text-[9px] text-[var(--text-muted)]">
                  {bkt.bucket}
                </span>
                <span className="h-px flex-1 bg-[var(--border-subtle)] opacity-60" />
              </div>
            )}
            {(bkt.matches || []).map((m: any) => renderMatchCard(m))}
          </div>
        ))}
      </div>
    );
  };

  const arrow = (
    <div
      className="flex shrink-0 items-center justify-center px-0.5 text-[var(--text-muted)] opacity-55"
      aria-hidden="true"
    >
      <ArrowRight className="h-4 w-4" />
    </div>
  );

  return (
    <section
      aria-label="瑞士轮交互推演图"
      className={`rounded-xl border p-3.5 shadow-panel ${
        dark
          ? "border-slate-700/80 bg-[#0b111c]"
          : "border-[var(--border-strong)] bg-[var(--bg-panel)]"
      }`}
    >
      {/* Compact Board Header */}
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex flex-wrap items-center gap-3 text-[11px] text-[var(--text-muted)]">
          <span className="font-semibold text-[var(--text-main)]">
            瑞士轮对阵沙盘（Valve Buchholz 实时重排）
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-cyan-400" />
            已完赛
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="h-2 w-2 rounded-full bg-amber-400" />
            情景锁定
          </span>
          <span className="inline-flex items-center gap-1.5">
            底条标记：
            <span className="inline-flex items-center gap-1">
              <span className="h-1 w-3 rounded-full bg-emerald-400" />
              3-0
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="h-1 w-3 rounded-full bg-blue-400" />
              3-X
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="h-1 w-3 rounded-full bg-rose-400" />
              0-3
            </span>
          </span>
          {loading && (
            <span className="font-mono text-[10px] text-[var(--accent)]">
              同步对阵中…
            </span>
          )}
        </div>

        <div className="flex items-center gap-1.5">
          <Button
            type="button"
            variant="accent"
            size="xs"
            disabled={!bracket.pickem_export?.is_complete}
            onClick={onSyncToPickem}
          >
            <Wand2 className="h-3 w-3" aria-hidden="true" />
            将推演结果填入 Pick&apos;Em
          </Button>
          {hasCustomClicks && (
            <Button
              type="button"
              variant="secondary"
              size="xs"
              onClick={onResetBracket}
            >
              <RotateCcw className="h-3 w-3" aria-hidden="true" />
              重置推演
            </Button>
          )}
        </div>
      </div>

      {/* 6-Column Horizontal Swiss Flow (majors.im layout) */}
      <div className="overflow-x-auto pb-2">
        <div className="inline-flex min-w-full items-center justify-center gap-1.5 px-1">
          {/* Col 1: Round 1 */}
          <div className="flex w-[166px] shrink-0 flex-col gap-1.5">
            <div className="whitespace-nowrap text-center font-mono text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Round 1 · 0-0
            </div>
            {renderRoundBuckets(1)}
          </div>

          {arrow}

          {/* Col 2: Round 2 */}
          <div className="flex w-[166px] shrink-0 flex-col gap-1.5">
            <div className="whitespace-nowrap text-center font-mono text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Round 2 · 1-0/0-1
            </div>
            {renderRoundBuckets(2)}
          </div>

          {arrow}

          {/* Col 3: Round 3 */}
          <div className="flex w-[166px] shrink-0 flex-col gap-1.5">
            <div className="whitespace-nowrap text-center font-mono text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Round 3 · 2-0/1-1/0-2
            </div>
            {renderRoundBuckets(3)}
          </div>

          {arrow}

          {/* Col 4: 3:0 + Round 4 + 0:3 */}
          <div className="flex w-[166px] shrink-0 flex-col gap-2">
            <div className="whitespace-nowrap text-center font-mono text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Round 4 · 2-1/1-2
            </div>
            {renderOutcomeBox("3-0", "晋级", "3:0", true)}
            {renderRoundBuckets(4)}
            {renderOutcomeBox("0-3", "淘汰", "0:3", false)}
          </div>

          {arrow}

          {/* Col 5: 3:1 + Round 5 + 1:3 */}
          <div className="flex w-[166px] shrink-0 flex-col gap-2">
            <div className="whitespace-nowrap text-center font-mono text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Round 5 · 2-2
            </div>
            {renderOutcomeBox("3-1", "晋级", "3:1", true)}
            {renderRoundBuckets(5)}
            {renderOutcomeBox("1-3", "淘汰", "1:3", false)}
          </div>

          {arrow}

          {/* Col 6: 3:2 + 2:3 */}
          <div className="flex w-[160px] shrink-0 flex-col justify-center gap-3">
            <div className="whitespace-nowrap text-center font-mono text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              终局
            </div>
            {renderOutcomeBox("3-2", "晋级", "3:2", true)}
            {renderOutcomeBox("2-3", "淘汰", "2:3", false)}
          </div>
        </div>
      </div>
    </section>
  );
}
