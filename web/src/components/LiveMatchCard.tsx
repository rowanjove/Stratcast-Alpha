import { Clock, Eye, Radio, Swords } from "lucide-react";
import { EntityLogo } from "./EntityLogo";
import { Badge, Button } from "./ui/Primitives";

export interface LiveMatchCardProps {
  match: any;
  flashTimestamp?: number;
  compact?: boolean;
  onPredict?: (m: any) => void;
  onInspect?: (m: any) => void;
}

const STATUS_META: Record<
  string,
  { label: string; tone: "live" | "accent" | "win" | "warn" | "loss" | "neutral"; pulse?: boolean }
> = {
  live: { label: "LIVE 进行中", tone: "live", pulse: true },
  paused: { label: "暂停中", tone: "warn" },
  map_break: { label: "图间休息", tone: "warn" },
  starting_soon: { label: "即将开赛", tone: "accent" },
  upcoming: { label: "未开始", tone: "neutral" },
  delayed: { label: "赛程延迟", tone: "warn" },
  finished: { label: "已完赛", tone: "win" },
  forfeit: { label: "弃权", tone: "loss" },
  cancelled: { label: "已取消", tone: "neutral" },
  unavailable: { label: "数据暂不可用", tone: "loss" },
};

function fmtTime(iso?: string | null): string {
  if (!iso) return "待定";
  try {
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso.slice(5, 16);
    const mm = String(d.getMonth() + 1).padStart(2, "0");
    const dd = String(d.getDate()).padStart(2, "0");
    const hh = String(d.getHours()).padStart(2, "0");
    const mi = String(d.getMinutes()).padStart(2, "0");
    return `${mm}-${dd} ${hh}:${mi}`;
  } catch {
    return iso.slice(5, 16);
  }
}

export function LiveMatchCard({
  match,
  flashTimestamp,
  compact = false,
  onPredict,
  onInspect,
}: LiveMatchCardProps) {
  const st = STATUS_META[match.live_status] || STATUS_META.upcoming;
  const isLive = ["live", "paused", "map_break"].includes(match.live_status);
  const isFinished = ["finished", "forfeit"].includes(match.live_status);
  const hasRealScore =
    isLive ||
    isFinished ||
    match.series_score_t1 > 0 ||
    match.series_score_t2 > 0;
  const maps: any[] = Array.isArray(match.map_scores) ? match.map_scores : [];
  const flashKey = flashTimestamp ? `${match.series_id}-${flashTimestamp}` : match.series_id;

  const t1Won = isFinished && match.winner_team_id && match.winner_team_id === match.team1_id;
  const t2Won = isFinished && match.winner_team_id && match.winner_team_id === match.team2_id;

  return (
    <div
      className={`card-interactive rounded-md border bg-[var(--bg-panel)] ${
        isLive
          ? "border-[var(--live-border)] shadow-panel"
          : "border-[var(--border-subtle)] hover:border-[var(--border-strong)]"
      } ${compact ? "p-2.5" : "p-3.5"}`}
    >
      {/* Top Broadcast Meta Row */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
        <div className="flex min-w-0 items-center gap-1.5">
          <Badge tone={st.tone}>
            {st.pulse && <span className="live-dot-pulse h-1.5 w-1.5 rounded-full bg-[var(--live)]" />}
            {st.label}
          </Badge>
          <span className="font-mono text-[10px] text-[var(--text-muted)]">BO{match.best_of}</span>
          {match.tournament_name && (
            <span className="truncate text-[var(--text-secondary)]">{match.tournament_name}</span>
          )}
          {match.round_label && (
            <span className="hidden truncate text-[var(--text-muted)] sm:inline">
              · {match.round_label}
            </span>
          )}
        </div>
        <div className="flex items-center gap-2 text-[10px] text-[var(--text-muted)] tabular-nums">
          <span className="inline-flex items-center gap-1">
            <Clock className="h-3 w-3" />
            {fmtTime(match.scheduled_at_utc)}
          </span>
          {match.last_received_utc && (
            <span className="hidden font-mono md:inline" title={`来源: ${match.source_id}`}>
              更新 {match.last_received_utc.slice(11, 16)}Z
            </span>
          )}
        </div>
      </div>

      {/* Center Scoreboard Row */}
      <div className="mt-2.5 grid grid-cols-12 items-center gap-2">
        {/* Team 1 */}
        <div className="col-span-5 flex min-w-0 items-center justify-end gap-2">
          <span
            className={`truncate text-right text-xs font-semibold sm:text-[13px] ${
              t1Won
                ? "text-[var(--win)]"
                : t2Won
                ? "text-[var(--text-muted)]"
                : "text-[var(--text-main)]"
            }`}
          >
            {match.team1_name}
          </span>
          <EntityLogo
            entityType="team"
            entityId={match.team1_id || match.team1_name}
            label={match.team1_name}
            size={compact ? 24 : 28}
          />
        </div>

        {/* Center Series Score (NEVER show fake 0:0 for upcoming/unavailable) */}
        <div
          key={flashKey}
          className={`col-span-2 flex flex-col items-center justify-center rounded-sm px-1 py-0.5 ${
            flashTimestamp ? "score-flash" : ""
          }`}
        >
          {match.live_status === "unavailable" ? (
            <span className="text-[10px] font-medium text-[var(--loss)]">暂无实时</span>
          ) : hasRealScore ? (
            <div className="score-num font-mono text-base font-bold tracking-tight">
              <span className={t1Won ? "text-[var(--win)]" : "text-[var(--text-main)]"}>
                {match.series_score_t1}
              </span>
              <span className="mx-1 text-[var(--text-muted)]">:</span>
              <span className={t2Won ? "text-[var(--win)]" : "text-[var(--text-main)]"}>
                {match.series_score_t2}
              </span>
            </div>
          ) : (
            <span className="font-mono text-xs font-semibold uppercase tracking-widest text-[var(--text-muted)]">
              VS
            </span>
          )}
          {isLive && match.current_map_name && (
            <div className="mt-0.5 flex items-center gap-1 font-mono text-[10px] text-[var(--accent)] tabular-nums">
              <Radio className="h-2.5 w-2.5" />
              <span>{match.current_map_name}</span>
              {match.current_map_t1_rounds != null && match.current_map_t2_rounds != null && (
                <span>
                  {match.current_map_t1_rounds}:{match.current_map_t2_rounds}
                </span>
              )}
            </div>
          )}
        </div>

        {/* Team 2 */}
        <div className="col-span-5 flex min-w-0 items-center justify-start gap-2">
          <EntityLogo
            entityType="team"
            entityId={match.team2_id || match.team2_name}
            label={match.team2_name}
            size={compact ? 24 : 28}
          />
          <span
            className={`truncate text-left text-xs font-semibold sm:text-[13px] ${
              t2Won
                ? "text-[var(--win)]"
                : t1Won
                ? "text-[var(--text-muted)]"
                : "text-[var(--text-main)]"
            }`}
          >
            {match.team2_name}
          </span>
        </div>
      </div>

      {/* Bottom Map Pills + Actions */}
      <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-subtle)] pt-2">
        <div className="flex flex-wrap items-center gap-1.5 text-[10px]">
          {maps.length > 0 ? (
            maps.map((mp: any) => (
              <span
                key={mp.map_number}
                className="inline-flex items-center gap-1 rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-1.5 py-0.5 font-mono tabular-nums"
              >
                <span className="text-[var(--text-muted)]">{mp.map_name}</span>
                <span className="font-semibold text-[var(--text-main)]">
                  {mp.t1_rounds ?? "-"}:{mp.t2_rounds ?? "-"}
                </span>
              </span>
            ))
          ) : (
            <span className="text-[var(--text-muted)]">
              {match.live_status === "unavailable"
                ? "源连接中断，待网络恢复后自动补录"
                : isLive
                ? "等待地图回合数据回传"
                : "地图 BP 待公布"}
            </span>
          )}
        </div>

        <div className="flex items-center gap-1.5">
          {/* Strictly forbid normal predict entry on finished/live matches without verified live feed */}
          {match.can_predict && onPredict && (
            <Button variant="accent" size="xs" onClick={() => onPredict(match)}>
              <Swords className="h-3 w-3" /> 预测对局
            </Button>
          )}
          {onInspect && (
            <Button variant="ghost" size="xs" onClick={() => onInspect(match)}>
              <Eye className="h-3 w-3" /> {isFinished ? "赛果详情" : "详情"}
            </Button>
          )}
        </div>
      </div>
    </div>
  );
}
