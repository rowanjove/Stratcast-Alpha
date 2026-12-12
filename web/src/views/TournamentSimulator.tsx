import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Award,
  Download,
  Lock,
  Maximize2,
  Minimize2,
  Redo2,
  RotateCcw,
  Save,
  Scan,
  Sparkles,
  Trash2,
  Undo2,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { api } from "../api/client";
import { EntityLink } from "../components/EntityLink";
import { EntityLogo } from "../components/EntityLogo";
import { ModelSelect } from "../components/ModelSelect";
import {
  Badge,
  Button,
  DataTableWrapper,
  ErrorBanner,
  PageHeader,
  Panel,
  SectionHeader,
  SkeletonBlock,
} from "../components/ui/Primitives";
import { useNav } from "../context/NavigationContext";

interface Props {
  initialEventId?: string;
  initialStageId?: string;
  dark: boolean;
}

export function TournamentSimulator({ initialEventId, initialStageId }: Props) {
  const { navigateTo, setPickemBridge } = useNav();
  const [events, setEvents] = useState<any[]>([]);
  const [eventId, setEventId] = useState(initialEventId || "");
  const [stageId, setStageId] = useState(initialStageId || "");
  const [modelId, setModelId] = useState("CHAMPION");
  const [mode, setMode] = useState<"standard" | "counterfactual">("standard");
  const [nSims, setNSims] = useState(20000);
  const [picks, setPicks] = useState<Record<string, string>>({});
  const [undoStack, setUndoStack] = useState<Record<string, string>[]>([]);
  const [redoStack, setRedoStack] = useState<Record<string, string>[]>([]);
  const [result, setResult] = useState<any>(null);
  const [scenarios, setScenarios] = useState<any[]>([]);
  const [scenName, setScenName] = useState("");
  const [zoom, setZoom] = useState(1);
  const [overviewOpen, setOverviewOpen] = useState(false);
  const [standingsSort, setStandingsSort] = useState<string>("p_advance");
  const [actionHint, setActionHint] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const canvasWrapRef = useRef<HTMLDivElement | null>(null);
  const canvasInnerRef = useRef<HTMLDivElement | null>(null);
  const panDrag = useRef<{ x: number; sl: number; moved: boolean } | null>(null);

  useEffect(() => {
    api.events({ tier: "S" }).then((res) => {
      const allList = res.data.events || [];
      const activeList = allList.filter((e: any) => e.status === "ongoing" || e.status === "upcoming");
      const list = activeList.length > 0 ? activeList : allList;
      setEvents(list);
      if (!initialEventId && list.length > 0) {
        const ongoing = list.find(
          (e: any) =>
            e.status === "ongoing" &&
            (e.stages || []).some((s: any) => s.stage_type === "swiss" && s.seeds_count === 16)
        );
        const upcoming = list.find(
          (e: any) =>
            e.status === "upcoming" &&
            (e.stages || []).some((s: any) => s.stage_type === "swiss" && s.seeds_count === 16)
        );
        const chosen = ongoing || upcoming || list[0];
        setEventId(chosen.tournament_id);
        const ongoingSw = (chosen.stages || []).find(
          (s: any) => s.stage_type === "swiss" && s.seeds_count === 16 && s.status !== "completed"
        );
        const sw =
          ongoingSw ||
          (chosen.stages || []).find((s: any) => s.stage_type === "swiss") ||
          chosen.stages?.[0];
        if (sw) setStageId(sw.stage_id);
      }
    });
  }, [initialEventId]);

  useEffect(() => {
    if (initialEventId) setEventId(initialEventId);
    if (initialStageId) setStageId(initialStageId);
  }, [initialEventId, initialStageId]);

  const currentEvent = events.find((e) => e.tournament_id === eventId);

  const loadScenarios = (evId: string, stId: string) => {
    if (!evId) return;
    api
      .bracketScenarios(evId, stId || undefined)
      .then((res) => setScenarios(res.data.scenarios || []))
      .catch(() => {});
  };

  const evaluate = (
    nextPicks: Record<string, string>,
    opts?: { autoFill?: string | null; modeOverride?: "standard" | "counterfactual" }
  ) => {
    if (!eventId) return;
    if (abortRef.current) abortRef.current.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setLoading(true);
    setError(null);
    api
      .bracketEvaluate(
        {
          event_id: eventId,
          stage_id: stageId || undefined,
          picks: nextPicks,
          mode: opts?.modeOverride ?? mode,
          model_id: modelId,
          auto_fill: opts?.autoFill ?? null,
          n_sims: nSims,
        },
        ctrl.signal
      )
      .then((res) => {
        setResult(res.data);
        if (opts?.autoFill && res.data.active_picks) {
          setPicks(res.data.active_picks);
        } else if (res.data.active_picks && Object.keys(nextPicks).length > 0) {
          setPicks(res.data.active_picks);
        }
      })
      .catch((e) => {
        if (e.name !== "AbortError") setError(e.message);
      })
      .finally(() => {
        if (abortRef.current === ctrl) setLoading(false);
      });
  };

  useEffect(() => {
    if (eventId) {
      evaluate(picks);
      loadScenarios(eventId, stageId);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [eventId, stageId, modelId, mode, nSims]);

  const commitPicks = (next: Record<string, string>) => {
    setActionHint(null);
    setUndoStack((u) => [...u.slice(-24), picks]);
    setRedoStack([]);
    setPicks(next);
    evaluate(next);
  };

  const handleSelectWinner = (match: any, winnerId: string) => {
    if (match.locked_real && mode !== "counterfactual") {
      setActionHint(
        `对阵「${match.team_a.short_name || match.team_a.name} vs ${
          match.team_b.short_name || match.team_b.name
        }」已完赛锁定。如需推演假设改判，请先开启上方「反事实模式」。`
      );
      return;
    }
    const next = { ...picks };
    if (next[match.match_key] === winnerId) {
      delete next[match.match_key];
    } else {
      next[match.match_key] = winnerId;
    }
    commitPicks(next);
  };

  const handleUndo = () => {
    if (!undoStack.length) return;
    const prev = undoStack[undoStack.length - 1];
    setUndoStack((u) => u.slice(0, -1));
    setRedoStack((r) => [...r, picks]);
    setPicks(prev);
    evaluate(prev);
  };

  const handleRedo = () => {
    if (!redoStack.length) return;
    const nxt = redoStack[redoStack.length - 1];
    setRedoStack((r) => r.slice(0, -1));
    setUndoStack((u) => [...u, picks]);
    setPicks(nxt);
    evaluate(nxt);
  };

  const handleResetRound = (roundNum: number) => {
    const next = { ...picks };
    Object.keys(next).forEach((k) => {
      if (k.startsWith(`R${roundNum}:`)) delete next[k];
    });
    commitPicks(next);
  };

  const handleFitWidth = () => {
    const wrap = canvasWrapRef.current;
    const inner = canvasInnerRef.current;
    if (!wrap || !inner) return;
    const avail = wrap.clientWidth - 28;
    const natural = inner.scrollWidth;
    if (natural > 0 && avail > 0) {
      const target = Math.max(0.55, Math.min(1.15, +(avail / natural).toFixed(2)));
      setZoom(target);
    }
  };

  const handleSaveScenario = () => {
    if (!result) return;
    api
      .saveBracketScenario({
        name: scenName.trim() || `${result.stage_name} 推演方案`,
        event_id: result.tournament_id,
        stage_id: result.stage_id,
        model_id: modelId,
        mode,
        picks,
      })
      .then(() => {
        setScenName("");
        loadScenarios(result.tournament_id, result.stage_id);
      })
      .catch((e) => setError(e.message));
  };

  const handleExportBracket = () => {
    if (!result) return;
    const blob = new Blob([JSON.stringify(result, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `stratcast-bracket-${result.stage_id.replace(/[^a-zA-Z0-9_-]/g, "_")}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleExportPickem = () => {
    if (!result?.pickem_export) return;
    setPickemBridge({
      eventId: result.tournament_id,
      stageId: result.stage_id,
      three_zero: result.pickem_export.three_zero || [],
      advance: result.pickem_export.advance || [],
      zero_three: result.pickem_export.zero_three || [],
    });
    navigateTo({
      tab: "pickem",
      entityId: result.tournament_id,
      subId: result.stage_id,
    });
  };

  const statusMeta = (m: any): { text: string; tone: "win" | "violet" | "accent" | "warn" | "neutral" } => {
    if (m.status === "finished_real") return { text: "完赛锁定", tone: "win" };
    if (m.status === "counterfactual_override") return { text: "反事实覆写", tone: "violet" };
    if (m.status === "user_pick") return { text: "手动推演", tone: "accent" };
    if (m.status === "model_auto") return { text: "模型预测", tone: "warn" };
    if (m.status === "live_scheduled") return { text: "已公布对阵", tone: "accent" };
    return { text: "待定推演", tone: "neutral" };
  };

  const bucketTone = (bucket: string) => {
    if (bucket.startsWith("2-0") || bucket.startsWith("2-1"))
      return "border-l-2 border-l-[var(--win)]";
    if (bucket.startsWith("0-2") || bucket.startsWith("1-2"))
      return "border-l-2 border-l-[var(--loss)]";
    if (bucket === "2-2") return "border-l-2 border-l-[var(--warn)]";
    return "border-l-2 border-l-[var(--accent)]";
  };

  const sortedStandings = useMemo(() => {
    const list = [...(result?.standings || [])];
    list.sort((a, b) => Number(b[standingsSort] ?? 0) - Number(a[standingsSort] ?? 0));
    return list;
  }, [result?.standings, standingsSort]);

  const onCanvasMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    if ((e.target as HTMLElement).closest("button")) return;
    if (!canvasWrapRef.current) return;
    panDrag.current = {
      x: e.clientX,
      sl: canvasWrapRef.current.scrollLeft,
      moved: false,
    };
  };

  const onCanvasMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!panDrag.current || !canvasWrapRef.current) return;
    const dx = e.clientX - panDrag.current.x;
    if (Math.abs(dx) > 4) panDrag.current.moved = true;
    canvasWrapRef.current.scrollLeft = panDrag.current.sl - dx;
  };

  const onCanvasMouseUp = () => {
    panDrag.current = null;
  };

  const renderBracketBoard = (isModal = false) => {
    const rounds: any[] = result?.rounds || [];
    const isSingleElim = result?.stage_type === "single_elim";
    return (
      <div
        ref={isModal ? undefined : canvasInnerRef}
        className="flex min-w-max items-stretch gap-5 transition-transform duration-150"
        style={
          isModal
            ? undefined
            : { transform: `scale(${zoom})`, transformOrigin: "top left" }
        }
      >
        {rounds.map((rnd: any, rIdx: number) => (
          <div key={rnd.round} className="flex w-60 shrink-0 flex-col">
            <div className="mb-2.5 flex items-center justify-between border-b border-[var(--border-subtle)] pb-1.5 text-xs">
              <span className="font-semibold tracking-tight text-[var(--text-main)]">
                {rnd.label}
              </span>
              <button
                type="button"
                onClick={() => handleResetRound(rnd.round)}
                className="text-[11px] text-[var(--text-muted)] hover:text-[var(--accent)]"
              >
                重置本轮
              </button>
            </div>

            <div
              className={`flex flex-1 flex-col ${
                isSingleElim && rIdx > 0 ? "justify-around gap-4" : "gap-3"
              }`}
            >
              {(rnd.buckets || []).map((bkt: any) => (
                <div key={bkt.bucket} className="space-y-1.5">
                  <div
                    className={`flex items-center justify-between rounded-sm bg-[var(--bg-inset)] px-2 py-1 font-mono text-[10px] font-semibold text-[var(--text-secondary)] ${
                      result.stage_type === "swiss" ? bucketTone(String(bkt.bucket)) : ""
                    }`}
                  >
                    <span>{result.stage_type === "swiss" ? `战绩组 ${bkt.bucket}` : bkt.bucket}</span>
                    <span>BO{bkt.matches[0]?.best_of || 1}</span>
                  </div>

                  {bkt.matches.map((m: any) => {
                    const sm = statusMeta(m);
                    const winA = m.winner_id === m.team_a.team_id;
                    const winB = m.winner_id === m.team_b.team_id;
                    const isRealLocked = m.locked_real && mode !== "counterfactual";
                    return (
                      <div
                        key={m.match_key}
                        className={`rounded-md border bg-[var(--bg-panel)] p-1.5 text-xs tabular-nums transition-colors ${
                          m.status === "user_pick"
                            ? "border-[var(--accent-border)]"
                            : m.status === "counterfactual_override"
                            ? "border-[var(--violet-border)]"
                            : "border-[var(--border-subtle)]"
                        }`}
                      >
                        <div className="mb-1 flex items-center justify-between px-0.5 text-[10px]">
                          <Badge tone={sm.tone}>{sm.text}</Badge>
                          <span className="inline-flex items-center gap-1 font-mono text-[var(--text-muted)]">
                            {m.locked_real && <Lock className="h-2.5 w-2.5" />}
                            BO{m.best_of}
                          </span>
                        </div>
                        {[
                          { side: m.team_a, won: winA },
                          { side: m.team_b, won: winB },
                        ].map(({ side, won }) => {
                          const isUserWin = won && m.status === "user_pick";
                          const isRealWin = won && m.status === "finished_real";
                          const isCfWin = won && m.status === "counterfactual_override";
                          const isAutoWin = won && m.status === "model_auto";
                          const rowHighlight = isRealWin
                            ? "border-l-2 border-l-[var(--win)] bg-[var(--win-soft)] text-[var(--text-main)] font-semibold"
                            : isCfWin
                            ? "border-l-2 border-l-[var(--violet)] bg-[var(--violet-soft)] text-[var(--text-main)] font-semibold"
                            : isUserWin
                            ? "border-l-2 border-l-[var(--accent)] bg-[var(--accent-soft)] text-[var(--text-main)] font-semibold"
                            : isAutoWin
                            ? "border-l-2 border-l-[var(--warn)] bg-[var(--warn-soft)] text-[var(--text-main)] font-medium"
                            : "border-l-2 border-l-transparent text-[var(--text-secondary)] hover:bg-[var(--bg-hover)]";
                          return (
                            <button
                              key={side.team_id}
                              type="button"
                              aria-pressed={won}
                              onClick={() => handleSelectWinner(m, side.team_id)}
                              title={
                                isRealLocked
                                  ? "真实比赛已完赛锁定（开启反事实模式可改判）"
                                  : `点击选择 ${side.name} 获胜`
                              }
                              className={`mt-0.5 flex w-full items-center justify-between gap-2 rounded-sm px-2 py-1.5 text-left transition-colors ${rowHighlight} ${
                                isRealLocked ? "cursor-not-allowed opacity-90" : "cursor-pointer"
                              }`}
                            >
                              <span className="flex min-w-0 items-center gap-2">
                                <EntityLogo
                                  entityType="team"
                                  entityId={side.team_id}
                                  label={side.name}
                                  size={20}
                                />
                                <span className="truncate text-xs">
                                  {side.short_name || side.name}
                                </span>
                              </span>
                              <span
                                className={`shrink-0 font-mono text-[11px] ${
                                  won ? "text-[var(--text-main)]" : "text-[var(--text-muted)]"
                                }`}
                              >
                                {m.status === "finished_real"
                                  ? side.score
                                  : `${(side.p_win * 100).toFixed(0)}%`}
                              </span>
                            </button>
                          );
                        })}
                      </div>
                    );
                  })}
                </div>
              ))}
            </div>
          </div>
        ))}

        {/* Final Swiss Buckets */}
        {result?.stage_type === "swiss" && result?.final_buckets && (
          <div className="w-60 shrink-0 space-y-2 border-l border-[var(--border-subtle)] pl-4">
            <div className="border-b border-[var(--border-subtle)] pb-1.5 text-xs font-semibold text-[var(--win)]">
              最终分区 (晋级 / 淘汰)
            </div>
            {(
              [
                ["3-0", "晋级 3-0", "border-l-[var(--win)] text-[var(--win)]"],
                ["3-1", "晋级 3-1", "border-l-[var(--accent)] text-[var(--accent)]"],
                ["3-2", "晋级 3-2", "border-l-[var(--accent)] text-[var(--accent)]"],
                ["2-3", "淘汰 2-3", "border-l-[var(--border-strong)] text-[var(--text-muted)]"],
                ["1-3", "淘汰 1-3", "border-l-[var(--border-strong)] text-[var(--text-muted)]"],
                ["0-3", "淘汰 0-3", "border-l-[var(--loss)] text-[var(--loss)]"],
              ] as const
            ).map(([bk, lbl, cls]) => (
              <div
                key={bk}
                className={`rounded-md border border-[var(--border-subtle)] border-l-2 bg-[var(--bg-inset)] p-2 text-xs ${cls}`}
              >
                <div className="mb-1 flex justify-between font-mono text-[10px] font-semibold">
                  <span>{lbl}</span>
                  <span>{(result.final_buckets[bk] || []).length}队</span>
                </div>
                <div className="space-y-1">
                  {(result.final_buckets[bk] || []).map((t: any) => (
                    <div
                      key={t.team_id}
                      className="flex items-center justify-between text-[var(--text-main)]"
                    >
                      <EntityLink
                        entityType="team"
                        entityId={t.team_id}
                        label={t.team_name}
                        logoSize={16}
                      />
                      <span className="font-mono text-[10px] text-[var(--text-muted)]">
                        BH {t.buchholz}
                      </span>
                    </div>
                  ))}
                  {(result.final_buckets[bk] || []).length === 0 && (
                    <div className="text-[10px] text-[var(--text-muted)]">待确定</div>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    );
  };

  return (
    <div className="space-y-4">
      <PageHeader
        title="赛事推演工作台"
        subtitle="点击对阵中战队 Logo 直接选定胜者，规则引擎实时重算 Buchholz 难度分、下轮配对与条件蒙特卡洛分布"
        actions={
          <>
            <select
              aria-label="选择赛事"
              value={eventId}
              onChange={(e) => {
                const ev = events.find((x) => x.tournament_id === e.target.value);
                setEventId(e.target.value);
                setStageId(ev?.stages?.[0]?.stage_id || "");
                setPicks({});
                setUndoStack([]);
                setActionHint(null);
              }}
              className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2.5 py-1.5"
            >
              {events.map((ev) => (
                <option key={ev.tournament_id} value={ev.tournament_id}>
                  {ev.name}
                </option>
              ))}
            </select>
            <select
              aria-label="选择赛段"
              value={stageId}
              onChange={(e) => {
                setStageId(e.target.value);
                setPicks({});
                setUndoStack([]);
                setActionHint(null);
              }}
              className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2.5 py-1.5"
            >
              {(currentEvent?.stages || []).map((st: any) => (
                <option key={st.stage_id} value={st.stage_id}>
                  {st.stage_name} ({st.stage_type})
                </option>
              ))}
            </select>
            <ModelSelect
              ariaLabel="选择模型"
              value={modelId}
              onChange={setModelId}
              className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2 py-1.5"
            />
            <select
              aria-label="模拟次数"
              value={nSims}
              onChange={(e) => setNSims(Number(e.target.value))}
              className="rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2 py-1.5"
            >
              <option value={10000}>10,000 次</option>
              <option value={20000}>20,000 次</option>
              <option value={50000}>50,000 次</option>
            </select>
          </>
        }
      />

      {/* Action Toolbar */}
      <Panel className="py-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex flex-wrap items-center gap-1.5">
            <Button variant="secondary" size="xs" onClick={handleUndo} disabled={!undoStack.length}>
              <Undo2 className="h-3.5 w-3.5" /> 撤销
            </Button>
            <Button variant="secondary" size="xs" onClick={handleRedo} disabled={!redoStack.length}>
              <Redo2 className="h-3.5 w-3.5" /> 重做
            </Button>
            <Button variant="secondary" size="xs" onClick={() => commitPicks({})}>
              <RotateCcw className="h-3.5 w-3.5" /> 清空推演
            </Button>
            <Button
              variant="accent"
              size="xs"
              onClick={() => evaluate(picks, { autoFill: "greedy_favorite" })}
            >
              <Sparkles className="h-3.5 w-3.5" /> 按最高胜率自动填充
            </Button>
            <Button
              variant="secondary"
              size="xs"
              onClick={() => evaluate(picks, { autoFill: "representative_modal" })}
            >
              采样代表路径
            </Button>
            <button
              type="button"
              onClick={() =>
                setMode((m) => (m === "standard" ? "counterfactual" : "standard"))
              }
              className={`inline-flex items-center gap-1 rounded-md border px-2.5 py-1 text-[11px] font-medium transition-colors ${
                mode === "counterfactual"
                  ? "border-[var(--violet-border)] bg-[var(--violet-soft)] text-[var(--violet)]"
                  : "border-[var(--border-strong)] bg-[var(--bg-inset)] text-[var(--text-secondary)] hover:text-[var(--text-main)]"
              }`}
            >
              <Lock className="h-3 w-3" />
              {mode === "counterfactual" ? "反事实模式 (可改历史)" : "标准模式 (真实锁定)"}
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {result?.stage_type === "swiss" && (
              <Button variant="primary" size="xs" onClick={handleExportPickem}>
                <Award className="h-3.5 w-3.5" /> 转为 Pick&apos;Em 作业
              </Button>
            )}
            <Button variant="secondary" size="xs" onClick={handleExportBracket}>
              <Download className="h-3.5 w-3.5" /> 导出
            </Button>
            <div className="ml-1 inline-flex items-center gap-1 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-1.5 py-0.5">
              <button
                type="button"
                onClick={() => setZoom((z) => Math.max(0.55, +(z - 0.1).toFixed(2)))}
                title="缩小画布"
                className="p-0.5 text-[var(--text-muted)] hover:text-[var(--text-main)]"
              >
                <ZoomOut className="h-3.5 w-3.5" />
              </button>
              <span className="w-10 text-center font-mono text-[11px] tabular-nums">
                {Math.round(zoom * 100)}%
              </span>
              <button
                type="button"
                onClick={() => setZoom((z) => Math.min(1.3, +(z + 0.1).toFixed(2)))}
                title="放大画布"
                className="p-0.5 text-[var(--text-muted)] hover:text-[var(--text-main)]"
              >
                <ZoomIn className="h-3.5 w-3.5" />
              </button>
              <button
                type="button"
                onClick={handleFitWidth}
                title="适应窗口宽度"
                className="inline-flex items-center gap-1 rounded-sm px-1.5 py-0.5 text-[11px] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--accent)]"
              >
                <Scan className="h-3 w-3" /> 适应窗口
              </button>
              <button
                type="button"
                onClick={() => setOverviewOpen(true)}
                title="一键全局总览"
                className="inline-flex items-center gap-1 rounded-sm px-1.5 py-0.5 text-[11px] text-[var(--text-secondary)] hover:bg-[var(--bg-hover)] hover:text-[var(--accent)]"
              >
                <Maximize2 className="h-3 w-3" /> 全局
              </button>
            </div>
          </div>
        </div>
      </Panel>

      {/* Alerts & Feedback */}
      {actionHint && (
        <div className="flex items-center justify-between gap-2 rounded-md border border-[var(--warn-border)] bg-[var(--warn-soft)] px-3 py-2 text-xs text-[var(--warn)]">
          <span>{actionHint}</span>
          <button
            type="button"
            onClick={() => setActionHint(null)}
            className="rounded p-0.5 hover:bg-black/10"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}
      {result?.is_counterfactual && (
        <div className="flex items-center gap-2 rounded-md border border-[var(--violet-border)] bg-[var(--violet-soft)] px-3 py-2 text-xs text-[var(--violet)]">
          <AlertTriangle className="h-4 w-4 shrink-0" />
          <span>
            当前处于独立反事实分析模式，对历史完赛结果的修改仅在本次推演生效，绝不会写入真实数据库。
          </span>
        </div>
      )}
      {result?.path_disclaimer && (
        <div className="rounded-md border border-[var(--warn-border)] bg-[var(--warn-soft)] px-3 py-2 text-xs text-[var(--warn)]">
          {result.path_disclaimer}
        </div>
      )}
      {(result?.invalidated_picks?.length > 0 || result?.locked_override_warnings?.length > 0) && (
        <div className="rounded-md border border-[var(--warn-border)] bg-[var(--warn-soft)] px-3 py-2 text-xs text-[var(--warn)]">
          {result.invalidated_picks?.length > 0 && (
            <div>
              上游胜者变动导致 {result.invalidated_picks.length} 场下游对阵变化，已自动清理失效的旧选择。
            </div>
          )}
          {(result.locked_override_warnings || []).map((w: string, idx: number) => (
            <div key={idx}>{w}</div>
          ))}
        </div>
      )}
      {error && <ErrorBanner message={error} onRetry={() => evaluate(picks)} />}

      {!result && loading && <SkeletonBlock className="h-96" />}

      {/* Horizontal Bracket Canvas */}
      {result && (
        <Panel padded={false} className="overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--border-subtle)] px-3.5 py-2 text-[11px] text-[var(--text-muted)]">
            <div className="flex flex-wrap items-center gap-3">
              <span className="font-medium text-[var(--text-main)]">
                {result.tournament_name} · {result.stage_name}
              </span>
              <span>点击空白处拖拽可横向浏览，点击战队 Logo 即选定胜者</span>
            </div>
            <div className="flex flex-wrap items-center gap-2.5 font-mono">
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-[var(--win)]" /> 真实完赛
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-[var(--accent)]" /> 手动推演
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-[var(--warn)]" /> 模型填充
              </span>
            </div>
          </div>

          <div
            ref={canvasWrapRef}
            onMouseDown={onCanvasMouseDown}
            onMouseMove={onCanvasMouseMove}
            onMouseUp={onCanvasMouseUp}
            onMouseLeave={onCanvasMouseUp}
            className="cursor-grab overflow-x-auto bg-[var(--bg-inset)] p-4 active:cursor-grabbing"
          >
            {renderBracketBoard(false)}
          </div>
        </Panel>
      )}

      {/* Standings + Next Matchup Probs + Saved Scenarios */}
      {result && (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
          <Panel className="lg:col-span-7">
            <SectionHeader
              title="条件蒙特卡洛战绩分布"
              meta={`${result.n_sims?.toLocaleString()} 次 · ${loading ? "重算中…" : "已同步"}`}
              actions={
                result.stage_type === "swiss" && (
                  <select
                    aria-label="排序指标"
                    value={standingsSort}
                    onChange={(e) => setStandingsSort(e.target.value)}
                    className="rounded-sm border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2 py-0.5 text-[11px]"
                  >
                    <option value="p_advance">按晋级率</option>
                    <option value="p_3_0">按 3-0 概率</option>
                    <option value="p_0_3">按 0-3 概率</option>
                    <option value="buchholz">按 Buchholz</option>
                  </select>
                )
              }
            />
            <DataTableWrapper label="条件蒙特卡洛战绩分布表" maxHeightClass="max-h-96">
              <table className="text-left text-xs tabular-nums">
                <thead>
                  <tr className="text-[11px] text-[var(--text-muted)]">
                    <th className="py-1.5 pr-2">战队</th>
                    {result.stage_type === "swiss" ? (
                      <>
                        <th className="py-1.5 px-2">战绩</th>
                        <th className="py-1.5 px-2">BH</th>
                        <th className="py-1.5 px-2">P(晋级)</th>
                        <th className="py-1.5 px-2">3-0</th>
                        <th className="py-1.5 px-2">3-1</th>
                        <th className="py-1.5 px-2">3-2</th>
                        <th className="py-1.5 pl-2">0-3</th>
                      </>
                    ) : (
                      <>
                        <th className="py-1.5 px-2">P(夺冠)</th>
                        <th className="py-1.5 px-2">P(决赛)</th>
                        <th className="py-1.5 pl-2">P(四强)</th>
                      </>
                    )}
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)]">
                  {sortedStandings.map((r: any) => (
                    <tr key={r.team_id} className="hover:bg-[var(--bg-hover)]">
                      <td className="py-1.5 pr-2">
                        <EntityLink
                          entityType="team"
                          entityId={r.team_id}
                          label={r.team_name}
                          logoSize={16}
                          showPreview
                        />
                      </td>
                      {result.stage_type === "swiss" ? (
                        <>
                          <td className="py-1.5 px-2 font-mono">
                            {r.current_wins}-{r.current_losses}
                          </td>
                          <td className="py-1.5 px-2 font-mono text-[var(--text-muted)]">
                            {r.buchholz}
                          </td>
                          <td className="py-1.5 px-2 font-mono font-semibold text-[var(--win)]">
                            {(r.p_advance * 100).toFixed(1)}%
                          </td>
                          <td className="py-1.5 px-2 font-mono">
                            {(r.p_3_0 * 100).toFixed(1)}%
                          </td>
                          <td className="py-1.5 px-2 font-mono">
                            {(r.p_3_1 * 100).toFixed(1)}%
                          </td>
                          <td className="py-1.5 px-2 font-mono">
                            {(r.p_3_2 * 100).toFixed(1)}%
                          </td>
                          <td className="py-1.5 pl-2 font-mono text-[var(--loss)]">
                            {(r.p_0_3 * 100).toFixed(1)}%
                          </td>
                        </>
                      ) : (
                        <>
                          <td className="py-1.5 px-2 font-mono font-semibold text-[var(--warn)]">
                            {(r.p_champion * 100).toFixed(1)}%
                          </td>
                          <td className="py-1.5 px-2 font-mono">
                            {(r.p_top2 * 100).toFixed(1)}%
                          </td>
                          <td className="py-1.5 pl-2 font-mono">
                            {(r.p_advance * 100).toFixed(1)}%
                          </td>
                        </>
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </DataTableWrapper>
          </Panel>

          <div className="space-y-4 lg:col-span-5">
            {result.next_matchup_probs?.length > 0 && (
              <Panel>
                <SectionHeader
                  title={`下轮潜在对阵出现概率 (Round ${result.next_matchup_probs[0].round})`}
                />
                <div className="max-h-52 space-y-1 overflow-y-auto text-xs tabular-nums">
                  {result.next_matchup_probs.map((npRow: any, idx: number) => (
                    <div
                      key={idx}
                      className="flex items-center justify-between border-b border-[var(--border-subtle)] py-1.5 last:border-b-0"
                    >
                      <span className="truncate">
                        {npRow.team_a_name} vs {npRow.team_b_name}
                      </span>
                      <span className="ml-2 shrink-0 font-mono text-[var(--accent)]">
                        {(npRow.prob * 100).toFixed(1)}%
                      </span>
                    </div>
                  ))}
                </div>
              </Panel>
            )}

            <Panel>
              <SectionHeader title="推演方案保存与读取" meta={`${scenarios.length} 份`} />
              <div className="mb-2.5 flex gap-2 text-xs">
                <input
                  type="text"
                  placeholder="方案名称 (如: 黑马爆冷路径)…"
                  value={scenName}
                  onChange={(e) => setScenName(e.target.value)}
                  className="flex-1 rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2.5 py-1.5"
                />
                <Button variant="accent" size="sm" onClick={handleSaveScenario}>
                  <Save className="h-3.5 w-3.5" /> 保存
                </Button>
              </div>
              <div className="max-h-40 space-y-1.5 overflow-y-auto text-xs">
                {scenarios.map((sc) => (
                  <div
                    key={sc.scenario_id}
                    className="flex items-center justify-between rounded-sm bg-[var(--bg-inset)] px-2.5 py-1.5"
                  >
                    <button
                      type="button"
                      onClick={() => {
                        setMode(sc.mode);
                        commitPicks(sc.picks || {});
                      }}
                      className="truncate text-left font-medium hover:text-[var(--accent)]"
                    >
                      {sc.name}{" "}
                      <span className="font-mono text-[10px] text-[var(--text-muted)]">
                        ({Object.keys(sc.picks || {}).length} 场)
                      </span>
                    </button>
                    <button
                      type="button"
                      aria-label="删除推演方案"
                      onClick={() =>
                        api
                          .deleteBracketScenario(sc.scenario_id)
                          .then(() => loadScenarios(eventId, stageId))
                      }
                      className="text-[var(--text-muted)] hover:text-[var(--loss)]"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ))}
                {scenarios.length === 0 && (
                  <div className="text-[11px] text-[var(--text-muted)]">
                    暂无保存的推演方案
                  </div>
                )}
              </div>
            </Panel>
          </div>
        </div>
      )}

      {/* Fullscreen Overview Modal */}
      {overviewOpen && result && (
        <div className="fixed inset-0 z-50 flex flex-col bg-[var(--bg-canvas)] p-4">
          <div className="mb-3 flex items-center justify-between border-b border-[var(--border-subtle)] pb-2.5">
            <div className="text-sm font-semibold">
              {result.tournament_name} · {result.stage_name} — 全局赛程视图
            </div>
            <Button variant="secondary" size="sm" onClick={() => setOverviewOpen(false)}>
              <Minimize2 className="h-3.5 w-3.5" /> 退出全局视图
            </Button>
          </div>
          <div className="flex-1 overflow-auto rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-4">
            {renderBracketBoard(true)}
          </div>
        </div>
      )}
    </div>
  );
}
