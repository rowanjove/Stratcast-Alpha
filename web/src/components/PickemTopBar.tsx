import { useEffect, useMemo, useRef, useState } from "react";
import {
  Check,
  CheckCircle2,
  Download,
  Lock,
  Plus,
  Share2,
  ShieldCheck,
  Sparkles,
  Unlock,
  Wand2,
  X,
  XCircle,
} from "lucide-react";
import { EntityLogo } from "./EntityLogo";
import { Badge, Button } from "./ui/Primitives";

export type PickemSlotKey = "3-0" | "adv" | "0-3";

export interface ScenarioLockChip {
  matchKey: string;
  winnerId: string;
  loserId: string;
  label: string;
}

interface Props {
  dark: boolean;
  stageName: string;
  teams: any[];
  teamById: Record<string, any>;
  rules: {
    slots_30: number;
    slots_adv: number;
    slots_03: number;
    goal_hits: number;
  };
  picks30: string[];
  picksAdv: string[];
  picks03: string[];
  locked30: string[];
  lockedAdv: string[];
  locked03: string[];
  evalRes: any;
  evalLoading: boolean;
  nSims: number;
  onChangeNSims: (n: number) => void;
  scenarioLockChips: ScenarioLockChip[];
  onRemoveScenarioLock: (matchKey: string) => void;
  onClearScenarioLocks: () => void;
  onAssignSlot: (slot: PickemSlotKey, slotIndex: number, teamId: string) => void;
  onRemoveTeam: (teamId: string) => void;
  onToggleSlotLock: (teamId: string, slot: PickemSlotKey) => void;
  onSyncFromBracket: () => void;
  canSyncFromBracket: boolean;
  onAutoFill: () => void;
  onClearAll: () => void;
  onSaveSheet: (name: string, isSubmitted: boolean) => void;
}

interface CircleSpec {
  slot: PickemSlotKey;
  index: number;
  label: string;
  teamId: string | null;
  ringClass: string;
  textClass: string;
  activeRingClass: string;
}

export function PickemTopBar({
  dark,
  stageName,
  teams,
  teamById,
  rules,
  picks30,
  picksAdv,
  picks03,
  locked30,
  lockedAdv,
  locked03,
  evalRes,
  evalLoading,
  nSims,
  onChangeNSims,
  scenarioLockChips,
  onRemoveScenarioLock,
  onClearScenarioLocks,
  onAssignSlot,
  onRemoveTeam,
  onToggleSlotLock,
  onSyncFromBracket,
  canSyncFromBracket,
  onAutoFill,
  onClearAll,
  onSaveSheet,
}: Props) {
  const [editingSlot, setEditingSlot] = useState<{
    slot: PickemSlotKey;
    index: number;
  } | null>(null);
  const [saveOpen, setSaveOpen] = useState(false);
  const [sheetName, setSheetName] = useState("");
  const [copied, setCopied] = useState(false);
  const [statusMsg, setStatusMsg] = useState("");
  const toolbarRef = useRef<HTMLDivElement | null>(null);

  // Roving tabindex fallback for toolbar when native focusgroup is unavailable
  useEffect(() => {
    const bar = toolbarRef.current;
    if (!bar) return;
    if ("focusGroup" in HTMLElement.prototype) return;

    const getItems = () =>
      Array.from(bar.querySelectorAll<HTMLButtonElement>("button:not([disabled])"));
    const items = getItems();
    items.forEach((b, idx) => {
      b.tabIndex = idx === 0 ? 0 : -1;
    });

    const onFocusIn = (e: FocusEvent) => {
      const target = e.target as HTMLButtonElement | null;
      const cur = getItems();
      if (!target || !cur.includes(target)) return;
      cur.forEach((b) => {
        b.tabIndex = b === target ? 0 : -1;
      });
    };

    const onKeyDown = (e: KeyboardEvent) => {
      const cur = getItems();
      if (!cur.length) return;
      const activeIdx = cur.indexOf(document.activeElement as HTMLButtonElement);
      if (activeIdx === -1) return;
      const rtl = getComputedStyle(bar).direction === "rtl";
      let nextIdx = -1;
      if (e.key === "ArrowRight") {
        nextIdx = (activeIdx + (rtl ? -1 : 1) + cur.length) % cur.length;
      } else if (e.key === "ArrowLeft") {
        nextIdx = (activeIdx + (rtl ? 1 : -1) + cur.length) % cur.length;
      } else if (e.key === "Home") {
        nextIdx = 0;
      } else if (e.key === "End") {
        nextIdx = cur.length - 1;
      }
      if (nextIdx >= 0) {
        e.preventDefault();
        cur.forEach((b, i) => {
          b.tabIndex = i === nextIdx ? 0 : -1;
        });
        cur[nextIdx]?.focus();
      }
    };

    bar.addEventListener("focusin", onFocusIn);
    bar.addEventListener("keydown", onKeyDown);
    return () => {
      bar.removeEventListener("focusin", onFocusIn);
      bar.removeEventListener("keydown", onKeyDown);
    };
  }, [canSyncFromBracket, saveOpen]);

  const totalSlots = rules.slots_30 + rules.slots_adv + rules.slots_03;
  const filledCount = picks30.length + picksAdv.length + picks03.length;

  const circles: CircleSpec[] = useMemo(() => {
    const out: CircleSpec[] = [];
    for (let i = 0; i < rules.slots_30; i++) {
      out.push({
        slot: "3-0",
        index: i,
        label: "3-0",
        teamId: picks30[i] ?? null,
        ringClass: "border-emerald-500 dark:border-emerald-400",
        textClass: "text-emerald-600 dark:text-emerald-400",
        activeRingClass: "ring-2 ring-emerald-400/70 ring-offset-2 ring-offset-[var(--bg-panel)]",
      });
    }
    for (let i = 0; i < rules.slots_adv; i++) {
      out.push({
        slot: "adv",
        index: i,
        label: "3-X",
        teamId: picksAdv[i] ?? null,
        ringClass: "border-blue-500 dark:border-blue-400",
        textClass: "text-blue-600 dark:text-blue-400",
        activeRingClass: "ring-2 ring-blue-400/70 ring-offset-2 ring-offset-[var(--bg-panel)]",
      });
    }
    for (let i = 0; i < rules.slots_03; i++) {
      out.push({
        slot: "0-3",
        index: i,
        label: "0-3",
        teamId: picks03[i] ?? null,
        ringClass: "border-rose-500 dark:border-rose-400",
        textClass: "text-rose-600 dark:text-rose-400",
        activeRingClass: "ring-2 ring-rose-400/70 ring-offset-2 ring-offset-[var(--bg-panel)]",
      });
    }
    return out;
  }, [rules, picks30, picksAdv, picks03]);

  const slotOfTeam = (tid: string): PickemSlotKey | null => {
    if (picks30.includes(tid)) return "3-0";
    if (picksAdv.includes(tid)) return "adv";
    if (picks03.includes(tid)) return "0-3";
    return null;
  };

  const isTeamSlotLocked = (tid: string, slot: PickemSlotKey) => {
    if (slot === "3-0") return locked30.includes(tid);
    if (slot === "adv") return lockedAdv.includes(tid);
    return locked03.includes(tid);
  };

  const perSlotMap = useMemo(() => {
    const map: Record<string, any> = {};
    for (const s of evalRes?.per_slot_analysis || []) {
      const k = `${s.slot === "advance" ? "adv" : s.slot}:${s.team_id}`;
      map[k] = s;
    }
    return map;
  }, [evalRes]);

  const pickerTeams = useMemo(() => {
    if (!editingSlot) return [];
    const metric =
      editingSlot.slot === "3-0"
        ? "p_3_0"
        : editingSlot.slot === "0-3"
        ? "p_0_3"
        : "p_advance_31_32";
    return [...teams].sort((a, b) => Number(b[metric] ?? 0) - Number(a[metric] ?? 0));
  }, [teams, editingSlot]);

  const editingTeamId = useMemo(() => {
    if (!editingSlot) return null;
    if (editingSlot.slot === "3-0") return picks30[editingSlot.index] ?? null;
    if (editingSlot.slot === "adv") return picksAdv[editingSlot.index] ?? null;
    return picks03[editingSlot.index] ?? null;
  }, [editingSlot, picks30, picksAdv, picks03]);

  const advanceToNextEmpty = (
    assignedSlot: PickemSlotKey,
    assignedIdx: number,
    assignedTid: string
  ) => {
    // Compute what the 3 arrays will look like right after assignment
    const next30 = picks30.filter((x) => x !== assignedTid);
    const nextAdv = picksAdv.filter((x) => x !== assignedTid);
    const next03 = picks03.filter((x) => x !== assignedTid);

    const place = (arr: string[], idx: number, cap: number, tid: string) => {
      const copy = [...arr];
      if (idx < copy.length) copy[idx] = tid;
      else if (copy.length < cap) copy.push(tid);
      return copy;
    };

    const f30 =
      assignedSlot === "3-0" ? place(next30, assignedIdx, rules.slots_30, assignedTid) : next30;
    const fAdv =
      assignedSlot === "adv" ? place(nextAdv, assignedIdx, rules.slots_adv, assignedTid) : nextAdv;
    const f03 =
      assignedSlot === "0-3" ? place(next03, assignedIdx, rules.slots_03, assignedTid) : next03;

    const order: { slot: PickemSlotKey; idx: number; filled: boolean }[] = [
      ...Array.from({ length: rules.slots_30 }, (_, i) => ({
        slot: "3-0" as const,
        idx: i,
        filled: Boolean(f30[i]),
      })),
      ...Array.from({ length: rules.slots_adv }, (_, i) => ({
        slot: "adv" as const,
        idx: i,
        filled: Boolean(fAdv[i]),
      })),
      ...Array.from({ length: rules.slots_03 }, (_, i) => ({
        slot: "0-3" as const,
        idx: i,
        filled: Boolean(f03[i]),
      })),
    ];

    const curPos = order.findIndex((o) => o.slot === assignedSlot && o.idx === assignedIdx);
    const nextEmpty =
      order.slice(curPos + 1).find((o) => !o.filled) ||
      order.slice(0, curPos).find((o) => !o.filled);

    if (nextEmpty) {
      setEditingSlot({ slot: nextEmpty.slot, index: nextEmpty.idx });
    } else {
      setEditingSlot(null);
    }
  };

  const handleCopyShare = async () => {
    const names = (arr: string[]) =>
      arr.map((id) => teamById[id]?.team_name || id).join(", ") || "—";
    const passText =
      evalRes?.is_complete && typeof evalRes.pass_rate === "number"
        ? `~${(evalRes.pass_rate * 100).toFixed(1)}%`
        : `${filledCount}/${totalSlots}`;
    const lockLine =
      scenarioLockChips.length > 0
        ? `\n锁定情景: ${scenarioLockChips.map((c) => c.label).join(" | ")}`
        : "";
    const text = `[Stratcast Pick'Em] ${stageName} (${passText})\n3-0: ${names(
      picks30
    )}\n3-X: ${names(picksAdv)}\n0-3: ${names(picks03)}${lockLine}`;
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setStatusMsg("已复制 Pick'Em 作业到剪贴板");
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setStatusMsg("剪贴板复制失败，请手动保存作业");
    }
  };

  const passRate =
    evalRes?.is_complete && typeof evalRes.pass_rate === "number"
      ? evalRes.pass_rate
      : null;
  const barPct =
    passRate !== null
      ? Math.max(3, Math.min(100, passRate * 100))
      : Math.round((filledCount / Math.max(1, totalSlots)) * 100);

  const passColorClass =
    passRate === null
      ? "text-[var(--text-main)]"
      : passRate >= 0.5
      ? "text-emerald-500 dark:text-emerald-400"
      : passRate >= 0.2
      ? "text-sky-500 dark:text-sky-400"
      : "text-rose-500 dark:text-rose-400";

  return (
    <section
      aria-label="Pick'Em 作业面板"
      className={`rounded-xl border p-4 shadow-panel transition-colors ${
        dark
          ? "border-slate-700/80 bg-[#121926]"
          : "border-[var(--border-strong)] bg-[var(--bg-panel)]"
      }`}
    >
      {/* Top Status & Action Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-baseline gap-2">
            <span className="text-sm font-bold tracking-tight text-[var(--text-main)]">
              Pick&apos;Em:
            </span>
            <span
              className={`font-mono text-lg font-extrabold tabular-nums ${passColorClass}`}
            >
              {evalLoading && filledCount > 0 && passRate === null
                ? "计算中…"
                : passRate !== null
                ? `~${(passRate * 100).toFixed(1)}%`
                : `${filledCount}/${totalSlots}`}
            </span>
            {evalRes?.is_complete && typeof evalRes.expected_hits === "number" && (
              <span className="font-mono text-[11px] text-[var(--text-muted)] tabular-nums">
                期望 {evalRes.expected_hits.toFixed(2)}/{totalSlots}
                {evalLoading ? " · 更新中…" : ""}
              </span>
            )}
          </div>

          {/* Slim gauge bar (like majors.im progress bar) */}
          <div
            className="hidden h-2 w-24 overflow-hidden rounded-full bg-[var(--bg-inset)] sm:block dark:bg-slate-800"
            aria-hidden="true"
          >
            <div
              className={`h-full rounded-full transition-[width] duration-200 ${
                evalLoading
                  ? "bg-sky-400/75"
                  : passRate !== null && passRate < 0.2
                  ? "bg-rose-500"
                  : passRate !== null && passRate >= 0.5
                  ? "bg-emerald-500"
                  : "bg-blue-500"
              }`}
              style={{ width: `${barPct}%` }}
            />
          </div>

          {scenarioLockChips.length > 0 && (
            <Badge tone="warn">
              <Lock className="h-2.5 w-2.5" aria-hidden="true" />
              情景锁定 {scenarioLockChips.length} 场
            </Badge>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            aria-label="模拟采样次数"
            value={nSims}
            onChange={(e) => onChangeNSims(Number(e.target.value))}
            className="min-h-[30px] rounded-md border border-[var(--border-strong)] bg-[var(--bg-inset)] px-2 py-1 font-mono text-xs text-[var(--text-main)]"
          >
            <option value={20000}>20k 次</option>
            <option value={40000}>40k 次</option>
            <option value={80000}>80k 次</option>
          </select>

          <div
            ref={toolbarRef}
            role="toolbar"
            aria-label="Pick'Em 快捷操作"
            {...({ focusgroup: "toolbar wrap" } as Record<string, string>)}
            className="flex flex-wrap items-center gap-1.5"
          >
            <div role="group" aria-label="自动填充" className="flex items-center gap-1.5">
              <Button
                type="button"
                variant="secondary"
                size="sm"
                className="min-h-[30px]"
                disabled={!canSyncFromBracket}
                onClick={() => {
                  onSyncFromBracket();
                  setEditingSlot(null);
                  setStatusMsg("已按下方瑞士轮推演结果同步 10 个 Pick'Em 槽位");
                }}
                title="将下方瑞士轮沙盘推演出的 3-0 / 3-X / 0-3 队伍一键填入上方圆槽"
              >
                <Wand2 className="h-3.5 w-3.5" aria-hidden="true" />
                套用沙盘
              </Button>
              <Button
                type="button"
                variant="accent"
                size="sm"
                className="min-h-[30px]"
                onClick={() => {
                  onAutoFill();
                  setEditingSlot(null);
                  setStatusMsg("正在生成模型最优 Pick'Em 推荐方案");
                }}
                title="运行联合优化器自动填入最高过关率方案（保留已锁定槽位）"
              >
                <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
                模型推荐
              </Button>
            </div>

            <span
              role="separator"
              aria-orientation="vertical"
              className="mx-0.5 hidden h-5 w-px bg-[var(--border-subtle)] sm:inline-block"
            />

            <div role="group" aria-label="保存与清除" className="flex items-center gap-1.5">
              <Button
                type="button"
                variant="secondary"
                size="sm"
                className="min-h-[30px]"
                onClick={() => {
                  onClearAll();
                  setEditingSlot(null);
                  setStatusMsg("已清除全部 Pick'Em 槽位");
                }}
              >
                <X className="h-3.5 w-3.5" aria-hidden="true" />
                清除
              </Button>
              <Button
                type="button"
                variant="secondary"
                size="sm"
                className="min-h-[30px]"
                aria-expanded={saveOpen}
                onClick={() => setSaveOpen((v) => !v)}
              >
                <Download className="h-3.5 w-3.5" aria-hidden="true" />
                保存
              </Button>
              <Button
                type="button"
                variant="secondary"
                size="sm"
                className="min-h-[30px]"
                aria-label="复制 Pick'Em 文本分享"
                title="复制 Pick'Em 文本分享"
                onClick={handleCopyShare}
              >
                {copied ? (
                  <Check className="h-3.5 w-3.5 text-[var(--win)]" aria-hidden="true" />
                ) : (
                  <Share2 className="h-3.5 w-3.5" aria-hidden="true" />
                )}
                {copied ? "已复制" : "分享"}
              </Button>
            </div>
          </div>
        </div>
      </div>

      {/* 10 Circular Pick'Em Slots (majors.im style) */}
      <div
        role="group"
        aria-label="10 个 Pick'Em 作业槽位"
        className="mt-4 flex flex-wrap items-start justify-center gap-x-3 gap-y-3 sm:gap-x-4"
      >
        {circles.map((c) => {
          const tinfo = c.teamId ? teamById[c.teamId] : null;
          const isSelected =
            editingSlot?.slot === c.slot && editingSlot?.index === c.index;
          const slotStat = c.teamId ? perSlotMap[`${c.slot}:${c.teamId}`] : null;
          const isLocked = c.teamId ? isTeamSlotLocked(c.teamId, c.slot) : false;

          return (
            <div
              key={`${c.slot}-${c.index}`}
              className="group relative flex w-[62px] flex-col items-center"
            >
              <button
                type="button"
                aria-pressed={isSelected}
                aria-label={
                  tinfo
                    ? `${c.label} 槽位 #${c.index + 1}：${tinfo.team_name}，点击更换`
                    : `${c.label} 槽位 #${c.index + 1}：空，点击选择战队`
                }
                onClick={() =>
                  setEditingSlot((cur) =>
                    cur?.slot === c.slot && cur?.index === c.index
                      ? null
                      : { slot: c.slot, index: c.index }
                  )
                }
                className={`relative flex h-14 w-14 items-center justify-center rounded-full border-[2.5px] transition-transform hover:scale-105 ${
                  c.ringClass
                } ${isSelected ? c.activeRingClass : ""} ${
                  dark ? "bg-[#0c111b]" : "bg-[var(--bg-inset)]"
                }`}
              >
                {c.teamId ? (
                  <EntityLogo
                    entityType="team"
                    entityId={c.teamId}
                    label={tinfo?.team_name}
                    size={40}
                  />
                ) : (
                  <Plus
                    className="h-4 w-4 text-[var(--text-muted)] opacity-60"
                    aria-hidden="true"
                  />
                )}

                {/* Live status or lock badge */}
                {slotStat?.live_status === "hit" && (
                  <span
                    className="absolute -bottom-0.5 -right-0.5 rounded-full bg-[var(--bg-panel)] p-0.5 text-emerald-500"
                    title="已确认命中"
                  >
                    <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                  </span>
                )}
                {slotStat?.live_status === "missed" && (
                  <span
                    className="absolute -bottom-0.5 -right-0.5 rounded-full bg-[var(--bg-panel)] p-0.5 text-rose-500"
                    title="已确定未中"
                  >
                    <XCircle className="h-3.5 w-3.5" aria-hidden="true" />
                  </span>
                )}
                {isLocked && !slotStat?.live_status && (
                  <span
                    className="absolute -bottom-0.5 -left-0.5 rounded-full bg-amber-500/90 p-0.5 text-slate-950"
                    title="已锁定槽位（模型推荐时保留）"
                  >
                    <Lock className="h-2.5 w-2.5" aria-hidden="true" />
                  </span>
                )}
              </button>

              {/* Quick remove button on filled slot */}
              {c.teamId && (
                <button
                  type="button"
                  aria-label={`移出 ${tinfo?.team_name || c.teamId}`}
                  title={`移出 ${tinfo?.team_name || c.teamId}`}
                  onClick={(e) => {
                    e.stopPropagation();
                    onRemoveTeam(c.teamId!);
                  }}
                  className="absolute -right-0.5 -top-0.5 flex h-5 w-5 items-center justify-center rounded-full border border-[var(--border-strong)] bg-[var(--bg-panel)] text-[var(--text-muted)] opacity-0 shadow-sm transition-opacity hover:border-rose-500 hover:text-rose-500 focus-visible:opacity-100 group-hover:opacity-100"
                >
                  <X className="h-3 w-3" aria-hidden="true" />
                </button>
              )}

              <span
                className={`mt-1 font-mono text-[11px] font-bold leading-none ${c.textClass}`}
              >
                {c.label}
              </span>
              <span
                className="mt-0.5 max-w-full truncate font-mono text-[10px] leading-tight text-[var(--text-muted)] tabular-nums"
                title={
                  tinfo
                    ? `${tinfo.team_name}${
                        slotStat ? ` · 命中率 ${(slotStat.p_hit * 100).toFixed(1)}%` : ""
                      }`
                    : "点击选队"
                }
              >
                {tinfo
                  ? slotStat
                    ? `${(slotStat.p_hit * 100).toFixed(0)}%`
                    : tinfo.team_name
                  : "—"}
              </span>
            </div>
          );
        })}
      </div>

      {/* Inline Click-First Quick Team Picker Tray */}
      {editingSlot && (
        <div
          className={`mt-3.5 rounded-lg border p-3 ${
            dark
              ? "border-slate-700/80 bg-[#0d131f]"
              : "border-[var(--border-subtle)] bg-[var(--bg-inset)]"
          }`}
        >
          <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex items-center gap-2 font-semibold text-[var(--text-main)]">
              <span>
                点选战队填入{" "}
                <span
                  className={
                    editingSlot.slot === "3-0"
                      ? "text-emerald-500"
                      : editingSlot.slot === "0-3"
                      ? "text-rose-500"
                      : "text-blue-500"
                  }
                >
                  {editingSlot.slot === "adv" ? "3-X 晋级" : editingSlot.slot} #
                  {editingSlot.index + 1}
                </span>
              </span>
              <span className="text-[11px] font-normal text-[var(--text-muted)]">
                （按该槽位概率降序，点选后自动跳至下一空位）
              </span>
            </div>
            <div className="flex items-center gap-1.5">
              {editingTeamId && (
                <>
                  <Button
                    type="button"
                    variant="secondary"
                    size="xs"
                    onClick={() => onToggleSlotLock(editingTeamId, editingSlot.slot)}
                  >
                    {isTeamSlotLocked(editingTeamId, editingSlot.slot) ? (
                      <>
                        <Unlock className="h-3 w-3" aria-hidden="true" /> 解锁槽位
                      </>
                    ) : (
                      <>
                        <Lock className="h-3 w-3" aria-hidden="true" /> 锁定槽位
                      </>
                    )}
                  </Button>
                  <Button
                    type="button"
                    variant="danger"
                    size="xs"
                    onClick={() => {
                      onRemoveTeam(editingTeamId);
                    }}
                  >
                    移出
                  </Button>
                </>
              )}
              <Button
                type="button"
                variant="ghost"
                size="xs"
                onClick={() => setEditingSlot(null)}
              >
                收起
              </Button>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-4 md:grid-cols-8">
            {pickerTeams.map((t) => {
              const curSlot = slotOfTeam(t.team_id);
              const isCurrent = editingTeamId === t.team_id;
              const probVal =
                editingSlot.slot === "3-0"
                  ? t.p_3_0
                  : editingSlot.slot === "0-3"
                  ? t.p_0_3
                  : t.p_advance_31_32;

              return (
                <button
                  key={t.team_id}
                  type="button"
                  aria-pressed={isCurrent}
                  onClick={() => {
                    onAssignSlot(editingSlot.slot, editingSlot.index, t.team_id);
                    advanceToNextEmpty(editingSlot.slot, editingSlot.index, t.team_id);
                  }}
                  className={`flex min-h-[44px] items-center gap-2 rounded-md border px-2 py-1.5 text-left text-xs transition-colors ${
                    isCurrent
                      ? "border-[var(--accent)] bg-[var(--accent-soft)]"
                      : curSlot
                      ? "border-[var(--border-subtle)] bg-[var(--bg-panel)] opacity-75 hover:border-[var(--border-strong)] hover:opacity-100"
                      : "border-[var(--border-subtle)] bg-[var(--bg-panel)] hover:border-[var(--accent)]"
                  }`}
                >
                  <EntityLogo
                    entityType="team"
                    entityId={t.team_id}
                    label={t.team_name}
                    size={22}
                  />
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-[11px] font-semibold text-[var(--text-main)]">
                      {t.team_name}
                    </div>
                    <div className="flex items-center justify-between gap-1 font-mono text-[10px] tabular-nums">
                      <span className="text-[var(--text-muted)]">
                        {(Number(probVal ?? 0) * 100).toFixed(0)}%
                      </span>
                      {curSlot && (
                        <span
                          className={`font-semibold ${
                            curSlot === "3-0"
                              ? "text-emerald-500"
                              : curSlot === "0-3"
                              ? "text-rose-500"
                              : "text-blue-500"
                          }`}
                        >
                          {curSlot === "adv" ? "3-X" : curSlot}
                        </span>
                      )}
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Inline Save Bar */}
      {saveOpen && (
        <div
          className={`mt-3 flex flex-wrap items-center gap-2 rounded-lg border px-3 py-2 text-xs ${
            dark
              ? "border-slate-700/80 bg-[#0d131f]"
              : "border-[var(--border-subtle)] bg-[var(--bg-inset)]"
          }`}
        >
          <label htmlFor="pickem-sheet-name" className="font-medium text-[var(--text-secondary)]">
            作业名称
          </label>
          <input
            id="pickem-sheet-name"
            type="text"
            placeholder={`${stageName} 方案…`}
            value={sheetName}
            onChange={(e) => setSheetName(e.target.value)}
            className="min-h-[30px] flex-1 rounded-md border border-[var(--border-strong)] bg-[var(--bg-panel)] px-2.5 py-1 text-xs"
          />
          <Button
            type="button"
            variant="secondary"
            size="sm"
            onClick={() => {
              onSaveSheet(sheetName, false);
              setSheetName("");
              setSaveOpen(false);
              setStatusMsg("已保存 Pick'Em 草稿");
            }}
          >
            存草稿
          </Button>
          <Button
            type="button"
            variant="primary"
            size="sm"
            onClick={() => {
              onSaveSheet(sheetName, true);
              setSheetName("");
              setSaveOpen(false);
              setStatusMsg("已锁定赛前正式快照");
            }}
          >
            <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
            锁定快照
          </Button>
          <Button
            type="button"
            variant="ghost"
            size="xs"
            onClick={() => setSaveOpen(false)}
          >
            取消
          </Button>
        </div>
      )}

      {/* Footer Guidance & Active Scenario Locks */}
      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border-subtle)]/70 pt-2.5 text-[11px] text-[var(--text-muted)]">
        <p className="text-center sm:text-left">
          点击圆形槽位即可快捷选队；在下方赛程中点击战队推演胜者，
          <strong className="font-medium text-[var(--text-secondary)]">
            再次点击已选中的胜者即可锁定该比赛结果，并按这个情景重新计算 Pick&apos;Em 存活率。
          </strong>
        </p>

        {scenarioLockChips.length > 0 && (
          <div className="flex flex-wrap items-center gap-1.5">
            {scenarioLockChips.map((chip) => (
              <button
                key={chip.matchKey}
                type="button"
                onClick={() => onRemoveScenarioLock(chip.matchKey)}
                title="点击解除该场情景锁定"
                className="inline-flex min-h-[24px] items-center gap-1 rounded-full border border-amber-500/50 bg-amber-500/12 px-2 py-0.5 font-mono text-[10px] text-amber-600 transition-colors hover:bg-amber-500/20 dark:text-amber-300"
              >
                <Lock className="h-2.5 w-2.5" aria-hidden="true" />
                {chip.label}
                <X className="h-2.5 w-2.5" aria-hidden="true" />
              </button>
            ))}
            <button
              type="button"
              onClick={onClearScenarioLocks}
              className="text-[10px] text-[var(--text-muted)] underline hover:text-[var(--text-main)]"
            >
              全部解锁
            </button>
          </div>
        )}
      </div>

      {/* Persistent polite live region outside toolbar */}
      <p role="status" className="sr-only">
        {statusMsg}
      </p>
    </section>
  );
}
