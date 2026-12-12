import { useEffect, useMemo, useRef, useState } from "react";
import {
  Award,
  CalendarClock,
  Command,
  Database,
  Layers,
  Radio,
  RefreshCw,
  Search,
  Star,
  Swords,
  X,
} from "lucide-react";
import { api } from "../api/client";
import { useLiveData } from "../context/LiveDataContext";
import { NavRoute, useNav } from "../context/NavigationContext";
import { EntityLogo } from "./EntityLogo";

interface ActionItem {
  kind: "action";
  id: string;
  label: string;
  hint: string;
  icon: any;
  run: () => void;
}

interface EntityItem {
  kind: "entity";
  groupLabel: string;
  entityType: string;
  entityId: string;
  title: string;
  subtitle?: string;
  route: NavRoute;
}

type PaletteItem = ActionItem | EntityItem;

const GROUP_MAP: { key: string; label: string; toRoute: (it: any) => NavRoute }[] = [
  { key: "teams", label: "战队", toRoute: (it) => ({ tab: "database", subTab: "teams", entityId: it.entity_id }) },
  { key: "players", label: "选手", toRoute: (it) => ({ tab: "database", subTab: "players", entityId: it.entity_id }) },
  { key: "maps", label: "地图", toRoute: (it) => ({ tab: "database", subTab: "maps", entityId: it.entity_id }) },
  { key: "events", label: "赛事", toRoute: (it) => ({ tab: "events", entityId: it.entity_id }) },
  { key: "matches", label: "对局", toRoute: (it) => ({ tab: "database", subTab: "matches", entityId: it.entity_id }) },
  { key: "pickem", label: "Pick'Em 作业", toRoute: () => ({ tab: "pickem" }) },
  { key: "custom_tournaments", label: "自定义赛事", toRoute: (it) => ({ tab: "sandbox", entityId: it.entity_id }) },
];

export function CommandPalette() {
  const { commandPaletteOpen, setCommandPaletteOpen, navigateTo } = useNav();
  const { triggerSync } = useLiveData();
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const pressedOutsideRef = useRef(false);

  const [query, setQuery] = useState("");
  const [results, setResults] = useState<Record<string, any[]>>({});
  const [loading, setLoading] = useState(false);
  const [activeIdx, setActiveIdx] = useState(0);

  // Global Ctrl+K / Cmd+K shortcut
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setCommandPaletteOpen((o) => !o);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [setCommandPaletteOpen]);

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (commandPaletteOpen && !dlg.open) {
      dlg.showModal();
      setActiveIdx(0);
      setTimeout(() => inputRef.current?.focus(), 20);
    } else if (!commandPaletteOpen && dlg.open) {
      dlg.close();
    }
  }, [commandPaletteOpen]);

  useEffect(() => {
    if (!commandPaletteOpen) return;
    const q = query.trim();
    if (!q) {
      setResults({});
      setLoading(false);
      return;
    }
    setLoading(true);
    const t = window.setTimeout(() => {
      api
        .search(q, 28)
        .then((res) => {
          setResults(res.data?.groups || {});
          setActiveIdx(0);
        })
        .catch(() => {})
        .finally(() => setLoading(false));
    }, 140);
    return () => window.clearTimeout(t);
  }, [query, commandPaletteOpen]);

  const quickActions: ActionItem[] = useMemo(
    () => [
      {
        kind: "action",
        id: "act_predict",
        label: "开始单场预测",
        hint: "选两支战队即刻推演胜率与地图对抗",
        icon: Swords,
        run: () => navigateTo({ tab: "predict", subTab: "match" }),
      },
      {
        kind: "action",
        id: "act_sandbox",
        label: "创建自定义赛事",
        hint: "6 步向导快速搭建瑞士轮/淘汰赛沙盒",
        icon: Layers,
        run: () => navigateTo({ tab: "sandbox" }),
      },
      {
        kind: "action",
        id: "act_pickem",
        label: "打开 Major Pick'Em",
        hint: "摆放作业、评估通过率与查看替换建议",
        icon: Award,
        run: () => navigateTo({ tab: "pickem" }),
      },
      {
        kind: "action",
        id: "act_sync_live",
        label: "立即刷新实时比赛",
        hint: "增量同步进行中赛事比分与最新赛果",
        icon: Radio,
        run: () => {
          triggerSync("live");
          navigateTo({ tab: "events", subTab: "live" });
        },
      },
      {
        kind: "action",
        id: "act_sync_all",
        label: "更新全部竞技数据",
        hint: "前往数据中心同步赛事、阵容、VRS 与地图",
        icon: RefreshCw,
        run: () => navigateTo({ tab: "data_center" }),
      },
      {
        kind: "action",
        id: "act_followed",
        label: "查看关注赛事与赛程",
        hint: "按关注状态筛选今日/本周职业比赛",
        icon: Star,
        run: () => navigateTo({ tab: "events", subTab: "live", payload: { followedOnly: true } }),
      },
    ],
    [navigateTo, triggerSync]
  );

  const flatItems: PaletteItem[] = useMemo(() => {
    const q = query.trim().toLowerCase();
    const matchedActions = q
      ? quickActions.filter(
          (a) => a.label.toLowerCase().includes(q) || a.hint.toLowerCase().includes(q)
        )
      : quickActions;
    const entityItems: EntityItem[] = [];
    for (const grp of GROUP_MAP) {
      const arr = results[grp.key] || [];
      for (const it of arr) {
        entityItems.push({
          kind: "entity",
          groupLabel: grp.label,
          entityType: it.entity_type,
          entityId: it.entity_id,
          title: it.title,
          subtitle: it.subtitle,
          route: grp.toRoute(it),
        });
      }
    }
    return [...entityItems, ...matchedActions];
  }, [query, quickActions, results]);

  const executeItem = (item: PaletteItem) => {
    setCommandPaletteOpen(false);
    setQuery("");
    if (item.kind === "action") {
      item.run();
    } else {
      navigateTo(item.route);
    }
  };

  const onKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (flatItems.length === 0) return;
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setActiveIdx((i) => (i + 1) % flatItems.length);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setActiveIdx((i) => (i - 1 + flatItems.length) % flatItems.length);
    } else if (e.key === "Enter") {
      e.preventDefault();
      const target = flatItems[activeIdx];
      if (target) executeItem(target);
    }
  };

  const isOutside = (e: React.PointerEvent<HTMLDialogElement>) => {
    const dlg = dialogRef.current;
    if (!dlg) return false;
    const r = dlg.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  };

  if (!commandPaletteOpen) return null;

  return (
    <dialog
      ref={dialogRef}
      aria-label="全局搜索与快捷命令面板"
      {...({ closedby: "any" } as any)}
      onCancel={(e) => {
        e.preventDefault();
        setCommandPaletteOpen(false);
      }}
      onPointerDown={(e) => {
        pressedOutsideRef.current = isOutside(e);
      }}
      onPointerUp={(e) => {
        if (pressedOutsideRef.current && isOutside(e)) setCommandPaletteOpen(false);
        pressedOutsideRef.current = false;
      }}
      className="motion-fade-in m-auto mt-[10vh] w-full max-w-xl rounded-lg border border-[var(--border-strong)] bg-[var(--bg-elevated)] p-0 text-[var(--text-main)] shadow-elevated"
    >
      <div className="flex items-center gap-2 border-b border-[var(--border-subtle)] px-3.5 py-2.5">
        <Search className="h-4 w-4 shrink-0 text-[var(--accent)]" />
        <input
          ref={inputRef}
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={onKeyDown}
          placeholder="搜索战队、选手、地图、赛事、作业，或输入命令…"
          className="w-full bg-transparent text-sm text-[var(--text-main)] placeholder-[var(--text-muted)] focus:outline-none"
        />
        {query && (
          <button
            type="button"
            aria-label="清空输入"
            onClick={() => setQuery("")}
            className="rounded p-1 text-[var(--text-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-main)]"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        )}
        <kbd className="rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-muted)]">
          ESC
        </kbd>
      </div>

      <div className="max-h-[60vh] overflow-y-auto p-2">
        {loading && query.trim() && (
          <div className="px-3 py-2 text-xs text-[var(--text-muted)]">正在检索本地索引…</div>
        )}

        {flatItems.length === 0 ? (
          <div className="px-3 py-8 text-center text-xs text-[var(--text-muted)]">
            未找到与 “{query}” 匹配的实体或命令
          </div>
        ) : (
          <div className="space-y-1">
            {flatItems.map((item, idx) => {
              const active = idx === activeIdx;
              if (item.kind === "action") {
                const Icon = item.icon;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onMouseEnter={() => setActiveIdx(idx)}
                    onClick={() => executeItem(item)}
                    className={`flex w-full items-center justify-between gap-2 rounded-md px-2.5 py-2 text-left transition-colors ${
                      active
                        ? "bg-[var(--accent-soft)] text-[var(--text-main)]"
                        : "hover:bg-[var(--bg-hover)]"
                    }`}
                  >
                    <div className="flex min-w-0 items-center gap-2.5">
                      <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] text-[var(--accent)]">
                        <Icon className="h-3.5 w-3.5" />
                      </span>
                      <div className="min-w-0">
                        <div className="truncate text-xs font-medium">{item.label}</div>
                        <div className="truncate text-[11px] text-[var(--text-muted)]">{item.hint}</div>
                      </div>
                    </div>
                    <span className="shrink-0 rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-muted)]">
                      命令
                    </span>
                  </button>
                );
              }
              return (
                <button
                  key={`${item.entityType}:${item.entityId}`}
                  type="button"
                  onMouseEnter={() => setActiveIdx(idx)}
                  onClick={() => executeItem(item)}
                  className={`flex w-full items-center justify-between gap-2 rounded-md px-2.5 py-1.5 text-left transition-colors ${
                    active
                      ? "bg-[var(--accent-soft)] text-[var(--text-main)]"
                      : "hover:bg-[var(--bg-hover)]"
                  }`}
                >
                  <div className="flex min-w-0 items-center gap-2.5">
                    {["team", "player", "event", "map"].includes(item.entityType) ? (
                      <EntityLogo
                        entityType={item.entityType === "map" ? "map_cover" : (item.entityType as any)}
                        entityId={item.entityId}
                        label={item.title}
                        size={24}
                      />
                    ) : (
                      <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded bg-[var(--bg-inset)] text-[var(--text-muted)]">
                        {item.entityType === "pickem" ? (
                          <Award className="h-3.5 w-3.5 text-[var(--accent)]" />
                        ) : item.entityType === "custom_tournament" ? (
                          <Layers className="h-3.5 w-3.5 text-[var(--ct)]" />
                        ) : (
                          <CalendarClock className="h-3.5 w-3.5" />
                        )}
                      </span>
                    )}
                    <div className="min-w-0">
                      <div className="truncate text-xs font-medium">{item.title}</div>
                      {item.subtitle && (
                        <div className="truncate text-[11px] text-[var(--text-muted)]">
                          {item.subtitle}
                        </div>
                      )}
                    </div>
                  </div>
                  <span className="shrink-0 rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-1.5 py-0.5 text-[10px] text-[var(--text-muted)]">
                    {item.groupLabel}
                  </span>
                </button>
              );
            })}
          </div>
        )}
      </div>

      <div className="flex items-center justify-between border-t border-[var(--border-subtle)] bg-[var(--bg-inset)] px-3.5 py-1.5 text-[11px] text-[var(--text-muted)]">
        <span className="inline-flex items-center gap-1.5">
          <Command className="h-3 w-3" /> ↑↓ 选择 · Enter 打开 · Esc 关闭
        </span>
        <span className="inline-flex items-center gap-1">
          <Database className="h-3 w-3" /> 本地 SQLite FTS5 即时索引
        </span>
      </div>
    </dialog>
  );
}
