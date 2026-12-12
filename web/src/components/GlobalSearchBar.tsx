import { useEffect, useMemo, useRef, useState } from "react";
import { Search, X } from "lucide-react";
import { api } from "../api/client";
import { TabId, useNav } from "../context/NavigationContext";
import { EntityLogo } from "./EntityLogo";

const GROUP_META: { key: string; label: string; tab: TabId }[] = [
  { key: "teams", label: "战队", tab: "teams" },
  { key: "players", label: "选手", tab: "players" },
  { key: "maps", label: "地图", tab: "maps" },
  { key: "events", label: "赛事", tab: "events_history" },
  { key: "matches", label: "对局", tab: "matches" },
];

export function GlobalSearchBar() {
  const { navigateTo } = useNav();
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState(false);
  const [results, setResults] = useState<Record<string, any[]>>({});
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(false);
  const [activeIdx, setActiveIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const boxRef = useRef<HTMLDivElement>(null);

  const flatItems = useMemo(() => {
    const arr: { tab: TabId; item: any }[] = [];
    for (const grp of GROUP_META) {
      const list = results[grp.key] || [];
      for (const item of list) {
        arr.push({ tab: grp.tab, item });
      }
    }
    return arr;
  }, [results]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        inputRef.current?.focus();
        inputRef.current?.select();
        if (query.trim()) setOpen(true);
      } else if (e.key === "Escape") {
        setOpen(false);
        inputRef.current?.blur();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [query]);

  useEffect(() => {
    const onClickOut = (e: MouseEvent) => {
      if (boxRef.current && !boxRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener("mousedown", onClickOut);
    return () => document.removeEventListener("mousedown", onClickOut);
  }, []);

  useEffect(() => {
    const q = query.trim();
    if (!q) {
      setResults({});
      setTotal(0);
      setLoading(false);
      return;
    }
    setLoading(true);
    const t = setTimeout(() => {
      api
        .search(q, 24)
        .then((res) => {
          setResults(res.data.groups || {});
          setTotal(res.data.total || 0);
          setActiveIdx(0);
          setOpen(true);
        })
        .catch(() => {})
        .finally(() => setLoading(false));
    }, 150);
    return () => clearTimeout(t);
  }, [query]);

  const selectEntry = (tab: TabId, item: any) => {
    navigateTo({ tab, entityId: item.entity_id });
    setOpen(false);
  };

  const onInputKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (!open || flatItems.length === 0) return;
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setActiveIdx((i) => (i + 1) % flatItems.length);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setActiveIdx((i) => (i - 1 + flatItems.length) % flatItems.length);
    } else if (e.key === "Enter") {
      e.preventDefault();
      const target = flatItems[activeIdx];
      if (target) selectEntry(target.tab, target.item);
    }
  };

  let runningIndex = -1;

  return (
    <div ref={boxRef} className="relative w-56 sm:w-72 md:w-80">
      <div className="relative flex items-center">
        <Search className="pointer-events-none absolute left-2.5 h-3.5 w-3.5 text-[var(--text-muted)]" />
        <input
          ref={inputRef}
          type="text"
          role="combobox"
          aria-expanded={open}
          aria-label="全局搜索战队、选手、地图、赛事或对局"
          value={query}
          onFocus={() => query.trim() && setOpen(true)}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={onInputKeyDown}
          placeholder="搜索战队、选手、地图、赛事…"
          className="w-full rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] py-1.5 pl-8 pr-14 text-xs text-[var(--text-main)] placeholder-[var(--text-muted)] transition-colors focus:border-[var(--border-focus)] focus:outline-none"
        />
        {query ? (
          <button
            type="button"
            aria-label="清空搜索"
            onClick={() => {
              setQuery("");
              setOpen(false);
            }}
            className="absolute right-2 rounded p-0.5 text-[var(--text-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-main)]"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        ) : (
          <kbd className="pointer-events-none absolute right-2 hidden rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-panel)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-muted)] sm:inline-block">
            Ctrl K
          </kbd>
        )}
      </div>

      {open && query.trim() && (
        <div className="motion-fade-in absolute left-0 right-0 top-full z-50 mt-1.5 max-h-96 overflow-y-auto rounded-md border border-[var(--border-strong)] bg-[var(--bg-elevated)] p-1.5 shadow-elevated">
          {loading && total === 0 ? (
            <div className="px-2 py-4 text-center text-xs text-[var(--text-muted)]">
              正在检索数据库…
            </div>
          ) : total === 0 ? (
            <div className="px-2 py-4 text-center text-xs text-[var(--text-muted)]">
              未找到匹配 “{query}” 的记录
            </div>
          ) : (
            GROUP_META.map((grp) => {
              const list = results[grp.key] || [];
              if (!list.length) return null;
              return (
                <div key={grp.key} className="mb-1.5 last:mb-0">
                  <div className="px-2 py-1 text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                    {grp.label} ({list.length})
                  </div>
                  <div className="space-y-0.5">
                    {list.map((item: any) => {
                      runningIndex += 1;
                      const isActive = runningIndex === activeIdx;
                      return (
                        <button
                          key={`${item.entity_type}:${item.entity_id}`}
                          type="button"
                          onMouseEnter={() => setActiveIdx(runningIndex)}
                          onClick={() => selectEntry(grp.tab, item)}
                          className={`flex w-full items-center gap-2 rounded-sm px-2 py-1.5 text-left text-xs transition-colors ${
                            isActive
                              ? "bg-[var(--accent-soft)] text-[var(--text-main)]"
                              : "hover:bg-[var(--bg-hover)]"
                          }`}
                        >
                          {item.entity_type !== "match" && (
                            <EntityLogo
                              entityType={
                                item.entity_type === "map" ? "map_cover" : item.entity_type
                              }
                              entityId={item.entity_id}
                              label={item.title}
                              size={18}
                            />
                          )}
                          <div className="min-w-0 flex-1">
                            <div className="truncate font-medium text-[var(--text-main)]">
                              {item.title}
                            </div>
                            <div className="truncate text-[10px] text-[var(--text-muted)]">
                              {item.subtitle}
                            </div>
                          </div>
                        </button>
                      );
                    })}
                  </div>
                </div>
              );
            })
          )}
        </div>
      )}
    </div>
  );
}
