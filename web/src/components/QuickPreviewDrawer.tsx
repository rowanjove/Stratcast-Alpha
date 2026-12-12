import { useEffect, useState } from "react";
import { ArrowUpRight, X } from "lucide-react";
import { api } from "../api/client";
import { TabId, useNav } from "../context/NavigationContext";
import { EntityLogo } from "./EntityLogo";
import { Button, SkeletonBlock } from "./ui/Primitives";

const TAB_MAP: Record<string, TabId> = {
  team: "teams",
  player: "players",
  map: "maps",
  event: "events_history",
  match: "matches",
};

const TYPE_LABEL: Record<string, string> = {
  team: "战队",
  player: "选手",
  map: "地图",
  event: "赛事",
  match: "对局",
};

export function QuickPreviewDrawer() {
  const { previewTarget, closePreview, navigateTo } = useNav();
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!previewTarget) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") closePreview();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [previewTarget, closePreview]);

  useEffect(() => {
    if (!previewTarget) return;
    let cancelled = false;
    setLoading(true);
    setData(null);
    api
      .preview(previewTarget.entityType, previewTarget.entityId)
      .then((res) => {
        if (!cancelled) setData(res.data);
      })
      .catch(() => {})
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [previewTarget]);

  if (!previewTarget) return null;

  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <div
        aria-hidden="true"
        onClick={closePreview}
        className="flex-1 bg-black/45"
      />
      <aside
        aria-label="实体快速预览"
        className="motion-drawer-in flex h-full w-full max-w-sm flex-col border-l border-[var(--border-strong)] bg-[var(--bg-panel)] shadow-drawer"
      >
        <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-4 py-3">
          <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
            快速预览 · {TYPE_LABEL[previewTarget.entityType] || previewTarget.entityType}
          </span>
          <button
            type="button"
            aria-label="关闭预览"
            onClick={closePreview}
            className="rounded-sm p-1 text-[var(--text-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-main)]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-4 text-xs">
          {loading || !data ? (
            <div className="space-y-3">
              <SkeletonBlock className="h-14" />
              <SkeletonBlock className="h-24" />
              <SkeletonBlock className="h-32" />
            </div>
          ) : (
            <div className="space-y-4">
              <div className="flex items-center gap-3">
                {data.entity_type !== "match" && (
                  <EntityLogo
                    entityType={data.entity_type === "map" ? "map_cover" : data.entity_type}
                    entityId={data.entity_id}
                    label={data.title}
                    size={44}
                  />
                )}
                <div className="min-w-0 flex-1">
                  <h3 className="truncate text-sm font-semibold text-[var(--text-main)]">
                    {data.title}
                  </h3>
                  <p className="truncate text-[11px] text-[var(--text-muted)]">
                    {data.subtitle}
                  </p>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2">
                {(data.metrics || []).map((m: any) => (
                  <div
                    key={m.label}
                    className="rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-2.5"
                  >
                    <div className="text-[10px] text-[var(--text-muted)]">{m.label}</div>
                    <div className="mt-0.5 font-mono text-xs font-semibold tabular-nums">
                      {m.value}
                    </div>
                  </div>
                ))}
              </div>

              {data.roster && data.roster.length > 0 && (
                <div>
                  <div className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                    当前阵容
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {data.roster.map((p: any) => (
                      <button
                        key={p.player_id}
                        type="button"
                        onClick={() => navigateTo({ tab: "players", entityId: p.player_id })}
                        className="inline-flex items-center gap-1.5 rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-2 py-1 text-xs hover:border-[var(--accent)]"
                      >
                        <EntityLogo entityType="player" entityId={p.player_id} label={p.handle} size={16} />
                        <span>{p.handle}</span>
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {data.top_maps && data.top_maps.length > 0 && (
                <div>
                  <div className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                    地图池样本表现
                  </div>
                  <div className="space-y-1">
                    {data.top_maps.map((m: any) => (
                      <div
                        key={m.map_name}
                        className="flex items-center justify-between rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-2.5 py-1.5 tabular-nums"
                      >
                        <span className="font-medium">{m.map_name}</span>
                        <span className="font-mono text-[11px] text-[var(--text-muted)]">
                          {m.shrunk_mu
                            ? `μ=${m.shrunk_mu} (n=${m.played})`
                            : `${((m.win_rate || 0) * 100).toFixed(0)}% (n=${m.played})`}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {data.recent_matches && data.recent_matches.length > 0 && (
                <div>
                  <div className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
                    最近比赛
                  </div>
                  <div className="space-y-1">
                    {data.recent_matches.slice(0, 5).map((m: any) => (
                      <button
                        key={m.series_id}
                        type="button"
                        onClick={() => navigateTo({ tab: "matches", entityId: m.series_id })}
                        className="flex w-full items-center justify-between rounded-sm border border-[var(--border-subtle)] bg-[var(--bg-inset)] px-2.5 py-1.5 text-left hover:border-[var(--accent)] tabular-nums"
                      >
                        <span className="truncate">
                          {m.team1_name} vs {m.team2_name}
                        </span>
                        <span className="ml-2 shrink-0 font-mono font-semibold">
                          {m.team1_score ?? m.team1_total_rounds}:
                          {m.team2_score ?? m.team2_total_rounds}
                        </span>
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        <div className="border-t border-[var(--border-subtle)] p-3">
          <Button
            variant="accent"
            size="md"
            className="w-full"
            onClick={() =>
              navigateTo({
                tab: TAB_MAP[previewTarget.entityType] || "events",
                entityId: previewTarget.entityId,
              })
            }
          >
            <span>进入完整档案详情</span>
            <ArrowUpRight className="h-3.5 w-3.5" />
          </Button>
        </div>
      </aside>
    </div>
  );
}
