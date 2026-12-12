import { Eye } from "lucide-react";
import { TabId, useNav } from "../context/NavigationContext";
import { EntityLogo } from "./EntityLogo";

export type LinkEntityType = "team" | "player" | "map" | "event" | "match";

interface Props {
  entityType: LinkEntityType;
  entityId: string;
  label: string;
  showLogo?: boolean;
  logoSize?: number;
  showPreview?: boolean;
  className?: string;
}

const TAB_BY_TYPE: Record<LinkEntityType, TabId> = {
  team: "teams",
  player: "players",
  map: "maps",
  event: "events_history",
  match: "matches",
};

export function EntityLink({
  entityType,
  entityId,
  label,
  showLogo = true,
  logoSize = 18,
  showPreview = false,
  className = "",
}: Props) {
  const { navigateTo, openPreview } = useNav();
  if (!entityId) return <span className={className}>{label}</span>;

  const logoType =
    entityType === "map" ? "map_cover" : entityType === "match" ? null : entityType;

  return (
    <span className={`inline-flex min-w-0 items-center gap-1 ${className}`}>
      <button
        type="button"
        onClick={(e) => {
          e.stopPropagation();
          navigateTo({ tab: TAB_BY_TYPE[entityType], entityId });
        }}
        className="inline-flex min-w-0 items-center gap-1.5 rounded-sm text-left font-medium text-[var(--text-main)] transition-colors hover:text-[var(--accent)] hover:underline"
      >
        {showLogo && logoType && (
          <EntityLogo
            entityType={logoType}
            entityId={entityId}
            label={label}
            size={logoSize}
          />
        )}
        <span className="truncate">{label}</span>
      </button>
      {showPreview && (
        <button
          type="button"
          title="快速预览"
          aria-label={`快速预览 ${label}`}
          onClick={(e) => {
            e.stopPropagation();
            openPreview(entityType, entityId);
          }}
          className="shrink-0 rounded-sm p-0.5 text-[var(--text-muted)] transition-colors hover:bg-[var(--bg-hover)] hover:text-[var(--accent)]"
        >
          <Eye className="h-3 w-3" />
        </button>
      )}
    </span>
  );
}
