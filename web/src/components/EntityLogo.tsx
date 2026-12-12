import { useEffect, useState } from "react";
import { useNav } from "../context/NavigationContext";

interface Props {
  entityType:
    | "team"
    | "team_historical"
    | "player"
    | "country"
    | "event"
    | "map_cover"
    | "map_radar";
  entityId: string;
  label?: string;
  size?: number;
  className?: string;
  asOfUtc?: string;
  lang?: "en" | "zh";
  variant?: "logo" | "avatar" | "cover";
}

export function EntityLogo({
  entityType,
  entityId,
  label,
  size = 22,
  className = "",
  asOfUtc,
  lang,
  variant,
}: Props) {
  const { dark } = useNav();
  const resolvedVariant =
    variant ??
    (entityType === "player"
      ? "avatar"
      : entityType === "map_cover"
      ? "cover"
      : "logo");

  const sp = new URLSearchParams({ theme: dark ? "dark" : "light" });
  if (asOfUtc) sp.set("as_of_utc", asOfUtc);
  if (lang) sp.set("lang", lang);
  const src = entityId
    ? `/api/v1/assets/${encodeURIComponent(entityType)}/${encodeURIComponent(entityId)}?${sp.toString()}`
    : "";

  const [failed, setFailed] = useState(false);

  useEffect(() => {
    setFailed(false);
  }, [src]);

  const boxWidth = resolvedVariant === "cover" ? Math.round(size * 2.2) : size;

  const shapeCls =
    resolvedVariant === "avatar"
      ? "rounded-md object-cover object-top"
      : resolvedVariant === "cover"
      ? "rounded-sm object-contain"
      : "rounded-sm object-contain";

  if (!entityId || failed) {
    const abbr = (label || entityId || "?")
      .replace(/^team:|^player:|^de_/i, "")
      .slice(0, 2)
      .toUpperCase();
    return (
      <span
        style={{ width: boxWidth, height: size, fontSize: Math.max(9, Math.round(size * 0.34)) }}
        aria-label={label || entityId}
        className={`inline-flex shrink-0 items-center justify-center border border-[var(--border-strong)] bg-[var(--bg-inset)] font-mono font-semibold text-[var(--text-secondary)] ${
          resolvedVariant === "avatar" ? "rounded-md" : "rounded-sm"
        } ${className}`}
      >
        {abbr}
      </span>
    );
  }

  return (
    <img
      src={src}
      alt={label || entityId}
      width={boxWidth}
      height={size}
      loading="lazy"
      decoding="async"
      onError={() => setFailed(true)}
      style={{ width: boxWidth, height: size }}
      className={`inline-block shrink-0 ${shapeCls} ${className}`}
    />
  );
}
