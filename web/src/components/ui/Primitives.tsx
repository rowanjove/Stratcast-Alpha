import React, { useEffect, useRef } from "react";
import { AlertCircle, Inbox } from "lucide-react";

export function PageHeader({
  title,
  subtitle,
  actions,
  className = "",
}: {
  title: React.ReactNode;
  subtitle?: React.ReactNode;
  actions?: React.ReactNode;
  className?: string;
}) {
  return (
    <div
      className={`flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border-subtle)] pb-3 ${className}`}
    >
      <div className="min-w-0">
        <h1 className="text-[15px] font-semibold tracking-tight text-[var(--text-main)]">
          {title}
        </h1>
        {subtitle && (
          <p className="mt-0.5 text-xs text-[var(--text-muted)]">{subtitle}</p>
        )}
      </div>
      {actions && (
        <div className="flex flex-wrap items-center gap-2 text-xs">{actions}</div>
      )}
    </div>
  );
}

export function Panel({
  children,
  className = "",
  padded = true,
}: {
  children: React.ReactNode;
  className?: string;
  padded?: boolean;
}) {
  return (
    <section
      className={`rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] shadow-panel ${
        padded ? "p-3.5" : ""
      } ${className}`}
    >
      {children}
    </section>
  );
}

export function SectionHeader({
  title,
  meta,
  actions,
  className = "",
}: {
  title: React.ReactNode;
  meta?: React.ReactNode;
  actions?: React.ReactNode;
  className?: string;
}) {
  return (
    <div
      className={`mb-2.5 flex flex-wrap items-center justify-between gap-2 ${className}`}
    >
      <div className="flex items-center gap-2">
        <h2 className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
          {title}
        </h2>
        {meta && (
          <span className="font-mono text-[11px] text-[var(--text-muted)] tabular-nums">
            {meta}
          </span>
        )}
      </div>
      {actions && <div className="flex items-center gap-1.5 text-xs">{actions}</div>}
    </div>
  );
}

type BadgeTone = "neutral" | "accent" | "win" | "loss" | "warn" | "violet" | "live" | "ct" | "t";

const BADGE_CLASSES: Record<BadgeTone, string> = {
  neutral:
    "border-[var(--border-subtle)] bg-[var(--bg-inset)] text-[var(--text-secondary)]",
  accent:
    "border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)]",
  win: "border-[var(--win-border)] bg-[var(--win-soft)] text-[var(--win)]",
  loss: "border-[var(--loss-border)] bg-[var(--loss-soft)] text-[var(--loss)]",
  warn: "border-[var(--warn-border)] bg-[var(--warn-soft)] text-[var(--warn)]",
  violet:
    "border-[var(--violet-border)] bg-[var(--violet-soft)] text-[var(--violet)]",
  live: "border-[var(--live-border)] bg-[var(--live-soft)] text-[var(--live)]",
  ct: "border-[var(--ct-border)] bg-[var(--ct-soft)] text-[var(--ct)]",
  t: "border-[var(--t-border)] bg-[var(--t-soft)] text-[var(--t-side)]",
};

export function Badge({
  children,
  tone = "neutral",
  className = "",
}: {
  children: React.ReactNode;
  tone?: BadgeTone;
  className?: string;
}) {
  return (
    <span
      className={`inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-sm border px-1.5 py-0.5 text-[10px] font-medium leading-tight ${BADGE_CLASSES[tone]} ${className}`}
    >
      {children}
    </span>
  );
}

type ButtonVariant = "primary" | "secondary" | "ghost" | "accent" | "danger" | "tactical";

const BUTTON_CLASSES: Record<ButtonVariant, string> = {
  primary:
    "border border-transparent bg-[var(--accent)] text-[#0c0f14] font-semibold hover:bg-[var(--accent-hover)]",
  tactical:
    "tactical-chamfer-sm border border-transparent bg-[var(--accent)] text-[#0c0f14] font-semibold hover:bg-[var(--accent-hover)]",
  secondary:
    "border border-[var(--border-strong)] bg-[var(--bg-panel)] text-[var(--text-main)] hover:border-[var(--accent)] hover:bg-[var(--bg-hover)]",
  ghost:
    "border border-transparent text-[var(--text-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-main)]",
  accent:
    "border border-[var(--accent-border)] bg-[var(--accent-soft)] text-[var(--accent)] hover:bg-[var(--accent)] hover:text-[#0c0f14]",
  danger:
    "border border-[var(--loss-border)] bg-[var(--loss-soft)] text-[var(--loss)] hover:bg-[var(--loss)] hover:text-white",
};

export function Button({
  children,
  variant = "secondary",
  size = "sm",
  className = "",
  ...rest
}: React.ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: ButtonVariant;
  size?: "xs" | "sm" | "md";
}) {
  const sizeCls =
    size === "xs"
      ? "px-2 py-1 text-[11px]"
      : size === "md"
      ? "px-3.5 py-2 text-xs"
      : "px-2.5 py-1.5 text-xs";
  return (
    <button
      {...rest}
      className={`btn-press inline-flex items-center justify-center gap-1.5 rounded-md font-medium disabled:cursor-not-allowed disabled:opacity-45 ${sizeCls} ${BUTTON_CLASSES[variant]} ${className}`}
    >
      {children}
    </button>
  );
}

export function SegmentedControl<T extends string>({
  value,
  onChange,
  options,
  className = "",
}: {
  value: T;
  onChange: (next: T) => void;
  options: { value: T; label: React.ReactNode; count?: number }[];
  className?: string;
}) {
  return (
    <div
      className={`inline-flex flex-wrap items-center gap-0.5 rounded-md border border-[var(--border-subtle)] bg-[var(--bg-inset)] p-0.5 ${className}`}
      role="tablist"
    >
      {options.map((opt) => {
        const active = value === opt.value;
        return (
          <button
            key={opt.value}
            type="button"
            role="tab"
            aria-selected={active}
            onClick={() => onChange(opt.value)}
            className={`inline-flex items-center gap-1.5 rounded-sm px-2.5 py-1 text-xs font-medium transition-colors ${
              active
                ? "bg-[var(--bg-panel)] text-[var(--text-main)] shadow-panel"
                : "text-[var(--text-muted)] hover:text-[var(--text-main)]"
            }`}
          >
            <span>{opt.label}</span>
            {opt.count !== undefined && (
              <span className="font-mono text-[10px] text-[var(--text-muted)] tabular-nums">
                {opt.count}
              </span>
            )}
          </button>
        );
      })}
    </div>
  );
}

export function ProbBar({
  probA,
  height = 8,
  showCenterTick = false,
}: {
  probA: number;
  height?: number;
  showCenterTick?: boolean;
}) {
  const clamped = Math.max(0, Math.min(1, probA));
  const pctA = clamped * 100;
  const pctB = 100 - pctA;
  return (
    <div
      className="relative flex w-full overflow-hidden rounded-sm bg-[var(--bg-inset)]"
      style={{ height }}
    >
      <div
        style={{ width: `${pctA}%` }}
        className="h-full bg-[var(--accent)] transition-[width] duration-200"
      />
      <div
        style={{ width: `${pctB}%` }}
        className="h-full bg-[var(--warn)] opacity-85 transition-[width] duration-200"
      />
      {showCenterTick && (
        <div className="pointer-events-none absolute inset-y-0 left-1/2 w-px bg-[var(--bg-panel)] opacity-75" />
      )}
    </div>
  );
}

export function SkeletonBlock({
  className = "h-32",
}: {
  className?: string;
}) {
  return (
    <div
      className={`skeleton-shimmer rounded-md border border-[var(--border-subtle)] bg-[var(--bg-panel)] ${className}`}
    />
  );
}

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string;
  description?: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-md border border-dashed border-[var(--border-strong)] bg-[var(--bg-inset)] px-4 py-8 text-center">
      <Inbox className="mb-2 h-5 w-5 text-[var(--text-muted)]" />
      <div className="text-xs font-medium text-[var(--text-main)]">{title}</div>
      {description && (
        <div className="mt-1 max-w-md text-[11px] text-[var(--text-muted)]">
          {description}
        </div>
      )}
      {action && <div className="mt-3">{action}</div>}
    </div>
  );
}

export function ErrorBanner({
  message,
  onRetry,
}: {
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div
      role="alert"
      className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-[var(--loss-border)] bg-[var(--loss-soft)] px-3 py-2 text-xs text-[var(--loss)]"
    >
      <div className="flex items-center gap-2">
        <AlertCircle className="h-4 w-4 shrink-0" />
        <span>{message}</span>
      </div>
      {onRetry && (
        <Button variant="danger" size="xs" onClick={onRetry}>
          重试
        </Button>
      )}
    </div>
  );
}

export function DataTableWrapper({
  children,
  label,
  maxHeightClass = "max-h-96",
  className = "",
}: {
  children: React.ReactNode;
  label: string;
  maxHeightClass?: string;
  className?: string;
}) {
  return (
    <div
      tabIndex={0}
      role="region"
      aria-label={label}
      className={`table-wrapper ${maxHeightClass} ${className}`}
    >
      {children}
    </div>
  );
}

export function ConfirmDialog({
  open,
  title,
  description,
  confirmLabel = "确认",
  cancelLabel = "取消",
  danger = false,
  onConfirm,
  onCancel,
}: {
  open: boolean;
  title: string;
  description: string;
  confirmLabel?: string;
  cancelLabel?: string;
  danger?: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  const ref = useRef<HTMLDialogElement | null>(null);

  useEffect(() => {
    const dlg = ref.current;
    if (!dlg) return;
    if (open && !dlg.open) {
      dlg.showModal();
    } else if (!open && dlg.open) {
      dlg.close();
    }
  }, [open]);

  if (!open) return null;

  const pressedOutsideRef = useRef(false);

  const isOutside = (e: React.PointerEvent<HTMLDialogElement>) => {
    const dlg = ref.current;
    if (!dlg) return false;
    const r = dlg.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  };

  return (
    <dialog
      ref={ref}
      aria-labelledby="stratcast-confirm-title"
      {...({ closedby: "any" } as any)}
      onCancel={(e) => {
        e.preventDefault();
        onCancel();
      }}
      onPointerDown={(e) => {
        pressedOutsideRef.current = isOutside(e);
      }}
      onPointerUp={(e) => {
        if (pressedOutsideRef.current && isOutside(e)) onCancel();
        pressedOutsideRef.current = false;
      }}
      className="m-auto w-full max-w-sm rounded-lg border border-[var(--border-strong)] bg-[var(--bg-elevated)] p-0 text-[var(--text-main)] shadow-elevated"
    >
      <div className="space-y-3 p-4">
        <h1 id="stratcast-confirm-title" className="text-sm font-semibold">
          {title}
        </h1>
        <p className="text-xs leading-relaxed text-[var(--text-secondary)]">
          {description}
        </p>
        <div className="flex justify-end gap-2 pt-1">
          <Button variant="secondary" size="sm" autoFocus={danger} onClick={onCancel}>
            {cancelLabel}
          </Button>
          <Button
            variant={danger ? "danger" : "primary"}
            size="sm"
            autoFocus={!danger}
            onClick={onConfirm}
          >
            {confirmLabel}
          </Button>
        </div>
      </div>
    </dialog>
  );
}
