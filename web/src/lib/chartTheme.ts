export interface ChartPalette {
  textMain: string;
  textMuted: string;
  splitLine: string;
  tooltipBg: string;
  tooltipBorder: string;
  accent: string;
  ct: string;
  tSide: string;
  win: string;
  loss: string;
  warn: string;
  violet: string;
  neutralBar: string;
}

export function getChartPalette(dark: boolean): ChartPalette {
  return dark
    ? {
        textMain: "#EDF1F7",
        textMuted: "#7A879A",
        splitLine: "#212936",
        tooltipBg: "#19202C",
        tooltipBorder: "#323E50",
        accent: "#F0A528",
        ct: "#38BDF8",
        tSide: "#F59E0B",
        win: "#22C55E",
        loss: "#EF4444",
        warn: "#EAB308",
        violet: "#A78BFA",
        neutralBar: "#323E50",
      }
    : {
        textMain: "#11161F",
        textMuted: "#5D6A7C",
        splitLine: "#D7DDE6",
        tooltipBg: "#FFFFFF",
        tooltipBorder: "#BAC4D2",
        accent: "#C87B08",
        ct: "#0284C7",
        tSide: "#D97706",
        win: "#15803D",
        loss: "#DC2626",
        warn: "#B45309",
        violet: "#6D4AFF",
        neutralBar: "#BAC4D2",
      };
}

export function prefersReducedMotion(): boolean {
  if (typeof window === "undefined" || !window.matchMedia) return false;
  return (
    document.documentElement.classList.contains("reduced-motion") ||
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}
