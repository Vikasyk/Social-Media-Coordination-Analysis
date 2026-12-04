import { useEffect, useRef, useState } from "react";

// Width of an element, kept up to date as the window resizes.
export function useWidth(initial = 800) {
  const ref = useRef(null);
  const [width, setWidth] = useState(initial);
  useEffect(() => {
    if (!ref.current) return undefined;
    const ro = new ResizeObserver(([entry]) => setWidth(Math.max(280, entry.contentRect.width)));
    ro.observe(ref.current);
    return () => ro.disconnect();
  }, []);
  return [ref, width];
}

export const fmt = (x, d = 2) => (x === null || x === undefined ? "n/a" : Number(x).toFixed(d));
export const pct = (x) => (x === null || x === undefined ? "n/a" : `${Math.round(x * 100)}%`);
export const int = (x) => Number(x || 0).toLocaleString();

export function clock(t0, minutes) {
  return new Date((t0 + minutes * 60) * 1000).toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
  });
}

// Tick spacing in minutes: at most 8 ticks, and at least `minPx` pixels apart.
export function tickStep(windowMinutes, plotPx = 1000, minPx = 72) {
  const steps = [5, 10, 15, 30, 60, 120, 240, 360, 720, 1440];
  return (
    steps.find((s) => windowMinutes / s <= 8 && (s / windowMinutes) * plotPx >= minPx) || 1440
  );
}
