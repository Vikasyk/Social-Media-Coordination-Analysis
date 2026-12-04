import { useMemo, useRef } from "react";
import { LABEL, TONE } from "../verdicts.js";
import { fmt } from "../util.js";

const S = 460;
const M = { l: 52, r: 16, t: 16, b: 46 };
const W = S - M.l - M.r;
const H = S - M.t - M.b;
const PAD = 0.06; // breathing room so clusters at 0 or 1 are not cut off by the frame
const LO = -PAD;
const HI = 1 + PAD;
const sx = (v) => M.l + ((v - LO) / (HI - LO)) * W;
const sy = (v) => M.t + (1 - (v - LO) / (HI - LO)) * H;
const clamp = (v) => Math.min(0.9, Math.max(0.1, Math.round(v * 100) / 100));
const radius = (n) => 6 + Math.sqrt(n) * 1.25;

// Push overlapping bubbles apart so clusters with identical scores stay visible.
function layout(clusters) {
  const pts = clusters.map((c, i) => ({ c, x: sx(c.C), y: sy(c.A), r: radius(c.n_accounts), i }));
  for (let it = 0; it < 120; it += 1) {
    let moved = false;
    for (let a = 0; a < pts.length; a += 1) {
      for (let b = a + 1; b < pts.length; b += 1) {
        const p = pts[a];
        const q = pts[b];
        let dx = q.x - p.x;
        let dy = q.y - p.y;
        let d = Math.hypot(dx, dy);
        const min = p.r + q.r + 4;
        if (d < min) {
          if (d < 0.01) {
            const ang = (q.i * 2.39996) % (2 * Math.PI);
            dx = Math.cos(ang);
            dy = Math.sin(ang);
            d = 1;
          }
          const push = (min - d) / 2;
          p.x -= (dx / d) * push;
          p.y -= (dy / d) * push;
          q.x += (dx / d) * push;
          q.y += (dy / d) * push;
          moved = true;
        }
      }
    }
    for (const p of pts) {
      p.x = Math.min(M.l + W - p.r - 2, Math.max(M.l + p.r + 2, p.x));
      p.y = Math.min(M.t + H - p.r - 2, Math.max(M.t + p.r + 2, p.y));
    }
    if (!moved) break;
  }
  return pts;
}

// The 2x2: coordination (x) against authenticity (y). Drag the dotted lines to move the thresholds.
export default function DecisionMap({ clusters, tc, ta, band, setThresholds, selectedId, onSelect }) {
  const svg = useRef(null);
  const drag = useRef(null);
  const placed = useMemo(() => layout(clusters), [clusters]);

  const toData = (e) => {
    const p = svg.current.createSVGPoint();
    p.x = e.clientX;
    p.y = e.clientY;
    const q = p.matrixTransform(svg.current.getScreenCTM().inverse());
    return {
      c: LO + ((q.x - M.l) / W) * (HI - LO),
      a: LO + (1 - (q.y - M.t) / H) * (HI - LO),
    };
  };
  const start = (which) => (e) => {
    drag.current = which;
    e.currentTarget.setPointerCapture(e.pointerId);
  };
  const move = (e) => {
    if (!drag.current) return;
    const d = toData(e);
    if (drag.current === "tc") setThresholds({ tc: clamp(d.c), ta, band });
    else setThresholds({ tc, ta: clamp(d.a), band });
  };
  const end = () => (drag.current = null);
  const keys = (which) => (e) => {
    const step = e.shiftKey ? 0.05 : 0.01;
    const delta = { ArrowRight: step, ArrowUp: step, ArrowLeft: -step, ArrowDown: -step }[e.key];
    if (delta === undefined) return;
    e.preventDefault();
    if (which === "tc") setThresholds({ tc: clamp(tc + delta), ta, band });
    else setThresholds({ tc, ta: clamp(ta + delta), band });
  };

  // Quadrant labels sit just inside each region, clear of the hatched review band and the corners
  // where clusters usually gather.
  const quads = [
    { x0: tc, x1: HI, y0: ta, y1: HI, tone: "grass", label: "Grassroots movement", lx: sx(tc + band) + 8, ly: sy(HI) + 20 },
    { x0: tc, x1: HI, y0: LO, y1: ta, tone: "cib", label: "CIB, escalate", lx: sx(tc + band) + 8, ly: sy(ta - band) + 18 },
    { x0: LO, x1: tc, y0: ta, y1: HI, tone: "organic", label: "Organic activity", lx: sx(LO) + 10, ly: sy(HI) + 20 },
    { x0: LO, x1: tc, y0: LO, y1: ta, tone: "spam", label: "Isolated fakes", lx: sx(LO) + 10, ly: sy(ta) + 28 },
  ];

  return (
    <figure className="map">
      <svg
        ref={svg}
        viewBox={`0 0 ${S} ${S}`}
        className="map-svg"
        onPointerMove={move}
        onPointerUp={end}
        onPointerLeave={end}
        role="group"
        aria-label="Decision map: coordination against authenticity"
      >
        <defs>
          <pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
            <line x1="0" y1="0" x2="0" y2="6" className="hatch-line" />
          </pattern>
        </defs>
        {quads.map((q) => (
          <rect key={q.tone} x={sx(q.x0)} y={sy(q.y1)} width={sx(q.x1) - sx(q.x0)} height={sy(q.y0) - sy(q.y1)} className={`quad tint-${q.tone}`} />
        ))}
        <rect x={sx(tc - band)} y={sy(HI)} width={sx(tc + band) - sx(tc - band)} height={H} fill="url(#hatch)" />
        <rect x={sx(tc + band)} y={sy(ta + band)} width={Math.max(0, sx(HI) - sx(tc + band))} height={sy(ta - band) - sy(ta + band)} fill="url(#hatch)" />
        {quads.map((q) => (
          <text key={q.label} x={q.lx} y={q.ly} className={`quad-label tone-${q.tone}`}>
            {q.label}
          </text>
        ))}

        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t} className="map-axis">
            <text x={sx(t)} y={S - M.b + 18} textAnchor="middle">{t}</text>
            <text x={M.l - 10} y={sy(t) + 4} textAnchor="end">{t}</text>
          </g>
        ))}
        <text x={M.l + W / 2} y={S - 8} textAnchor="middle" className="map-title">Coordination score</text>
        <text x={14} y={M.t + H / 2} textAnchor="middle" className="map-title" transform={`rotate(-90 14 ${M.t + H / 2})`}>
          Authenticity score
        </text>

        {placed.map(({ c, x, y, r }) => {
          const selected = c.id === selectedId;
          // Point the label away from neighbours: along the direction the bubble was pushed,
          // otherwise to the side with more room.
          let ux = x - sx(c.C);
          let uy = y - sy(c.A);
          const len = Math.hypot(ux, uy);
          if (len > 2) {
            ux /= len;
            uy /= len;
          } else {
            ux = x > M.l + W * 0.7 ? -1 : 1;
            uy = 0;
          }
          if (x + ux * (r + 30) > M.l + W) ux = -Math.abs(ux) || -1;
          if (y + uy * (r + 5) < M.t + 34) {
            // keep clear of the quadrant titles along the top edge
            ux = x > M.l + W * 0.7 ? -1 : 1;
            uy = 0;
          }
          const anchor = ux > 0.35 ? "start" : ux < -0.35 ? "end" : "middle";
          const lx = x + ux * (r + 5);
          const ly = y + uy * (r + 5) + (uy > 0.35 ? 10 : uy < -0.35 ? -2 : 4);
          return (
            <g
              key={c.id}
              className="bubble"
              role="button"
              tabIndex={0}
              aria-label={`${c.id}: coordination ${fmt(c.C)}, authenticity ${fmt(c.A)}, ${LABEL[c.live]}`}
              onClick={() => onSelect(c.id)}
              onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), onSelect(c.id))}
            >
              {selected && <circle cx={x} cy={y} r={r + 4} className="bubble-ring" />}
              <circle cx={x} cy={y} r={r} className={`bubble-dot fill-${TONE[c.live]}`} />
              <text x={lx} y={ly} textAnchor={anchor} className="bubble-label">
                {c.id}
              </text>
            </g>
          );
        })}

        <g className="handle" role="slider" tabIndex={0} aria-label="Coordination threshold" aria-valuemin={0.1} aria-valuemax={0.9} aria-valuenow={tc} onKeyDown={keys("tc")} onPointerDown={start("tc")}>
          <line x1={sx(tc)} x2={sx(tc)} y1={sy(HI)} y2={sy(LO)} className="handle-hit" />
          <line x1={sx(tc)} x2={sx(tc)} y1={sy(HI)} y2={sy(LO)} className="handle-line" />
          <rect x={sx(tc) - 22} y={sy(HI) + 4} width={44} height={18} rx={9} className="handle-tab" />
          <text x={sx(tc)} y={sy(HI) + 17} textAnchor="middle" className="handle-text">{fmt(tc)}</text>
        </g>
        <g className="handle" role="slider" tabIndex={0} aria-label="Authenticity threshold" aria-valuemin={0.1} aria-valuemax={0.9} aria-valuenow={ta} onKeyDown={keys("ta")} onPointerDown={start("ta")}>
          <line x1={sx(LO)} x2={sx(HI)} y1={sy(ta)} y2={sy(ta)} className="handle-hit" />
          <line x1={sx(LO)} x2={sx(HI)} y1={sy(ta)} y2={sy(ta)} className="handle-line" />
          <rect x={sx(LO) + 4} y={sy(ta) - 9} width={44} height={18} rx={9} className="handle-tab" />
          <text x={sx(LO) + 26} y={sy(ta) + 4} textAnchor="middle" className="handle-text">{fmt(ta)}</text>
        </g>
      </svg>
      <figcaption>
        Drag the dotted lines, or focus one and use the arrow keys, to move a threshold. Hatched areas go to a reviewer.
      </figcaption>
    </figure>
  );
}
