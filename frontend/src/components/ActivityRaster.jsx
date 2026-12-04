import { clock, tickStep, useWidth } from "../util.js";

const L = 44;
const B = 26;

// Accounts (rows) by time (x). Vertical stripes = accounts acting together.
export default function ActivityRaster({ cluster, meta, tone }) {
  const [ref, width] = useWidth(520);
  const { rows, points } = cluster.raster;
  const h = Math.min(300, Math.max(150, rows * 3.2)) + B + 8;
  const plotW = width - L - 30;
  const plotH = h - B - 8;
  const x = (m) => L + (m / meta.window_minutes) * plotW;
  const y = (r) => 8 + ((r + 0.5) / Math.max(rows, 1)) * plotH;
  const step = tickStep(meta.window_minutes, plotW);
  const ticks = [];
  for (let m = 0; m <= meta.window_minutes + 1e-6; m += step) ticks.push(m);

  return (
    <figure className="panel">
      <figcaption className="panel-title">
        <h3>Who posted when</h3>
        <p>Each row is one account in the cluster, each dot a post. Filled dots are original posts, rings are reposts.</p>
      </figcaption>
      <div ref={ref}>
        <svg width={width} height={h} role="img" aria-label={`Activity raster for ${cluster.id}`}>
          {ticks.map((m) => (
            <g key={m}>
              <line x1={x(m)} x2={x(m)} y1={8} y2={8 + plotH} className="grid" />
              <text x={x(m)} y={h - 8} textAnchor="middle" className="tick">{clock(meta.t0, m)}</text>
            </g>
          ))}
          <text x={L - 8} y={14} textAnchor="end" className="tick">1</text>
          <text x={L - 8} y={8 + plotH} textAnchor="end" className="tick">{rows}</text>
          {points.map(([m, r, repost], i) =>
            repost ? (
              <circle key={i} cx={x(m)} cy={y(r)} r={2.4} className={`ring-${tone}`} />
            ) : (
              <circle key={i} cx={x(m)} cy={y(r)} r={2.2} className={`fill-${tone}`} />
            )
          )}
        </svg>
      </div>
    </figure>
  );
}
