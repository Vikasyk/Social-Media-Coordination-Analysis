import { LABEL, TONE } from "../verdicts.js";
import { clock, int, tickStep, useWidth } from "../util.js";

const TRACE_H = 64;
const LANE_H = 30;
const AXIS_H = 26;

// The hero: every cluster's posting activity on one shared clock.
// Campaign waves show up as tall, thin spikes; organic and grassroots activity spreads out.
export default function PulseScreen({ payload, clusters, selectedId, onSelect }) {
  const [ref, width] = useWidth(1100);
  const narrow = width < 640;
  const GUTTER = narrow ? 52 : 168;
  const { timeline, meta } = payload;
  const bins = timeline.total.length;
  const plotW = Math.max(120, width - GUTTER - 44);
  const bw = plotW / bins;
  const binMin = timeline.bin_sec / 60;
  const height = TRACE_H + clusters.length * LANE_H + AXIS_H + 12;
  const maxTotal = Math.max(1, ...timeline.total);
  const maxLane = Math.max(1, ...clusters.flatMap((c) => c.lane));
  const step = tickStep(meta.window_minutes, plotW);
  const ticks = [];
  for (let m = 0; m <= meta.window_minutes + 1e-6; m += step) ticks.push(m);
  const x = (minute) => GUTTER + (minute / binMin) * bw;

  const trace =
    `M ${GUTTER} ${TRACE_H} ` +
    timeline.total.map((v, i) => `L ${GUTTER + i * bw} ${TRACE_H - (v / maxTotal) * (TRACE_H - 10)} L ${GUTTER + (i + 1) * bw} ${TRACE_H - (v / maxTotal) * (TRACE_H - 10)}`).join(" ") +
    ` L ${GUTTER + bins * bw} ${TRACE_H} Z`;

  return (
    <section className="screen" aria-labelledby="screen-title">
      <div className="screen-head">
        <h2 id="screen-title">Posting activity</h2>
        <p>
          {int(meta.n_posts)} posts from {int(meta.n_accounts)} accounts between {clock(meta.t0, 0)} and{" "}
          {clock(meta.t0, meta.window_minutes)}. Each lane is one cluster. Tall, thin spikes mean many accounts posted in
          the same minute.
        </p>
      </div>
      <div ref={ref} className="screen-plot">
        <svg width={width} height={height} role="img" aria-label="Posting activity per cluster over time">
          <defs>
            <clipPath id="sweep">
              <rect className="sweep" x="0" y="0" width={width} height={height} key={meta.t0 + meta.n_posts} />
            </clipPath>
          </defs>
          {ticks.map((m) => (
            <g key={m}>
              <line x1={x(m)} x2={x(m)} y1={4} y2={height - AXIS_H} className="screen-grid" />
              <text x={x(m)} y={height - 8} className="screen-tick" textAnchor="middle">
                {clock(meta.t0, m)}
              </text>
            </g>
          ))}
          <text x={narrow ? 4 : 12} y={TRACE_H - 26} className="screen-label">{narrow ? "All" : "All posts"}</text>
          {!narrow && (
            <text x={12} y={TRACE_H - 10} className="screen-sub">peak {maxTotal} per {binMin === 1 ? "minute" : `${binMin} min`}</text>
          )}
          <g clipPath="url(#sweep)">
            <path d={trace} className="screen-trace" />
            {clusters.map((c, row) => {
              const y0 = TRACE_H + 10 + row * LANE_H;
              const tone = TONE[c.live];
              const selected = c.id === selectedId;
              return (
                <g
                  key={c.id}
                  className={selected ? "lane lane-on" : "lane"}
                  role="button"
                  tabIndex={0}
                  aria-pressed={selected}
                  aria-label={`${c.id}, ${LABEL[c.live]}, ${c.n_accounts} accounts`}
                  onClick={() => onSelect(c.id)}
                  onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), onSelect(c.id))}
                >
                  <rect x={0} y={y0} width={width} height={LANE_H - 2} className="lane-bg" />
                  <text x={narrow ? 4 : 12} y={y0 + 18} className={narrow ? `lane-id tone-${tone}` : "lane-id"}>{c.id}</text>
                  {!narrow && <text x={48} y={y0 + 18} className={`lane-verdict tone-${tone}`}>{LABEL[c.live]}</text>}
                  {c.lane.map((v, i) =>
                    v > 0 ? (
                      <rect
                        key={i}
                        x={GUTTER + i * bw + 0.5}
                        width={Math.max(1, bw - 1)}
                        y={y0 + LANE_H - 4 - (v / maxLane) * (LANE_H - 8)}
                        height={Math.max(1.5, (v / maxLane) * (LANE_H - 8))}
                        className={`spike fill-${tone}`}
                      />
                    ) : null
                  )}
                </g>
              );
            })}
          </g>
        </svg>
      </div>
    </section>
  );
}
