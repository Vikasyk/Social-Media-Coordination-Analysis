import { useWidth } from "../util.js";

const PAD = 14;

// Accounts linked by shared links, reposts and timing. Colour shows how anomalous each account looks.
function anomalyClass(a) {
  if (a === null || a === undefined) return "node node-unknown";
  if (a >= 1.5) return "node node-high";
  if (a >= 1) return "node node-flag";
  return "node node-ok";
}

export default function NetworkGraph({ cluster }) {
  const [ref, width] = useWidth(520);
  const { nodes, edges } = cluster.graph;
  const h = 300;
  const x = (v) => PAD + v * (width - 2 * PAD);
  const y = (v) => PAD + v * (h - 2 * PAD);
  const maxW = Math.max(1, ...edges.map((e) => e[2] || 1));
  const flagged = nodes.filter((n) => (n.anomaly || 0) >= 1).length;

  return (
    <figure className="panel">
      <figcaption className="panel-title">
        <h3>How the accounts are linked</h3>
        <p>
          Lines join accounts that shared links, reposts or timing. {flagged} of {nodes.length} accounts are flagged as
          anomalous (red).
        </p>
      </figcaption>
      <div ref={ref}>
        {nodes.length === 0 ? (
          <p className="empty-note">No links to draw for this group.</p>
        ) : (
          <svg width={width} height={h} role="img" aria-label={`Interaction graph for ${cluster.id}`}>
            {edges.map(([a, b, w], i) => (
              <line
                key={i}
                x1={x(nodes[a].x)}
                y1={y(nodes[a].y)}
                x2={x(nodes[b].x)}
                y2={y(nodes[b].y)}
                className="edge"
                strokeOpacity={0.12 + 0.4 * ((w || 1) / maxW)}
              />
            ))}
            {nodes.map((n) => (
              <circle key={n.id} cx={x(n.x)} cy={y(n.y)} r={4.2} className={anomalyClass(n.anomaly)}>
                <title>{`${n.username || n.id}\nanomaly ${n.anomaly ?? "n/a"}`}</title>
              </circle>
            ))}
          </svg>
        )}
      </div>
    </figure>
  );
}
