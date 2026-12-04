import { LABEL, MEANING, TONE } from "../verdicts.js";
import { fmt } from "../util.js";
import AccountsTable from "./AccountsTable.jsx";
import ActivityRaster from "./ActivityRaster.jsx";
import NetworkGraph from "./NetworkGraph.jsx";
import SignalMeters from "./SignalMeters.jsx";

function Gauge({ name, value, threshold, band, tone }) {
  const lo = Math.max(0, threshold - band);
  const hi = Math.min(1, threshold + band);
  return (
    <div className="gauge">
      <div className="gauge-head">
        <span>{name}</span>
        <strong>{fmt(value)}</strong>
      </div>
      <div className="gauge-track" aria-hidden="true">
        <div className="gauge-band" style={{ left: `${lo * 100}%`, width: `${(hi - lo) * 100}%` }} />
        <div className="gauge-threshold" style={{ left: `${threshold * 100}%` }} />
        <div className={`gauge-dot fill-${tone}`} style={{ left: `${(value ?? 0) * 100}%` }} />
      </div>
    </div>
  );
}

export default function CaseFile({ cluster, meta, tc, ta, band }) {
  const tone = TONE[cluster.live];
  const ok = cluster.expected ? cluster.expected.includes(cluster.live) : null;
  return (
    <section className={`case case-${tone}`} aria-labelledby="case-title">
      <div className="case-head">
        <div>
          <p className="case-meta">
            Cluster {cluster.id}: {cluster.n_accounts} accounts, {cluster.n_posts} posts
          </p>
          <h2 id="case-title" className={`case-verdict tone-${tone}`}>{LABEL[cluster.live]}</h2>
          <p className="case-meaning">{MEANING[cluster.live]}</p>
          {cluster.truth && (
            <p className={ok ? "case-truth truth-ok" : "case-truth truth-miss"}>
              Synthetic ground truth: {cluster.truth_label?.toLowerCase() || cluster.truth}.{" "}
              {ok ? "The verdict matches." : "The verdict differs from what this scenario should get."}
            </p>
          )}
        </div>
        <div className="gauges">
          <Gauge name="Coordination" value={cluster.C} threshold={tc} band={band} tone={tone} />
          <Gauge name="Authenticity" value={cluster.A} threshold={ta} band={band} tone={tone} />
        </div>
      </div>

      <div className="why">
        <h3>Why</h3>
        <ul>
          {cluster.signals.map((s) => (
            <li key={s}>{s}</li>
          ))}
        </ul>
      </div>

      <div className="case-grid">
        <ActivityRaster cluster={cluster} meta={meta} tone={tone} />
        <NetworkGraph cluster={cluster} />
        <SignalMeters m={cluster.metrics} />
        <section className="panel" aria-labelledby="evidence-title">
          <div className="panel-title">
            <h3 id="evidence-title">Evidence posts</h3>
            <p>
              {meta.modes?.content === "neural"
                ? "The posts the content model's attention weighted most."
                : "The posts most typical of the cluster's messaging."}
            </p>
          </div>
          {cluster.evidence.length === 0 && <p className="empty-note">This cluster has no text posts, only reposts.</p>}
          {cluster.evidence.map((e, i) => (
            <blockquote key={i} className="quote">
              <p>{e.text}</p>
              <footer>
                <span>{e.account_id}</span>
                <span className="quote-weight" title="attention weight">
                  <span style={{ width: `${Math.round((e.weight || 0) * 100)}%` }} />
                </span>
              </footer>
            </blockquote>
          ))}
        </section>
        <AccountsTable accounts={cluster.accounts} />
      </div>
    </section>
  );
}
