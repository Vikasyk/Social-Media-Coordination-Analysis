import { fmt, pct } from "../util.js";

const Z_MAX = 30;

const spreadText = (d) =>
  d === null || d === undefined ? "n/a" : d >= 365 ? `about ${(d / 365).toFixed(1)} years` : `about ${Math.round(d)} days`;

function ZRow({ label, z, note }) {
  const v = z ?? 0;
  const w = Math.max(0, Math.min(v, Z_MAX)) / Z_MAX;
  const strong = v >= 3;
  return (
    <div className="meter">
      <div className="meter-label">
        {label}
        <span className="meter-note">{note}</span>
      </div>
      <div className="meter-track" aria-hidden="true">
        <div className="meter-mark" style={{ left: `${(3 / Z_MAX) * 100}%` }} />
        <div className={strong ? "meter-bar meter-bar-strong" : "meter-bar"} style={{ width: `${w * 100}%` }} />
      </div>
      <div className="meter-value">{z === null || z === undefined ? "n/a" : `z ${fmt(z, 1)}`}</div>
    </div>
  );
}

function ShareRow({ label, value, note, warnAbove = 0.3 }) {
  const v = value ?? 0;
  return (
    <div className="meter">
      <div className="meter-label">
        {label}
        <span className="meter-note">{note}</span>
      </div>
      <div className="meter-track" aria-hidden="true">
        <div className={v > warnAbove ? "meter-bar meter-bar-warn" : "meter-bar"} style={{ width: `${Math.min(1, v) * 100}%` }} />
      </div>
      <div className="meter-value">{pct(value)}</div>
    </div>
  );
}

export default function SignalMeters({ m }) {
  return (
    <section className="panel" aria-labelledby="meters-title">
      <div className="panel-title">
        <h3 id="meters-title">Signals behind the scores</h3>
        <p>Coordination signals are z-scores against random groups on the same topic and window; 3 or more is unusual (the tick).</p>
      </div>
      <div className="meter-group">
        <h4>Coordination</h4>
        <ZRow label="Posting in sync" z={m.z_sync} note={`overlap ${fmt(m.synchrony)}`} />
        <ZRow label="Similar messages" z={m.z_content} note={m.coherence != null ? `content model: ${pct(m.coherence)} templated` : `similarity ${fmt(m.mean_cosine)}`} />
        <ZRow label="Linked accounts" z={m.z_net} note={`density ${fmt(m.density)}`} />
        <ShareRow label="Posts within seconds of each other" value={m.tightness} note={`${m.tight_excess >= 0 ? "+" : ""}${pct(m.tight_excess)} over random groups`} warnAbove={0.9} />
      </div>
      <div className="meter-group">
        <h4>Authenticity</h4>
        <ShareRow label="Anomalous accounts" value={m.frac_anomalous} note="profile or posting rhythm" />
        <ShareRow label="Anomalous profiles" value={m.frac_profile_anomalous} note="profile autoencoder" />
        <ShareRow label="Anomalous posting rhythm" value={m.frac_rhythm_anomalous} note="LSTM autoencoder" />
        <ShareRow label="Group sameness" value={m.homogeneity} note={`account ages vary by ${spreadText(m.creation_spread_days)}`} />
      </div>
    </section>
  );
}
