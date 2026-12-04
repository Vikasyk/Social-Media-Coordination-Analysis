import { fmt } from "../util.js";

// Which engines are running, and how each did against its classical baseline when trained.
export default function EngineStrip({ status }) {
  if (!status) return null;
  const m = status.modes || {};
  const r = status.reports || {};
  const engines = [
    {
      name: "Profile autoencoder",
      mode: m.authenticity,
      score: r.authenticity?.autoencoder && r.authenticity?.isolation_forest
        ? `ROC-AUC ${fmt(r.authenticity.autoencoder.roc_auc, 3)} vs Isolation Forest ${fmt(r.authenticity.isolation_forest.roc_auc, 3)}`
        : null,
    },
    {
      name: "Rhythm LSTM",
      mode: m.temporal,
      score: r.temporal?.lstm_autoencoder && r.temporal?.gap_stats_iforest
        ? `ROC-AUC ${fmt(r.temporal.lstm_autoencoder.roc_auc, 3)} vs gap statistics ${fmt(r.temporal.gap_stats_iforest.roc_auc, 3)}`
        : null,
    },
    {
      name: "Content attention",
      mode: m.content,
      score: r.content?.attention_model_accuracy != null
        ? `held-out topic accuracy ${fmt(r.content.attention_model_accuracy)} vs similarity alone ${fmt(r.content.baseline_mean_cosine_accuracy)}`
        : null,
    },
    { name: "Fusion neuron", mode: m.fusion, score: null },
  ];
  return (
    <section className="engines" aria-label="Engines in use">
      {engines.map((e) => {
        const neural = e.mode === "neural" || e.mode === "trained";
        return (
          <div className="engine" key={e.name}>
            <span className={neural ? "engine-dot engine-dot-on" : "engine-dot"} aria-hidden="true" />
            <span className="engine-name">{e.name}</span>
            <span className="engine-mode">{e.mode || "not loaded"}</span>
            {e.score && <span className="engine-score">{e.score}</span>}
          </div>
        );
      })}
      {m.encoder && <div className="engine engine-encoder">Text encoder: {m.encoder}</div>}
    </section>
  );
}
