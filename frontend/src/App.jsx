import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { analyzeFolder, analyzeSynthetic, analyzeUpload, getStatus } from "./api.js";
import { classify } from "./verdicts.js";
import { int } from "./util.js";
import TopBar from "./components/TopBar.jsx";
import EngineStrip from "./components/EngineStrip.jsx";
import PulseScreen from "./components/PulseScreen.jsx";
import DecisionMap from "./components/DecisionMap.jsx";
import ClusterList from "./components/ClusterList.jsx";
import CaseFile from "./components/CaseFile.jsx";

const DEFAULT_T = { tc: 0.5, ta: 0.5, band: 0.08 };

export default function App() {
  const [status, setStatus] = useState(null);
  const [form, setForm] = useState({
    source: "synthetic", preset: "demo", topic: "#novaphone", seed: 42,
    folder: "data/processed/bsky", postsFile: null, accountsFile: null,
  });
  const [payload, setPayload] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [selectedId, setSelectedId] = useState(null);
  const [defaults, setDefaults] = useState(DEFAULT_T);
  const [t, setT] = useState(DEFAULT_T);
  const started = useRef(false);

  const run = useCallback(async (f) => {
    setLoading(true);
    setError(null);
    try {
      let data;
      if (f.source === "synthetic") data = await analyzeSynthetic(f.preset, f.topic, f.seed);
      else if (f.source === "folder") data = await analyzeFolder(f.folder);
      else {
        if (!f.postsFile) throw new Error("Choose a posts CSV file first.");
        data = await analyzeUpload(f.postsFile, f.accountsFile);
      }
      setPayload(data);
      setSelectedId(data.clusters[0]?.id ?? null);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (started.current) return;
    started.current = true;
    getStatus()
      .then((s) => {
        setStatus(s);
        const d = { tc: s.decision.tc, ta: s.decision.ta, band: s.decision.review_band };
        setDefaults(d);
        setT(d);
        if (s.topics?.length) setForm((f) => ({ ...f, topic: s.topics[0] }));
      })
      .catch((e) => setError(e.message));
    run({ source: "synthetic", preset: "demo", topic: "#novaphone", seed: 42 });
  }, [run]);

  const clusters = useMemo(
    () => (payload?.clusters || []).map((c) => ({ ...c, live: classify(c.C, c.A, t.tc, t.ta, t.band) })),
    [payload, t]
  );
  const selected = clusters.find((c) => c.id === selectedId) || clusters[0];
  const moved = t.tc !== defaults.tc || t.ta !== defaults.ta;

  return (
    <div className="app" aria-busy={loading}>
      <TopBar status={status} form={form} setForm={setForm} onRun={() => run(form)} loading={loading} />
      <EngineStrip status={status} />

      {error && (
        <div className="notice notice-error" role="alert">
          {error}
        </div>
      )}

      {!payload && !error && <div className="notice">Analysing the demo scenario. The first run loads the models and can take a minute.</div>}

      {payload && (
        <main className={loading ? "main main-busy" : "main"}>
          <p className="source">
            {payload.meta.source}. Analysed in {payload.meta.seconds} s.
          </p>

          {clusters.length === 0 ? (
            <div className="notice">
              No coordinated groups were found among {int(payload.meta.n_accounts)} accounts in this window. Try another
              scenario, or a dataset that covers a longer period.
            </div>
          ) : (
            <>
              <PulseScreen payload={payload} clusters={clusters} selectedId={selected?.id} onSelect={setSelectedId} />

              <section className="overview" aria-label="Decision map and clusters">
                <div className="overview-map">
                  <div className="section-head">
                    <h2>Decision map</h2>
                    {moved && (
                      <button type="button" className="link-button" onClick={() => setT(defaults)}>
                        Reset thresholds
                      </button>
                    )}
                  </div>
                  <DecisionMap
                    clusters={clusters}
                    tc={t.tc}
                    ta={t.ta}
                    band={t.band}
                    setThresholds={setT}
                    selectedId={selected?.id}
                    onSelect={setSelectedId}
                  />
                </div>
                <div className="overview-list">
                  <div className="section-head">
                    <h2>Clusters</h2>
                    <span className="section-note">{clusters.length} found, select one to open its case file</span>
                  </div>
                  <ClusterList clusters={clusters} selectedId={selected?.id} onSelect={setSelectedId} />
                </div>
              </section>

              {selected && <CaseFile cluster={selected} meta={payload.meta} tc={t.tc} ta={t.ta} band={t.band} />}
            </>
          )}
        </main>
      )}

      <footer className="foot">
        Social media analysis prototype. Results support human review and further investigation.
      </footer>
    </div>
  );
}
