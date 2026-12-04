const SOURCES = [
  ["synthetic", "Scenario"],
  ["upload", "Upload CSV"],
  ["folder", "Dataset folder"],
];

export default function TopBar({ status, form, setForm, onRun, loading }) {
  const set = (k) => (e) => setForm({ ...form, [k]: e.target.value });
  const setFile = (k) => (e) => setForm({ ...form, [k]: e.target.files[0] || null });

  return (
    <header className="topbar">
      <div className="brand">
        <h1 className="wordmark">Social Media Coordination Analysis</h1>
        <span className="tagline">Review shared activity, account behaviour, and evidence behind each group.</span>
      </div>

      <form
        className="controls"
        onSubmit={(e) => {
          e.preventDefault();
          onRun();
        }}
      >
        <div className="segmented" role="radiogroup" aria-label="Data source">
          {SOURCES.map(([key, label]) => (
            <button
              key={key}
              type="button"
              role="radio"
              aria-checked={form.source === key}
              className={form.source === key ? "segment segment-on" : "segment"}
              onClick={() => setForm({ ...form, source: key })}
            >
              {label}
            </button>
          ))}
        </div>

        {form.source === "synthetic" && (
          <>
            <label className="field">
              <span>Scenario</span>
              <select value={form.preset} onChange={set("preset")}>
                {(status?.presets || ["demo"]).map((p) => (
                  <option key={p}>{p}</option>
                ))}
              </select>
            </label>
            <label className="field">
              <span>Topic</span>
              <select value={form.topic} onChange={set("topic")}>
                {(status?.topics || ["#novaphone"]).map((t) => (
                  <option key={t}>{t}</option>
                ))}
              </select>
            </label>
            <label className="field field-narrow">
              <span>Seed</span>
              <input type="number" value={form.seed} onChange={set("seed")} />
            </label>
          </>
        )}

        {form.source === "upload" && (
          <>
            <label className="field field-file">
              <span>Posts CSV</span>
              <input type="file" accept=".csv" onChange={setFile("postsFile")} />
            </label>
            <label className="field field-file">
              <span>Accounts CSV (optional)</span>
              <input type="file" accept=".csv" onChange={setFile("accountsFile")} />
            </label>
          </>
        )}

        {form.source === "folder" && (
          <label className="field field-wide">
            <span>Folder inside the project</span>
            <input type="text" value={form.folder} onChange={set("folder")} placeholder="data/processed/bsky" />
          </label>
        )}

        <button className="run" type="submit" disabled={loading}>
          {loading ? "Analysing" : "Run analysis"}
        </button>
      </form>
    </header>
  );
}
