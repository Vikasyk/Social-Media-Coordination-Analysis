import { LABEL, TONE } from "../verdicts.js";
import { fmt } from "../util.js";

export default function ClusterList({ clusters, selectedId, onSelect }) {
  const hasTruth = clusters.some((c) => c.truth);
  return (
    <div className="list">
      <table className="list-table">
        <thead>
          <tr>
            <th scope="col">Cluster</th>
            <th scope="col">Verdict and main reason</th>
            <th scope="col" className="num">Accounts</th>
            <th scope="col" className="num">C</th>
            <th scope="col" className="num">A</th>
            {hasTruth && <th scope="col">Synthetic truth</th>}
          </tr>
        </thead>
        <tbody>
          {clusters.map((c) => {
            const tone = TONE[c.live];
            const ok = c.expected ? c.expected.includes(c.live) : null;
            return (
              <tr
                key={c.id}
                className={c.id === selectedId ? "row row-on" : "row"}
                tabIndex={0}
                aria-selected={c.id === selectedId}
                onClick={() => onSelect(c.id)}
                onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && (e.preventDefault(), onSelect(c.id))}
              >
                <td className="row-id">
                  <span className={`swatch fill-${tone}`} aria-hidden="true" />
                  {c.id}
                </td>
                <td>
                  <div className={`row-verdict tone-${tone}`}>{LABEL[c.live]}</div>
                  <div className="row-reason">{c.signals[0]}</div>
                </td>
                <td className="num">{c.n_accounts}</td>
                <td className="num">{fmt(c.C)}</td>
                <td className="num">{fmt(c.A)}</td>
                {hasTruth && (
                  <td className={ok === null ? "truth" : ok ? "truth truth-ok" : "truth truth-miss"}>
                    {c.truth ? (ok ? "Matches" : "Differs") : ""}
                    {c.truth && <span className="truth-kind">{c.truth}</span>}
                  </td>
                )}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
