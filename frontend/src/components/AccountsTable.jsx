import { fmt, int } from "../util.js";

function Anomaly({ v }) {
  if (v === null || v === undefined) return <span className="muted">n/a</span>;
  return <span className={v >= 1 ? "anom anom-flag" : "anom"}>{fmt(v)}</span>;
}

export default function AccountsTable({ accounts }) {
  return (
    <section className="panel panel-wide" aria-labelledby="accounts-title">
      <div className="panel-title">
        <h3 id="accounts-title">Accounts in this cluster</h3>
        <p>Sorted by anomaly. A value of 1 or more means the autoencoder flags the account as unlike genuine ones.</p>
      </div>
      <div className="table-scroll">
        <table className="accounts">
          <thead>
            <tr>
              <th scope="col">Account</th>
              <th scope="col">Created</th>
              <th scope="col" className="num">Followers</th>
              <th scope="col" className="num">Following</th>
              <th scope="col">Avatar</th>
              <th scope="col" className="num">Profile</th>
              <th scope="col" className="num">Rhythm</th>
            </tr>
          </thead>
          <tbody>
            {accounts.map((a) => (
              <tr key={a.account_id}>
                <td>
                  <div className="acct-name">{a.username || a.account_id}</div>
                  <div className="acct-id">{a.account_id}</div>
                </td>
                <td>{a.created}</td>
                <td className="num">{int(a.followers)}</td>
                <td className="num">{int(a.following)}</td>
                <td>{a.avatar ? "Yes" : "No"}</td>
                <td className="num"><Anomaly v={a.profile} /></td>
                <td className="num"><Anomaly v={a.rhythm} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
