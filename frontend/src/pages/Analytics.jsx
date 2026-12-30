import React, { useState } from "react";
import { api } from "../services/api.js";

export default function Analytics({ overview }) {
  const [sql, setSql] = useState(
    "SELECT year, product_group, COUNT(*) AS complaints, ROUND(AVG(relief), 3) AS relief_rate FROM complaints GROUP BY year, product_group ORDER BY year, complaints DESC LIMIT 14"
  );
  const [sqlRes, setSqlRes] = useState(null);
  const [sqlErr, setSqlErr] = useState("");
  const [loading, setLoading] = useState(false);

  async function runSql() {
    setLoading(true);
    setSqlErr("");
    setSqlRes(null);
    try {
      setSqlRes(await api.runSql(sql));
    } catch (e) {
      setSqlErr(e.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div>
      <div className="page-header">
        <div>
          <h2>Analytics, Drift Monitor & Read-Only SQL</h2>
          <p>Explore distribution drift, tag parity, and run validated SELECT-only queries.</p>
        </div>
      </div>

      <div className="grid grid-2" style={{ marginBottom: 16 }}>
        <div className="card">
          <h3>Year-over-Year Product Drift (2021–2022 vs 2023)</h3>
          {overview?.drift ? (
            <>
              <p className="metric-sub">
                PSI: <strong>{overview.drift.product_mix_psi}</strong> · Train Relief:{" "}
                <strong>{(overview.drift.train_relief_rate * 100).toFixed(1)}%</strong> · Test Relief:{" "}
                <strong>{(overview.drift.test_relief_rate * 100).toFixed(1)}%</strong> (
                {overview.drift.relief_rate_delta_pp > 0 ? "+" : ""}
                {overview.drift.relief_rate_delta_pp}pp)
              </p>
              <table>
                <thead><tr><th>Product Group</th><th>Train</th><th>2023</th><th>Δ pp</th></tr></thead>
                <tbody>
                  {overview.drift.by_product_group?.map((r) => (
                    <tr key={r.product_group}>
                      <td>{r.product_group}</td>
                      <td>{(r.train_share * 100).toFixed(1)}%</td>
                      <td>{(r.test_share * 100).toFixed(1)}%</td>
                      <td>{r.delta_pp > 0 ? `+${r.delta_pp}` : r.delta_pp}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          ) : (
            <p className="metric-sub">Loading drift report...</p>
          )}
        </div>

        <div className="card">
          <h3>Consumer Tag Distribution (Fairness Context)</h3>
          <table>
            <thead><tr><th>Tag</th><th>Complaints</th><th>Relief Rate</th></tr></thead>
            <tbody>
              {(overview?.by_tag || []).map((t) => (
                <tr key={t.tags}>
                  <td>{t.tags}</td>
                  <td>{t.complaints.toLocaleString()}</td>
                  <td>{(t.relief_rate * 100).toFixed(1)}%</td>
                </tr>
              ))}
            </tbody>
          </table>
          <h3 style={{ marginTop: 18 }}>API Latency Telemetry</h3>
          <p className="metric-sub">
            Requests logged: <strong>{overview?.latency?.requests_logged ?? 0}</strong> · Avg:{" "}
            <strong>{overview?.latency?.avg_latency_ms ?? 0} ms</strong> · P95:{" "}
            <strong>{overview?.latency?.p95_latency_ms ?? 0} ms</strong>
          </p>
        </div>
      </div>

      <div className="card">
        <h3>Read-Only SQL Explorer (SELECT only)</h3>
        <textarea className="textarea" value={sql} onChange={(e) => setSql(e.target.value)} style={{ marginBottom: 10, fontFamily: "monospace" }} />
        <div style={{ display: "flex", gap: 8, marginBottom: 12 }}>
          <button className="btn btn-primary" disabled={loading} onClick={runSql}>Run SELECT Query</button>
          <button className="btn" onClick={() => setSql("DROP TABLE complaints;")}>Test Guardrail (DROP)</button>
        </div>
        {sqlErr && <div className="error-box">{sqlErr}</div>}
        {sqlRes && (
          <div style={{ overflowX: "auto" }}>
            <p className="metric-sub">Returned {sqlRes.row_count} row(s).</p>
            <table>
              <thead><tr>{sqlRes.columns.map((c) => <th key={c}>{c}</th>)}</tr></thead>
              <tbody>
                {sqlRes.rows.map((row, idx) => (
                  <tr key={idx}>{sqlRes.columns.map((c) => <td key={c}>{String(row[c] ?? "")}</td>)}</tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
