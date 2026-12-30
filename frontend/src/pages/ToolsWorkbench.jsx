import React, { useState } from "react";
import { api } from "../services/api.js";
import RiskBadge from "../components/RiskBadge.jsx";

export default function ToolsWorkbench() {
  const [tab, setTab] = useState("relief");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const [reliefId, setReliefId] = useState("6953891");
  const [reliefRes, setReliefRes] = useState(null);

  const [clfText, setClfText] = useState("Money was taken from my checking account via an unauthorized debit transfer and the bank refused to refund it.");
  const [clfRes, setClfRes] = useState(null);

  const [regQuery, setRegQuery] = useState("How long does the bank have to investigate an electronic transfer error?");
  const [regFilter, setRegFilter] = useState("");
  const [regRes, setRegRes] = useState(null);

  const [simText, setSimText] = useState("A debt collector called me repeatedly after 9 pm without sending a validation notice.");
  const [simGroup, setSimGroup] = useState("");
  const [simRes, setSimRes] = useState(null);

  async function runAction(fn, setter) {
    setLoading(true);
    setError("");
    try {
      setter(await fn());
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div>
      <div className="page-header">
        <div>
          <h2>AI Tools Workbench</h2>
          <p>Invoke each backend ML, DL, and RAG tool directly.</p>
        </div>
      </div>

      <div className="tab-row">
        {[
          ["relief", "1. Relief Prediction"],
          ["classify", "2. Complaint Classifier"],
          ["regulations", "3. Regulation Search"],
          ["similar", "4. Similar Cases"],
        ].map(([id, label]) => (
          <button key={id} className={`btn ${tab === id ? "btn-primary" : ""}`} onClick={() => setTab(id)}>
            {label}
          </button>
        ))}
      </div>

      {error && <div className="error-box">{error}</div>}

      {tab === "relief" && (
        <div className="card">
          <h3>predict_relief (ML + SHAP)</h3>
          <div style={{ display: "flex", gap: 8, marginBottom: 12 }}>
            <input className="input" style={{ maxWidth: 240 }} value={reliefId} onChange={(e) => setReliefId(e.target.value)} />
            <button className="btn btn-primary" disabled={loading} onClick={() => runAction(() => api.predictRelief(reliefId), setReliefRes)}>
              Predict Relief
            </button>
          </div>
          {reliefRes && (
            <div>
              <p>
                <strong>Complaint #{reliefRes.complaint_id}</strong> ({reliefRes.product_group} — {reliefRes.issue}){" "}
                <RiskBadge band={reliefRes.risk_band} probabilityPct={reliefRes.relief_probability_pct} />
              </p>
              <p className="metric-sub">{reliefRes.uncertainty_note}</p>
              <table>
                <thead><tr><th>SHAP Feature</th><th>Impact</th><th>Direction</th></tr></thead>
                <tbody>
                  {reliefRes.top_reasons?.map((r, i) => (
                    <tr key={i}>
                      <td>{r.feature}</td>
                      <td><strong>{r.impact > 0 ? `+${r.impact}` : r.impact}</strong></td>
                      <td>{r.direction}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {tab === "classify" && (
        <div className="card">
          <h3>classify_complaint (7 Product Groups)</h3>
          <textarea className="textarea" value={clfText} onChange={(e) => setClfText(e.target.value)} style={{ marginBottom: 10 }} />
          <button className="btn btn-primary" disabled={loading} onClick={() => runAction(() => api.classify({ narrative: clfText }), setClfRes)}>
            Classify Narrative
          </button>
          {clfRes && (
            <div style={{ marginTop: 14 }}>
              <p>
                <strong>Predicted:</strong> {clfRes.predicted_group} ({clfRes.confidence_pct}% confidence · model: <code>{clfRes.model_name}</code>)
              </p>
              {clfRes.top_predictions?.map((p) => (
                <div className="bar-row" key={p.product_group}>
                  <div className="bar-meta"><span>{p.product_group}</span><span>{(p.probability * 100).toFixed(1)}%</span></div>
                  <div className="bar-track"><div className="bar-fill" style={{ width: `${p.probability * 100}%` }} /></div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {tab === "regulations" && (
        <div className="card">
          <h3>search_regulations (FAISS + Lexical Hybrid RAG)</h3>
          <div style={{ display: "flex", gap: 8, marginBottom: 10, flexWrap: "wrap" }}>
            <input className="input" style={{ flex: 1, minWidth: 260 }} value={regQuery} onChange={(e) => setRegQuery(e.target.value)} />
            <select className="select" style={{ width: 180 }} value={regFilter} onChange={(e) => setRegFilter(e.target.value)}>
              <option value="">All Regs (E/Z/F/V)</option>
              <option value="Regulation E">Regulation E</option>
              <option value="Regulation Z">Regulation Z</option>
              <option value="Regulation F">Regulation F</option>
              <option value="Regulation V">Regulation V</option>
            </select>
            <button className="btn btn-primary" disabled={loading} onClick={() => runAction(() => api.searchRegulations({ query: regQuery, top_k: 3, regulation_filter: regFilter || null }), setRegRes)}>
              Search Rules
            </button>
          </div>
          {regRes?.results?.map((r, i) => (
            <div className="trace-item" key={i}>
              <div style={{ display: "flex", justifyContent: "space-between" }}>
                <strong>{r.regulation} {r.section} — {r.heading}</strong>
                <span className="badge badge-info">score {r.score}</span>
              </div>
              <p style={{ margin: "6px 0 0" }}>{r.excerpt}</p>
            </div>
          ))}
        </div>
      )}

      {tab === "similar" && (
        <div className="card">
          <h3>find_similar_cases (FAISS Historical Precedent)</h3>
          <textarea className="textarea" value={simText} onChange={(e) => setSimText(e.target.value)} style={{ marginBottom: 10 }} />
          <div style={{ display: "flex", gap: 8, marginBottom: 12 }}>
            <select className="select" style={{ maxWidth: 240 }} value={simGroup} onChange={(e) => setSimGroup(e.target.value)}>
              <option value="">All Product Groups</option>
              <option value="Credit reporting">Credit reporting</option>
              <option value="Debt collection">Debt collection</option>
              <option value="Bank account">Bank account</option>
              <option value="Credit or prepaid card">Credit or prepaid card</option>
              <option value="Mortgage">Mortgage</option>
              <option value="Money transfer">Money transfer</option>
              <option value="Loans and other">Loans and other</option>
            </select>
            <button className="btn btn-primary" disabled={loading} onClick={() => runAction(() => api.similarCases({ query_text: simText, product_group: simGroup || null, top_k: 3 }), setSimRes)}>
              Find Similar Cases
            </button>
          </div>
          {simRes?.results?.map((c) => (
            <div className="trace-item" key={c.complaint_id}>
              <div style={{ display: "flex", justifyContent: "space-between" }}>
                <strong>#{c.complaint_id} ({c.year}, {c.product_group}) — {c.issue}</strong>
                <span className={`badge badge-${c.relief ? "low" : "medium"}`}>
                  {c.company_response} · sim {c.similarity_score}
                </span>
              </div>
              <p className="metric-sub" style={{ margin: "6px 0 0" }}>{c.narrative_excerpt}</p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
