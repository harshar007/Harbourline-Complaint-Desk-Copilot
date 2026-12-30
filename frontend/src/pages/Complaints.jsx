import React, { useEffect, useState } from "react";
import { api } from "../services/api.js";
import RiskBadge from "../components/RiskBadge.jsx";

const GROUPS = [
  "",
  "Credit reporting",
  "Debt collection",
  "Bank account",
  "Credit or prepaid card",
  "Mortgage",
  "Money transfer",
  "Loans and other",
];

export default function Complaints() {
  const [items, setItems] = useState([]);
  const [productGroup, setProductGroup] = useState("");
  const [year, setYear] = useState("");
  const [query, setQuery] = useState("");
  const [idLookup, setIdLookup] = useState("6953891");
  const [selected, setSelected] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [classification, setClassification] = useState(null);
  const [similar, setSimilar] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function loadList() {
    setLoading(true);
    setError("");
    try {
      const res = await api.listComplaints({ product_group: productGroup, year, q: query, limit: 20 });
      setItems(res.items || []);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadList();
  }, []);

  async function openDetail(id) {
    setError("");
    setPrediction(null);
    setClassification(null);
    setSimilar(null);
    try {
      const rec = await api.getComplaint(id);
      setSelected(rec);
    } catch (e) {
      setError(e.message);
    }
  }

  async function runQuickActions(id) {
    setLoading(true);
    setError("");
    try {
      const [rel, cls, sim] = await Promise.all([
        api.predictRelief(id),
        api.classify({ complaint_id: id }),
        api.similarCases({ complaint_id: id, top_k: 3 }),
      ]);
      setPrediction(rel);
      setClassification(cls);
      setSimilar(sim.results || []);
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
          <h2>Complaint Search & Inspection</h2>
          <p>Search 30,000 PII-masked CFPB complaints and run relief prediction, classification, or precedent search.</p>
        </div>
        <div style={{ display: "flex", gap: 8 }}>
          <input className="input" style={{ width: 150 }} value={idLookup} onChange={(e) => setIdLookup(e.target.value)} placeholder="Complaint ID" />
          <button className="btn btn-primary" onClick={() => openDetail(idLookup)}>Lookup ID</button>
        </div>
      </div>

      {error && <div className="error-box">{error}</div>}

      <div className="card" style={{ marginBottom: 16 }}>
        <div className="grid grid-4">
          <select className="select" value={productGroup} onChange={(e) => setProductGroup(e.target.value)}>
            {GROUPS.map((g) => (
              <option key={g || "all"} value={g}>{g || "All Product Groups"}</option>
            ))}
          </select>
          <select className="select" value={year} onChange={(e) => setYear(e.target.value)}>
            <option value="">All Years (2021–2023)</option>
            <option value="2023">2023</option>
            <option value="2022">2022</option>
            <option value="2021">2021</option>
          </select>
          <input className="input" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Keyword (e.g. unauthorized)" />
          <button className="btn btn-primary" onClick={loadList} disabled={loading}>Search</button>
        </div>
      </div>

      <div className="grid grid-2">
        <div className="card" style={{ overflowX: "auto" }}>
          <h3>Results ({items.length})</h3>
          <table>
            <thead>
              <tr>
                <th>ID</th>
                <th>Year</th>
                <th>Product Group</th>
                <th>Issue</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {items.map((r) => (
                <tr key={r.complaint_id}>
                  <td><code>{r.complaint_id}</code></td>
                  <td>{r.year}</td>
                  <td>{r.product_group}</td>
                  <td>{r.issue}</td>
                  <td><button className="btn" style={{ padding: "4px 10px" }} onClick={() => openDetail(r.complaint_id)}>Inspect</button></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="card">
          <h3>Complaint Detail</h3>
          {!selected ? (
            <p className="metric-sub">Select a complaint from the table or enter an ID above.</p>
          ) : (
            <div>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                <strong>#{selected.complaint_id} · {selected.product_group}</strong>
                <button className="btn btn-primary" onClick={() => runQuickActions(selected.complaint_id)} disabled={loading}>
                  Run All AI Tools
                </button>
              </div>
              <p className="metric-sub">
                {selected.date_received} · {selected.company} · {selected.state} · Tag: {selected.tags}
              </p>
              <p className="metric-sub"><strong>Issue:</strong> {selected.issue} / {selected.sub_issue}</p>
              <p className="metric-sub"><strong>Outcome (label):</strong> {selected.company_response}</p>
              <div className="trace-item" style={{ maxHeight: 160, overflowY: "auto" }}>{selected.narrative}</div>

              {prediction && (
                <div className="trace-item">
                  <strong>Relief Prediction:</strong>{" "}
                  <RiskBadge band={prediction.risk_band} probabilityPct={prediction.relief_probability_pct} />
                  <ul style={{ margin: "6px 0 0 18px", padding: 0 }}>
                    {prediction.top_reasons?.map((r, i) => (
                      <li key={i}>{r.feature}: <strong>{r.impact > 0 ? `+${r.impact}` : r.impact}</strong></li>
                    ))}
                  </ul>
                </div>
              )}

              {classification && (
                <div className="trace-item">
                  <strong>Classifier ({classification.model_name}):</strong>{" "}
                  {classification.predicted_group} ({classification.confidence_pct}%)
                </div>
              )}

              {similar && similar.length > 0 && (
                <div className="trace-item">
                  <strong>Similar Past Cases:</strong>
                  <ul style={{ margin: "6px 0 0 18px", padding: 0 }}>
                    {similar.map((s) => (
                      <li key={s.complaint_id}>
                        #{s.complaint_id} ({s.year}, sim {s.similarity_score}): {s.company_response}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
