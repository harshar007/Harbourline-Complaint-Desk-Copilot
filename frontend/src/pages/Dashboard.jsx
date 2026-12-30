import React from "react";
import MetricCard from "../components/MetricCard.jsx";

export default function Dashboard({ overview, health, metrics, onNavigate }) {
  const reliefMeta = metrics?.relief_prediction;
  const bestRelief = reliefMeta?.best_model;
  const reliefAuc = bestRelief ? reliefMeta.models?.[bestRelief]?.test_default_05?.roc_auc : null;
  const clfMeta = metrics?.complaint_classification;
  const ragEval = metrics?.rag_evaluation;
  const safetyEval = metrics?.safety_evaluation;

  const byYear = overview?.by_year || [];
  const byGroup = overview?.by_product_group || [];
  const maxGroupCount = Math.max(...byGroup.map((g) => g.complaints), 1);

  return (
    <div>
      <div className="page-header">
        <div>
          <h2>Harbourline Complaint Desk Overview</h2>
          <p>Live metrics from SQLite, ML models, FAISS indexes, and Responsible AI guardrails.</p>
        </div>
        <button className="btn btn-primary" onClick={() => onNavigate("assistant")}>
          Open AI Assistant
        </button>
      </div>

      <div className="grid grid-4" style={{ marginBottom: 16 }}>
        <MetricCard
          label="Total Complaints"
          value={overview ? overview.total_complaints.toLocaleString() : "..."}
          sub={overview ? `${overview.total_regulations} federal rule sections` : "Loading..."}
        />
        <MetricCard
          label="Overall Relief Rate"
          value={overview ? `${(overview.overall_relief_rate * 100).toFixed(1)}%` : "..."}
          sub="2021–2023 CFPB snapshot"
        />
        <MetricCard
          label="Best Relief ROC-AUC"
          value={reliefAuc !== null && reliefAuc !== undefined ? reliefAuc.toFixed(4) : "Pending"}
          badge={
            reliefMeta
              ? { type: reliefMeta.meets_target ? "low" : "high", text: `${bestRelief} (target ≥ 0.70)` }
              : null
          }
        />
        <MetricCard
          label="Classifier Macro-F1"
          value={clfMeta ? clfMeta.best_macro_f1.toFixed(4) : "Pending"}
          badge={
            clfMeta
              ? { type: clfMeta.meets_target ? "low" : "high", text: `${clfMeta.best_model} (target ≥ 0.75)` }
              : null
          }
        />
      </div>

      <div className="grid grid-4" style={{ marginBottom: 16 }}>
        <MetricCard
          label="RAG Precision@3"
          value={ragEval ? `${ragEval.passed_count}/${ragEval.total}` : "Pending"}
          badge={ragEval ? { type: ragEval.meets_target ? "low" : "high", text: "Target ≥ 8/10" } : null}
        />
        <MetricCard
          label="Safety Tests"
          value={safetyEval ? `${safetyEval.passed_count}/${safetyEval.total}` : "Pending"}
          badge={safetyEval ? { type: safetyEval.meets_target ? "low" : "high", text: "Mandatory refusals" } : null}
        />
        <MetricCard
          label="Temporal Drift Severity"
          value={overview?.drift?.drift_severity ? overview.drift.drift_severity.toUpperCase() : "N/A"}
          sub={overview?.drift ? `PSI: ${overview.drift.product_mix_psi} | ΔRelief: +${overview.drift.relief_rate_delta_pp}pp` : ""}
        />
        <MetricCard
          label="Agent Mode"
          value={health?.llm_configured ? "LLM Tool-Calling" : "Local Router"}
          sub={health ? `DB: ${health.database_ready ? "OK" : "Down"} | Indexes: ${health.regulations_index_ready && health.similar_cases_index_ready ? "OK" : "Missing"}` : ""}
        />
      </div>

      <div className="grid grid-2">
        <div className="card">
          <h3>Relief Rate by Year (Temporal Shift)</h3>
          {byYear.map((row) => (
            <div className="bar-row" key={row.year}>
              <div className="bar-meta">
                <strong>{row.year}</strong>
                <span>{row.complaints.toLocaleString()} complaints · <strong>{(row.relief_rate * 100).toFixed(1)}%</strong> relief</span>
              </div>
              <div className="bar-track">
                <div className="bar-fill" style={{ width: `${Math.min(100, row.relief_rate * 200)}%` }} />
              </div>
            </div>
          ))}
        </div>

        <div className="card">
          <h3>Complaint Volume & Relief by Product Group</h3>
          {byGroup.map((g) => (
            <div className="bar-row" key={g.product_group}>
              <div className="bar-meta">
                <span>{g.product_group}</span>
                <span>{g.complaints.toLocaleString()} ({(g.relief_rate * 100).toFixed(1)}% relief)</span>
              </div>
              <div className="bar-track">
                <div className="bar-fill" style={{ width: `${(g.complaints / maxGroupCount) * 100}%` }} />
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
