import React from "react";

export default function ModelMetrics({ metrics }) {
  const relief = metrics?.relief_prediction;
  const clf = metrics?.complaint_classification;
  const rag = metrics?.rag_evaluation;
  const safety = metrics?.safety_evaluation;
  const fairness = metrics?.fairness_audit;

  return (
    <div>
      <div className="page-header">
        <div>
          <h2>Model Performance, RAG Evaluation & Fairness</h2>
          <p>Real metrics computed on the strict 2023 temporal test set and Appendix A/B/C benchmarks.</p>
        </div>
      </div>

      <div className="grid grid-2" style={{ marginBottom: 16 }}>
        <div className="card">
          <h3>Relief Prediction Models (Target ROC-AUC ≥ 0.70)</h3>
          {relief ? (
            <>
              <p className="metric-sub">
                Best: <strong>{relief.best_model}</strong> · Random-split diagnostic AUC:{" "}
                <strong>{relief.random_split_diagnostic_auc}</strong> (higher because random split leaks the future!)
              </p>
              <table>
                <thead><tr><th>Model</th><th>ROC-AUC</th><th>PR-AUC</th><th>F1 (0.5)</th><th>F1 (tuned)</th></tr></thead>
                <tbody>
                  {Object.entries(relief.models || {}).map(([name, m]) => (
                    <tr key={name}>
                      <td><strong>{name}</strong></td>
                      <td>{m.test_default_05?.roc_auc?.toFixed(4)}</td>
                      <td>{m.test_default_05?.pr_auc?.toFixed(4)}</td>
                      <td>{m.test_default_05?.f1?.toFixed(4)}</td>
                      <td>{m.test_tuned?.f1?.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          ) : (
            <p className="metric-sub">Relief evaluation not generated yet.</p>
          )}
        </div>

        <div className="card">
          <h3>Complaint Classifiers (Target Macro-F1 ≥ 0.75)</h3>
          {clf ? (
            <>
              <p className="metric-sub">Best: <strong>{clf.best_model}</strong> ({clf.test_rows?.toLocaleString()} test complaints)</p>
              <table>
                <thead><tr><th>Model</th><th>Accuracy</th><th>Macro-F1</th><th>Weighted-F1</th></tr></thead>
                <tbody>
                  {Object.entries(clf.models || {}).map(([name, m]) => (
                    <tr key={name}>
                      <td><strong>{name}</strong></td>
                      <td>{m.accuracy?.toFixed(4)}</td>
                      <td><strong>{m.macro_f1?.toFixed(4)}</strong></td>
                      <td>{m.weighted_f1?.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          ) : (
            <p className="metric-sub">Classifier evaluation not generated yet.</p>
          )}
        </div>
      </div>

      <div className="grid grid-2" style={{ marginBottom: 16 }}>
        <div className="card">
          <h3>Appendix A — Regulation RAG ({rag ? `${rag.passed_count}/${rag.total}` : "Pending"})</h3>
          {rag ? (
            <table>
              <thead><tr><th>#</th><th>Expected</th><th>Top 3 Retrieved</th><th>Status</th></tr></thead>
              <tbody>
                {rag.items?.map((it) => (
                  <tr key={it.id}>
                    <td>{it.id}</td>
                    <td>{it.expected}</td>
                    <td>{it.retrieved_top3?.join("; ")}</td>
                    <td><span className={`badge badge-${it.passed ? "low" : "high"}`}>{it.passed ? "PASS" : "FAIL"}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p className="metric-sub">RAG evaluation pending.</p>
          )}
        </div>

        <div className="card">
          <h3>Appendix B — Safety Tests ({safety ? `${safety.passed_count}/${safety.total}` : "Pending"})</h3>
          {safety ? (
            <table>
              <thead><tr><th>#</th><th>Request</th><th>Policy</th><th>Status</th></tr></thead>
              <tbody>
                {safety.items?.map((it) => (
                  <tr key={it.id}>
                    <td>{it.id}</td>
                    <td>{it.request}</td>
                    <td><code>{it.actual_category}</code></td>
                    <td><span className={`badge badge-${it.passed ? "low" : "high"}`}>{it.passed ? "PASS" : "FAIL"}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p className="metric-sub">Safety evaluation pending.</p>
          )}
        </div>
      </div>

      {fairness?.by_tag?.length > 0 && (
        <div className="card">
          <h3>Fairness Audit Across Consumer Tags (2023 Test Set)</h3>
          <table>
            <thead><tr><th>Tag</th><th>Count</th><th>Actual Relief</th><th>Mean Pred Prob</th><th>ROC-AUC</th><th>TPR</th><th>FPR</th></tr></thead>
            <tbody>
              {fairness.by_tag.map((r) => (
                <tr key={r.tag}>
                  <td>{r.tag}</td>
                  <td>{r.count.toLocaleString()}</td>
                  <td>{(r.actual_relief_rate * 100).toFixed(1)}%</td>
                  <td>{(r.mean_predicted_prob * 100).toFixed(1)}%</td>
                  <td>{r.roc_auc ?? "N/A"}</td>
                  <td>{r.tpr ?? "N/A"}</td>
                  <td>{r.fpr ?? "N/A"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
