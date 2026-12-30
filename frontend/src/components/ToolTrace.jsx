import React from "react";

export default function ToolTrace({ traces = [], executionMs, agentMode }) {
  return (
    <div className="card">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
        <h3 style={{ margin: 0 }}>Tool Trace</h3>
        {executionMs !== undefined && <span className="badge badge-info">{executionMs} ms</span>}
      </div>
      {agentMode && (
        <div className="metric-sub" style={{ marginBottom: 10 }}>
          Mode: <strong>{agentMode}</strong>
        </div>
      )}
      {!traces.length ? (
        <p className="metric-sub">Ask a question to inspect each tool invocation, inputs, result summary, and latency.</p>
      ) : (
        traces.map((t, i) => (
          <div key={i} className="trace-item">
            <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
              <strong>{i + 1}. {t.tool}</strong>
              <span className={`badge badge-${t.status === "ok" ? "low" : t.status === "blocked" ? "high" : "medium"}`}>
                {t.status} · {t.latency_ms} ms
              </span>
            </div>
            <div className="metric-sub" style={{ wordBreak: "break-word" }}>
              <strong>Summary:</strong> {t.result_summary}
            </div>
            <div className="metric-sub" style={{ wordBreak: "break-word", marginTop: 2 }}>
              <strong>Args:</strong> <code>{JSON.stringify(t.arguments)}</code>
            </div>
          </div>
        ))
      )}
    </div>
  );
}
