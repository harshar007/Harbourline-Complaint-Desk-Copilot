import React from "react";

export default function SourceCitation({ sources = [] }) {
  if (!sources.length) return null;
  return (
    <div style={{ marginTop: 10 }}>
      <div className="metric-label" style={{ marginBottom: 4 }}>Sources</div>
      <div className="chip-row" style={{ marginBottom: 0 }}>
        {sources.map((src, idx) => (
          <span key={idx} className="badge badge-info">{src}</span>
        ))}
      </div>
    </div>
  );
}
