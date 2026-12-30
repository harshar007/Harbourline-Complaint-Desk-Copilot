import React from "react";

export default function MetricCard({ label, value, sub, badge }) {
  return (
    <div className="card">
      <div className="metric-label">{label}</div>
      <div className="metric-value">{value}</div>
      <div className="metric-sub">
        {badge ? <span className={`badge badge-${badge.type}`}>{badge.text}</span> : sub}
      </div>
    </div>
  );
}
