import React from "react";

export default function RiskBadge({ band, probabilityPct }) {
  const norm = (band || "").toLowerCase();
  const cls = norm === "high" ? "high" : norm === "medium" ? "medium" : "low";
  return (
    <span className={`badge badge-${cls}`}>
      {band || "Unknown"}
      {probabilityPct !== undefined && probabilityPct !== null ? ` · ${probabilityPct}%` : ""}
    </span>
  );
}
