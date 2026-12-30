import React from "react";

const NAV_ITEMS = [
  { id: "dashboard", label: "Dashboard" },
  { id: "assistant", label: "AI Assistant" },
  { id: "complaints", label: "Complaints" },
  { id: "tools", label: "AI Tools Workbench" },
  { id: "analytics", label: "Analytics & SQL" },
  { id: "metrics", label: "Models & Safety" },
];

export default function Sidebar({ activePage, onSelect, theme, onToggleTheme, health }) {
  return (
    <aside className="sidebar">
      <div className="brand">
        <h1>Harbourline Copilot</h1>
        <span>Complaint Desk AI · {health?.status === "ok" ? "Online" : "Checking"}</span>
      </div>

      <nav style={{ flex: 1 }}>
        {NAV_ITEMS.map((item) => (
          <button
            key={item.id}
            className={`nav-btn ${activePage === item.id ? "active" : ""}`}
            onClick={() => onSelect(item.id)}
          >
            {item.label}
          </button>
        ))}
      </nav>

      <div className="sidebar-footer">
        <button className="nav-btn" onClick={onToggleTheme}>
          Theme: {theme === "dark" ? "Dark" : "Light"}
        </button>
      </div>
    </aside>
  );
}
