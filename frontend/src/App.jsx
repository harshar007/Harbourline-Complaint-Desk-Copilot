import React, { useEffect, useState } from "react";
import Sidebar from "./components/Sidebar.jsx";
import Dashboard from "./pages/Dashboard.jsx";
import Assistant from "./pages/Assistant.jsx";
import Complaints from "./pages/Complaints.jsx";
import ToolsWorkbench from "./pages/ToolsWorkbench.jsx";
import Analytics from "./pages/Analytics.jsx";
import ModelMetrics from "./pages/ModelMetrics.jsx";
import { api } from "./services/api.js";

export default function App() {
  const [page, setPage] = useState("dashboard");
  const [theme, setTheme] = useState("light");
  const [health, setHealth] = useState(null);
  const [overview, setOverview] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [apiError, setApiError] = useState("");

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  useEffect(() => {
    Promise.all([api.health(), api.overview(), api.modelMetrics()])
      .then(([h, o, m]) => {
        setHealth(h);
        setOverview(o);
        setMetrics(m);
      })
      .catch((err) => setApiError(`Backend unavailable: ${err.message}`));
  }, []);

  return (
    <div className="layout">
      <Sidebar
        activePage={page}
        onSelect={setPage}
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
        health={health}
      />
      <main className="main-content">
        {apiError && <div className="error-box">{apiError}</div>}
        {page === "dashboard" && (
          <Dashboard overview={overview} health={health} metrics={metrics} onNavigate={setPage} />
        )}
        {page === "assistant" && <Assistant />}
        {page === "complaints" && <Complaints />}
        {page === "tools" && <ToolsWorkbench />}
        {page === "analytics" && <Analytics overview={overview} />}
        {page === "metrics" && <ModelMetrics metrics={metrics} />}
      </main>
    </div>
  );
}
