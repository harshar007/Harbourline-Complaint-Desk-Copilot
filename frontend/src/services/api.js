const API_BASE = import.meta.env.VITE_API_URL || "/api";

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

export const api = {
  health: () => request("/health"),
  overview: () => request("/analytics/overview"),
  modelMetrics: () => request("/models/metrics"),
  ask: (question, session_id) =>
    request("/ask", {
      method: "POST",
      body: JSON.stringify({ question, session_id }),
    }),
  listComplaints: (params = {}) => {
    const qs = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => {
      if (v !== undefined && v !== null && String(v).trim() !== "") qs.set(k, v);
    });
    return request(`/complaints?${qs.toString()}`);
  },
  getComplaint: (id) => request(`/complaints/${id}`),
  predictRelief: (complaint_id) =>
    request("/tools/predict-relief", {
      method: "POST",
      body: JSON.stringify({ complaint_id: Number(complaint_id) }),
    }),
  classify: (payload) =>
    request("/tools/classify", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  searchRegulations: (payload) =>
    request("/tools/search-regulations", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  similarCases: (payload) =>
    request("/tools/similar-cases", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  runSql: (sql) =>
    request("/tools/sql", {
      method: "POST",
      body: JSON.stringify({ sql }),
    }),
};
