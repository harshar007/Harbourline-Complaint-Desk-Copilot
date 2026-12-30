# API Documentation — Harbourline Complaint Desk Copilot

Base URL (local): `http://localhost:8000` (Swagger UI: `/docs`, ReDoc: `/redoc`).
Docker frontend proxies `/api/*` → `http://backend:8000/*`.

## Endpoints

### `GET /health`
Returns database readiness, row counts, ML/RAG artifact availability, LLM configuration status, and active `agent_mode`.

### `POST /ask`
Runs the safety guardrails + LangChain tool-calling agent (or deterministic multi-tool router when no LLM API key is configured).

Request:
```json
{
  "question": "Look up complaint 6953891, tell me its product group and how risky it is.",
  "session_id": "analyst-session-1"
}
```

Response:
```json
{
  "answer": "...",
  "tools_called": ["query_data", "classify_complaint", "predict_relief"],
  "tool_traces": [
    {"tool": "query_data", "arguments": {...}, "result_summary": "1 row(s)", "latency_ms": 2.4, "status": "ok"}
  ],
  "sources": ["complaints table", "classifier (...)", "relief model (...) + SHAP"],
  "predictions": {...},
  "execution_time_ms": 48.2,
  "session_id": "analyst-session-1",
  "agent_mode": "deterministic_router",
  "blocked": false,
  "safety_category": null
}
```

### `GET /complaints`
Query params: `product_group`, `year` (2021–2023), `q`, `limit` (1–100), `offset`. Returns PII-masked previews.

### `GET /complaints/{complaint_id}`
Returns the full PII-masked complaint record. `404` if not found.

### `GET /analytics/overview`
Returns total counts, yearly & product-group breakdowns, tag stats, narrative-length buckets, temporal **drift PSI** report, **fairness audit**, and live API latency metrics.

### `GET /models/metrics`
Returns relief prediction evaluation, complaint classifier comparison (`tfidf_logreg`, `pytorch_bilstm`, `distilbert`), Appendix A RAG Precision@3 report, Appendix B safety report, Appendix C multi-tool report, and fairness audit.

### Direct Tool Endpoints
- `POST /tools/predict-relief` (`{ "complaint_id": 6953891 }`)
- `POST /tools/classify` (`{ "narrative": "...", "complaint_id": null }`)
- `POST /tools/search-regulations` (`{ "query": "...", "top_k": 3, "regulation_filter": null }`)
- `POST /tools/similar-cases` (`{ "query_text": "...", "complaint_id": null, "product_group": null, "year": null, "top_k": 3 }`)
- `POST /tools/sql` (`{ "sql": "SELECT COUNT(*) FROM complaints" }`) — rejects all write/unsafe statements with HTTP `400`.
