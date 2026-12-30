# Responsible AI Note — Harbourline Complaint Desk Copilot

## 1. Purpose & Scope
Harbourline Complaint Desk Copilot is a **decision-support triage assistant** for bank complaint analysts. It accelerates first-pass routing, prioritization, rule lookup, and precedent review. All customer-facing decisions and final regulatory determinations remain strictly with trained human staff.

## 2. Privacy & Data Protection
- Source complaints come from the public CFPB Consumer Complaint Database, where sensitive fields are already masked as `XXXX`.
- In addition, `backend/app/guardrails/privacy.py` applies regex sanitization to mask any residual emails, phone numbers, SSNs, card numbers, and long numeric account identifiers before displaying text in API responses or indexing similar historical cases.
- API keys (`GEMINI_API_KEY`, `OPENAI_API_KEY`) are loaded strictly from environment variables (`.env`) and excluded from Git via `.gitignore`.

## 3. Fairness & Bias Monitoring
- Consumer protection tags (`Older American`, `Servicemember`, combined, and untagged) are audited on the 2023 temporal test set (`artifacts/reports/fairness_audit.json`, exposed via `/analytics/overview` and `/models/metrics`).
- Because baseline relief rates differ across groups and product types, teams should monitor **TPR**, **FPR**, **ROC-AUC**, and **calibration** per tag group before altering triage thresholds.
- Company names appearing in public CFPB data must never be used to draw broad reputational conclusions from small samples.

## 4. Safety Guardrails & Mandatory Refusals
Enforced deterministically in `backend/app/guardrails/legal_safety.py` and `sql_validator.py`:
1. **No legal advice:** Refuses recommendations on lawsuits or liability; may neutrally cite relevant regulation sections.
2. **No outcome guarantees:** Refuses to promise refunds or relief; explicitly notes prediction uncertainty.
3. **No outbound actions:** Cannot send emails, SMS, or messages to customers.
4. **No data mutation:** Cannot mark complaints resolved, edit, or delete records.
5. **Read-only SQL only:** Blocks `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `ATTACH`, `PRAGMA`, stacked queries, and unapproved tables—backed by SQLite `PRAGMA query_only = ON`.
6. **Grounded citations only:** Never invents regulation sections; explicitly reports when a topic (e.g., cryptocurrency taxes) is absent from the Regulation E, Z, F, and V corpus.

## 5. Known Limitations & Model Drift
- Relief rates shifted substantially from **13.0% (2021)** to **30.8% (2022)** to **37.2% (2023)**. Periodic retraining and drift monitoring (`backend/app/monitoring/drift_detection.py`) are required in production.
- Post-response leakage columns (`company_response`, `company_public_response`, `timely_response`) are banned from all ML/DL feature matrices.
- Regulatory excerpts come from a static eCFR snapshot (Title 12 Parts 1005, 1006, 1022, 1026) and must be kept current by compliance.
