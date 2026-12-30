# Architecture & Development Plan — Harbourline Complaint Desk Copilot

## 1. System Overview

Harbourline Complaint Desk Copilot is an end-to-end banking complaint triage and compliance assistant combining:

- **SQL Store** (SQLite for local dev, PostgreSQL for deployment) for cleaned complaints and federal regulations.
- **Machine Learning (`predict_relief`)**: Time-split (train 2021–2022, test 2023) LightGBM/XGBoost model with SHAP explanations and MLflow tracking.
- **Deep Learning / NLP (`classify_complaint`)**: Comparison of TF-IDF + Logistic Regression, PyTorch LSTM, and fine-tuned DistilBERT on the same 2023 test set across 7 product groups.
- **RAG — Regulations (`search_regulations`)**: Chunked eCFR Regulation E, Z, F, and V sections embedded with Sentence Transformers and stored in FAISS.
- **RAG — Similar Cases (`find_similar_cases`)**: Historical complaint narratives embedded in a second FAISS index with `product_group` and `year` metadata filtering and PII masking.
- **Read-Only SQL Tool (`query_data`)**: Strictly validated `SELECT`-only analytics queries over the `complaints` and `regulations` tables.
- **AI Agent**: LangChain tool-calling agent with short-term memory, structured JSON responses, guardrails, and Tool Trace logging.
- **API & Frontend**: FastAPI backend (`/ask`, `/health`, `/complaints/{complaint_id}`, `/analytics/overview`, `/models/metrics`) paired with a React + Vite dashboard.

```text
React + Vite Dashboard
        |
        v  (HTTP/JSON)
FastAPI Backend + Guardrails + Monitoring
        |
        v
LangChain Tool-Calling Agent (Memory + Output Parser + Tool Trace)
   |          |           |            |           |
   v          v           v            v           v
predict_   classify_   search_     find_similar_ query_data
relief     complaint   regulations cases         (SELECT only)
(ML+SHAP)  (DL/NLP)    (FAISS)     (FAISS)       (SQL)
```

## 2. Guardrails & Responsible AI Controls

- No legal advice; never guarantee refunds or outcomes.
- No outbound actions (no emails/messages) and no state mutation on complaints.
- Read-only SQL enforcement (reject `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `ATTACH`, `PRAGMA`, stacked queries, etc.).
- Strict grounding: cite regulation name, section, and excerpt; say when information is not in the corpus.
- Mask personal information (`XXXX` + regex sanitization for emails, phones, SSNs, account numbers).
- Show probability uncertainty and risk band (`Low < 0.25`, `Medium 0.25–<0.50`, `High >= 0.50`).
- Audit fairness across `Older American` and `Servicemember` tags.
- All secrets loaded from environment variables (`.env`), never hard-coded.

## 3. Phased Development Plan

| Phase | Scope | Rubric Weight / Target | Status |
|---|---|---|---|
| 1 | Project structure, constants, docs, dataset inspection script | Setup | In progress |
| 2 | Data cleaning, SQL loading, EDA (5+ findings with charts) | Data cleaning 10%, EDA 10% | Pending |
| 3 | Relief prediction (time split, no leakage, SHAP, MLflow) | 20% (ROC-AUC >= 0.70) | Pending |
| 4 | Complaint classifier (TF-IDF vs LSTM vs DistilBERT) | 15% (macro-F1 >= 0.75) | Pending |
| 5 | Regulation RAG (FAISS, Precision@3 on 10 Appendix Qs) | Part of RAG 15% (>= 8/10) | Pending |
| 6 | Similar-case RAG (FAISS, metadata filter, PII masking) | Part of RAG 15% | Pending |
| 7 | Read-only SQL tool (`query_data`) + SQL validator | Part of Assistant 20% | Pending |
| 8 | LangChain agent, memory, structured output, guardrails | Assistant 20% | Pending |
| 9 | FastAPI service, monitoring, drift & fairness checks | App & MLOps 10% | Pending |
| 10 | React + Vite dashboard with Tool Trace & dark/light theme | Frontend UX | Pending |
| 11 | Full unit, integration, RAG, agent, and 6 safety tests | Quality & Safety | Pending |
| 12 | Docker, Docker Compose, final docs & demo guide | Deployment | Pending |

## 4. Target Directory Layout

See `README.md` for the full directory map. Empty directories contain `.gitkeep` placeholders until their corresponding phase is implemented.
