# Harbourline Complaint Desk Copilot

AI-powered banking complaint triage and compliance assistant built around the HCL-GUVI final project specification. It combines machine learning (`predict_relief`), deep learning NLP (`classify_complaint`), regulation RAG (`search_regulations`), similar-case RAG (`find_similar_cases`), and read-only SQL analytics (`query_data`) behind a LangChain tool-calling agent, FastAPI backend, and React dashboard.

## Current Status

- **Phase 1 — Project structure and dataset inspection:** Complete (`8/8` unit tests passed; real datasets verified: `30,000 × 16` complaints and `136` regulation sections).
- **Phase 2 — Data cleaning, SQL loading, and EDA:** Complete (`complaints_cleaned.parquet`, `regulations_cleaned.jsonl`, SQLite `harbourline.db`, cleaning report, and 7 EDA charts/findings).
- **Phases 3–12:** Planned (not yet implemented).

See [docs/architecture.md](docs/architecture.md) for the full 12-phase plan, [docs/data_dictionary.md](docs/data_dictionary.md) for the schema/leakage rules, [docs/data_cleaning_report.md](docs/data_cleaning_report.md) for every cleaning fix, and [docs/eda_findings.md](docs/eda_findings.md) for all 7 EDA findings with charts.

## Quick Commands

```powershell
# Re-run Phase 1 & 2 pipeline
.venv\Scripts\python.exe scripts/inspect_datasets.py --report-out artifacts/reports/dataset_inspection.json
.venv\Scripts\python.exe scripts/prepare_data.py
.venv\Scripts\python.exe scripts/initialize_database.py
.venv\Scripts\python.exe scripts/run_eda.py

# Run test suite
.venv\Scripts\python.exe -m pytest backend/tests/unit -v
```

## Project Structure

```text
Harbourline Complaint Desk Copilot/
├── backend/
│   ├── app/
│   │   ├── api/{routes,schemas}/
│   │   ├── core/constants.py        # Phase 1
│   │   ├── database/{repositories,migrations}/
│   │   ├── services/
│   │   ├── ml/{relief_prediction,complaint_classification}/
│   │   ├── rag/{regulations,similar_cases}/
│   │   ├── agent/tools/
│   │   ├── guardrails/
│   │   └── monitoring/
│   ├── tests/{unit,integration,safety,rag}/
│   └── requirements.txt
├── frontend/{public,src/{components,pages,services,hooks,utils,styles}}/
├── data/{raw,processed,databases,vector_stores/{regulations,similar_cases}}/
├── notebooks/
├── artifacts/{models/{relief_prediction,complaint_classifier},reports,charts,evaluation}/
├── mlruns/
├── docs/{architecture.md,data_dictionary.md}
├── scripts/inspect_datasets.py      # Phase 1
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Evaluation Targets (HCL-GUVI Rubric)

| Component | Weight | Target |
|---|---|---|
| Data cleaning | 10% | 30,000 complaints, 136 sections, 7 product groups, documented fixes |
| EDA | 10% | 5+ findings with charts, including relief by year |
| Relief prediction | 20% | Train 2021–2022 / test 2023, no leakage, ROC-AUC >= 0.70, SHAP |
| Complaint classification | 15% | TF-IDF vs LSTM vs DistilBERT on 2023 test set, macro-F1 >= 0.75 |
| Regulation & case RAG | 15% | Precision@3 >= 8/10 on Appendix questions with source citations |
| AI assistant & safety | 20% | Correct tool selection, citations, 6/6 safety tests pass |
| App & MLOps | 10% | FastAPI + Docker + MLflow runs + Responsible AI note + demo |

## Commit-Ready Phase 1

```powershell
git init
git add .
git commit -m "chore(phase-1): scaffold project structure, constants, docs, and dataset inspector"
```
