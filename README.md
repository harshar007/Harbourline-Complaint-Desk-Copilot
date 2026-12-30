# Harbourline Complaint Desk Copilot

AI-powered banking complaint triage and compliance assistant built around the HCL-GUVI final project specification. It combines machine learning (`predict_relief`), deep learning NLP (`classify_complaint`), regulation RAG (`search_regulations`), similar-case RAG (`find_similar_cases`), and read-only SQL analytics (`query_data`) behind a LangChain tool-calling agent, FastAPI backend, and React dashboard.

## Current Status

- **Phase 1 — Project structure and dataset inspection:** Scaffolded and verified.
  - Note: Raw datasets (`complaints_sample.parquet` and `regulations.jsonl`) are **not yet placed** in `data/raw/`. No synthetic data is generated in their place.
- **Phases 2–12:** Planned (not yet implemented).

See [docs/architecture.md](docs/architecture.md) for the full 12-phase plan and [docs/data_dictionary.md](docs/data_dictionary.md) for the schema, leakage rules, and 7-group taxonomy.

## Datasets Setup

Download the official dataset archive linked in `HCL_GUVI_Harbourline_Final_Project.pdf` (page 8):
- https://drive.google.com/file/d/1tCWFq0pwMvCcAHmqbVwT9-OVSJNbCdVO/view?usp=sharing

Extract both files into `data/raw/`:
- `data/raw/complaints_sample.parquet` (30,000 rows, 16 columns, 2021–2023)
- `data/raw/regulations.jsonl` (136 sections across Regulations E, Z, F, and V)

Then run the Phase 1 inspection script:

```powershell
# Using Python 3.12 (via uv)
uv venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install pandas pyarrow
python scripts/inspect_datasets.py
```

## Phase 1 Quick Test

```powershell
python3.12 -m unittest discover -s backend/tests/unit -v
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
