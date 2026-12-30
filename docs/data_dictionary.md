# Data Dictionary — Harbourline Complaint Desk Copilot

Source specification: `HCL_GUVI_Harbourline_Final_Project.pdf`.

## 1. Complaints Dataset (`data/raw/complaints_sample.parquet`)

- **Expected size:** 30,000 rows, 16 columns
- **Date range:** 2021–2023 (CFPB Consumer Complaint Database snapshot; narratives masked with `XXXX`)
- **Train/Test split:** Train on 2021–2022, test on 2023 (strict temporal split)

| Column | Meaning | Allowed in Relief Model? | Notes |
|---|---|---|---|
| `complaint_id` | Unique complaint identifier | No (ID only) | Primary key in SQL |
| `date_received` | Date CFPB received the complaint | Yes | Used for time split & date features |
| `product` | Raw CFPB product name (14 values) | Yes | Mapped to 7 `product_group` values |
| `sub_product` | Sub-product chosen by customer | Yes | Known at filing |
| `issue` | Primary issue chosen by customer | Yes | Known at filing |
| `sub_issue` | Secondary issue chosen by customer | Yes | Known at filing |
| `narrative` | Customer complaint text (`XXXX` masked) | Yes | Input for NLP classifier & TF-IDF/RAG |
| `company` | Company name (real public CFPB name) | Yes | Do not draw conclusions from small samples |
| `state` | US state code | Yes | Known at filing |
| `tags` | Special tag (`Older American`, `Servicemember`, etc.) | Yes | Also audited for fairness |
| `submitted_via` | Submission channel | Drop | Constant value (`"Web"`) |
| `company_response` | Final company response | **No (Leakage)** | Source of `relief` target |
| `company_public_response` | Optional public response | **No (Leakage)** | Filled after reply (leaks outcome) |
| `timely_response` | Whether company replied on time | **No (Leakage)** | Known only after reply |
| `relief` | Target: `1` if monetary/non-monetary relief, else `0` | Target only | Prediction label |
| `narrative_words` | Word count of `narrative` | Yes | Known at filing |

### Product Group Mapping (14 Raw Products → 7 Groups)

| Canonical `product_group` | Raw `product` Values |
|---|---|
| `Credit reporting` | `Credit reporting, credit repair services, or other personal consumer reports`; `Credit reporting or other personal consumer reports` |
| `Debt collection` | `Debt collection` |
| `Bank account` | `Checking or savings account` |
| `Credit or prepaid card` | `Credit card or prepaid card`; `Credit card`; `Prepaid card` |
| `Mortgage` | `Mortgage` |
| `Money transfer` | `Money transfer, virtual currency, or money service` |
| `Loans and other` | `Vehicle loan or lease`; `Student loan`; `Payday loan, title loan, or personal loan`; `Payday loan, title loan, personal loan, or advance loan`; `Debt or credit management` |

## 2. Regulations Dataset (`data/raw/regulations.jsonl`)

- **Expected size:** 136 sections (JSON Lines, one section per row)
- **Source:** US Code of Federal Regulations (eCFR), Title 12
  - Regulation E (Part 1005): 27 sections
  - Regulation Z (Part 1026): 58 sections
  - Regulation F (Part 1006): 15 sections
  - Regulation V (Part 1022): 36 sections

| Column | Meaning |
|---|---|
| `regulation` | Regulation name (e.g. `Regulation E`) |
| `part` | CFR part (e.g. `Part 1005`) |
| `section` | Section number (e.g. `§1005.11`) |
| `heading` | Section heading |
| `text` | Full regulatory text of the section |
