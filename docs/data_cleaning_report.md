# Data Cleaning Report — Harbourline Complaint Desk Copilot

Generated automatically by `scripts/prepare_data.py` from the real CFPB and eCFR datasets.

## Summary

- **Complaints:** 30,000 rows × 16 cols → **30,000 rows × 20 cols**
- **Null values remaining:** `0`
- **Duplicate IDs / narratives remaining:** `0` / `194`
- **Temporal split:** Train (2021–2022) = **16,508** | Test (2023) = **13,492**
- **Overall relief rate:** **29.97%**
- **Regulations:** **136 sections** ({'Regulation E': 27, 'Regulation F': 15, 'Regulation V': 36, 'Regulation Z': 58})

## Product Group Counts (14 Raw → 7 Canonical Groups)

| Product Group | Complaints |
|---|---|
| Credit reporting | 19,322 |
| Debt collection | 3,160 |
| Credit or prepaid card | 2,285 |
| Bank account | 1,956 |
| Loans and other | 1,263 |
| Mortgage | 1,190 |
| Money transfer | 824 |

## Cleaning Steps & Rationale

| # | Fix | Details | Why | Rows Affected |
|---|---|---|---|---|
| 1 | Deduplication check | Checked complaint_id duplicates (0) and narrative duplicates (0); removed any duplicates found. | Prevent duplicate cases from skewing counts, train/test splits, or similarity search. | 0 |
| 2 | Drop constant column(s) | Dropped ['submitted_via'] (single unique value 'Web' across all 30,000 rows). | Zero-variance columns provide no signal for EDA, ML, or NLP. | 0 |
| 3 | Parse dates & add temporal split | Standardized date_received to ISO YYYY-MM-DD (0 invalid). Added year, month, day_of_week, and split (train 2021-2022: 16,508; test 2023: 13,492). | Relief rate shifts sharply over time (13% -> 31% -> 37%); a strict time split prevents future leakage. | 30,000 |
| 4 | Normalize whitespace in text fields | Trimmed and collapsed repeated whitespace across categorical fields and narrative (16,693 narratives normalized). Raw exact narrative duplicates=0; after whitespace collapsing, 194 distinct complaint_ids share identical text (e.g., same consumer letter filed to multiple credit bureaus) and were retained to preserve all 30,000 complaint records. | Avoid inconsistent token/category splits while keeping CFPB XXXX masking and distinct complaint outcomes intact. | 16,693 |
| 5 | Map 14 products to 7 product groups | Created canonical product_group column covering all 7 groups with 0 unmapped values. | Consolidates renamed CFPB labels and small loan categories per specification. | 30,000 |
| 6 | Fill missing categorical values | Replaced missing/blank values with explicit placeholders: {'sub_issue': 2418, 'state': 118, 'tags': 26354, 'company_public_response': 13960}. | Keeps rows usable for SQL grouping, EDA, and ML categorical encoders without dropping legitimate complaints. | 42,850 |
| 7 | Validate target & narrative word count | Verified relief matches company_response (0 mismatches). Aligned narrative_words to whitespace-normalized token count (0 rows updated). | Ensures exact label integrity and consistent text-length features. | 0 |
| 8 | Tag post-response leakage columns | Retained ['company_response', 'company_public_response', 'timely_response'] in SQL/cleaned table ONLY for outcome display, EDA leakage verification, and auditing. Strictly banned from ML/DL feature matrices. | company_response defines the target; company_public_response and timely_response are filled after the reply. | 0 |
| 9 | Normalize regulations text & check uniqueness | Loaded 136 regulation sections, deduplicated (0 duplicates), normalized whitespace on 0 sections, and computed word_count. | Provides clean, deduplicated chunks and metadata for SQL lookups and FAISS RAG indexing. | 0 |

## Data Leakage Governance

- **Excluded from ALL ML/DL feature pipelines:** `company_response`, `company_public_response`, `timely_response`.
- **Dropped completely:** `submitted_via` (constant `'Web'`).
- **Identifier only:** `complaint_id`.
- **Preserved in SQL only for display/auditing:** `company_response` (for showing similar-case outcomes), `company_public_response` (for EDA leakage proof), `timely_response`.
