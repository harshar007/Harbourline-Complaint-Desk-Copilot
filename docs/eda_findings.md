# Exploratory Data Analysis Findings — Harbourline Complaint Desk Copilot

Dataset: **30,000 cleaned CFPB complaints (2021–2023)** | Overall relief rate: **29.97%**

## Finding 1: Relief rate nearly tripled between 2021 and 2023

![Relief rate nearly tripled between 2021 and 2023](../artifacts/charts/01_relief_by_year.png)

**Meaning:** Both volume and relief rate surged from 13.0% (2021) to 30.8% (2022) and 37.2% (2023), proving why temporal train/test splitting (2021–2022 vs 2023) is mandatory.

## Finding 2: Class imbalance is severe and relief varies 6× across product groups

![Class imbalance is severe and relief varies 6× across product groups](../artifacts/charts/02_product_group_distribution_and_relief.png)

**Meaning:** Credit reporting makes up 64.4% of all complaints, so macro-F1 (not accuracy) must evaluate the classifier; relief ranges from 6.3% (Mortgage) to 36.7% (Credit reporting).

## Finding 3: Temporal relief shift is concentrated in credit reporting and cards

![Temporal relief shift is concentrated in credit reporting and cards](../artifacts/charts/03_relief_heatmap_product_year.png)

**Meaning:** The year-over-year relief surge is not uniform across products, creating real distribution drift between the 2021–2022 training window and the 2023 test set.

## Finding 4: Customer-selected issue strongly differentiates relief outcomes

![Customer-selected issue strongly differentiates relief outcomes](../artifacts/charts/04_top_issues_relief_rate.png)

**Meaning:** Among top issues, 'Problem with a company's investigation in...' ends in relief 54.7% of the time, versus 6.2% for 'Trouble during payment process'.

## Finding 5: Longer narratives show lower relief rates and extreme right skew

![Longer narratives show lower relief rates and extreme right skew](../artifacts/charts/05_narrative_length_vs_relief.png)

**Meaning:** The median narrative is 126 words while the longest hits 5,687 words (requiring truncation for LSTM/DistilBERT), and shorter focused complaints receive relief at noticeably higher rates.

## Finding 6: Relief rates differ across Older American and Servicemember tags

![Relief rates differ across Older American and Servicemember tags](../artifacts/charts/06_relief_by_tags.png)

**Meaning:** Consumer tag groups exhibit distinct baseline relief rates, reinforcing the need for explicit group-fairness audits (false-positive/false-negative parity and calibration) during Phase 3 & Phase 9.

## Finding 7: Post-response columns dramatically leak the relief outcome

![Post-response columns dramatically leak the relief outcome](../artifacts/charts/07_leakage_columns_demo.png)

**Meaning:** Complaints with no public response end in relief 15.5% of the time versus 42.6% when a public response exists; excluding company_response, company_public_response, and timely_response prevents invalid inflated scores.
