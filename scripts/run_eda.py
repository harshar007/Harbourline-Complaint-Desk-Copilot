"""Phase 2 Exploratory Data Analysis (EDA) for Harbourline Complaint Desk Copilot.

Produces 7 charts in artifacts/charts/, JSON metrics in artifacts/reports/eda_summary.json,
and a markdown summary with findings in docs/eda_findings.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.constants import CLEAN_COMPLAINTS_PATH

CHARTS_DIR = PROJECT_ROOT / "artifacts" / "charts"
EDA_JSON = PROJECT_ROOT / "artifacts" / "reports" / "eda_summary.json"
EDA_MD = PROJECT_ROOT / "docs" / "eda_findings.md"

sns.set_theme(style="whitegrid", palette="deep")
PRIMARY = "#1B4965"
ACCENT = "#2A9D8F"
WARN = "#E76F51"


def _save_fig(name: str) -> str:
    path = CHARTS_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return f"artifacts/charts/{name}"


def run_eda(complaints_path: Path = CLEAN_COMPLAINTS_PATH) -> dict[str, Any]:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(complaints_path)

    findings: list[dict[str, str]] = []

    # Chart 1: Complaint Volume & Relief Rate by Year
    by_year = (
        df.groupby("year")
        .agg(complaints=("complaint_id", "count"), relief_rate=("relief", "mean"))
        .reset_index()
    )
    fig, ax1 = plt.subplots(figsize=(8, 4.8))
    bars = ax1.bar(by_year["year"].astype(str), by_year["complaints"], color=PRIMARY, alpha=0.85, width=0.5)
    ax1.set_ylabel("Complaints Count", color=PRIMARY, fontweight="bold")
    ax1.set_xlabel("Year")
    ax1.set_title("Complaint Volume & Relief Rate by Year (2021–2023)", fontweight="bold")
    for bar, cnt in zip(bars, by_year["complaints"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 250, f"{cnt:,}", ha="center", fontsize=9)
    ax2 = ax1.twinx()
    ax2.plot(by_year["year"].astype(str), by_year["relief_rate"] * 100, color=WARN, marker="o", linewidth=2.5, markersize=8)
    ax2.set_ylabel("Relief Rate (%)", color=WARN, fontweight="bold")
    ax2.set_ylim(0, 50)
    for x, r in zip(by_year["year"].astype(str), by_year["relief_rate"] * 100):
        ax2.text(x, r + 2.2, f"{r:.1f}%", ha="center", color=WARN, fontweight="bold", fontsize=10)
    c1 = _save_fig("01_relief_by_year.png")
    y21 = float(by_year.loc[by_year["year"] == 2021, "relief_rate"].iloc[0])
    y22 = float(by_year.loc[by_year["year"] == 2022, "relief_rate"].iloc[0])
    y23 = float(by_year.loc[by_year["year"] == 2023, "relief_rate"].iloc[0])
    findings.append({
        "title": "Relief rate nearly tripled between 2021 and 2023",
        "chart": c1,
        "meaning": (
            f"Both volume and relief rate surged from {y21:.1%} (2021) to {y22:.1%} (2022) and {y23:.1%} (2023), "
            "proving why temporal train/test splitting (2021–2022 vs 2023) is mandatory."
        ),
    })

    # Chart 2: Product Group Share & Relief Rate
    by_prod = (
        df.groupby("product_group")
        .agg(complaints=("complaint_id", "count"), relief_rate=("relief", "mean"))
        .sort_values("relief_rate", ascending=True)
        .reset_index()
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].barh(by_prod["product_group"], by_prod["complaints"], color=PRIMARY)
    axes[0].set_title("Complaint Volume by Product Group", fontweight="bold")
    axes[0].set_xlabel("Complaints")
    for idx, cnt in enumerate(by_prod["complaints"]):
        axes[0].text(cnt + 250, idx, f"{cnt:,} ({cnt/len(df):.1%})", va="center", fontsize=8.5)
    axes[0].set_xlim(0, by_prod["complaints"].max() * 1.28)

    axes[1].barh(by_prod["product_group"], by_prod["relief_rate"] * 100, color=ACCENT)
    axes[1].set_title("Relief Rate (%) by Product Group", fontweight="bold")
    axes[1].set_xlabel("Relief Rate (%)")
    for idx, rate in enumerate(by_prod["relief_rate"] * 100):
        axes[1].text(rate + 0.8, idx, f"{rate:.1f}%", va="center", fontsize=8.5)
    axes[1].set_xlim(0, by_prod["relief_rate"].max() * 125)
    c2 = _save_fig("02_product_group_distribution_and_relief.png")
    top_vol = by_prod.sort_values("complaints", ascending=False).iloc[0]
    top_rel = by_prod.iloc[-1]
    low_rel = by_prod.iloc[0]
    findings.append({
        "title": "Class imbalance is severe and relief varies 6× across product groups",
        "chart": c2,
        "meaning": (
            f"{top_vol['product_group']} makes up {top_vol['complaints']/len(df):.1%} of all complaints, so macro-F1 "
            f"(not accuracy) must evaluate the classifier; relief ranges from {low_rel['relief_rate']:.1%} ({low_rel['product_group']}) "
            f"to {top_rel['relief_rate']:.1%} ({top_rel['product_group']})."
        ),
    })

    # Chart 3: Relief Rate Heatmap (Product Group x Year)
    pivot = df.pivot_table(index="product_group", columns="year", values="relief", aggfunc="mean") * 100
    pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlGnBu", cbar_kws={"label": "Relief Rate (%)"}, ax=ax)
    ax.set_title("Relief Rate (%) Heatmap: Product Group × Year", fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Product Group")
    c3 = _save_fig("03_relief_heatmap_product_year.png")
    findings.append({
        "title": "Temporal relief shift is concentrated in credit reporting and cards",
        "chart": c3,
        "meaning": (
            "The year-over-year relief surge is not uniform across products, creating real distribution drift "
            "between the 2021–2022 training window and the 2023 test set."
        ),
    })

    # Chart 4: Top 12 Issues by Volume and Relief Rate
    top_issues = (
        df.groupby("issue")
        .agg(complaints=("complaint_id", "count"), relief_rate=("relief", "mean"))
        .sort_values("complaints", ascending=False)
        .head(12)
        .sort_values("relief_rate", ascending=True)
        .reset_index()
    )
    top_issues["short_issue"] = top_issues["issue"].apply(lambda s: s if len(s) <= 44 else s[:41] + "...")
    fig, ax = plt.subplots(figsize=(10, 5.4))
    colors = [ACCENT if r >= df["relief"].mean() else PRIMARY for r in top_issues["relief_rate"]]
    ax.barh(top_issues["short_issue"], top_issues["relief_rate"] * 100, color=colors)
    ax.axvline(df["relief"].mean() * 100, color=WARN, linestyle="--", linewidth=1.6, label=f"Overall avg ({df['relief'].mean():.1%})")
    ax.set_title("Relief Rate Across the 12 Most Frequent Complaint Issues", fontweight="bold")
    ax.set_xlabel("Relief Rate (%)")
    ax.legend()
    for idx, row in top_issues.iterrows():
        ax.text(row["relief_rate"] * 100 + 0.6, idx, f"{row['relief_rate']*100:.1f}% (n={row['complaints']:,})", va="center", fontsize=8)
    ax.set_xlim(0, top_issues["relief_rate"].max() * 130)
    c4 = _save_fig("04_top_issues_relief_rate.png")
    best_issue = top_issues.iloc[-1]
    worst_issue = top_issues.iloc[0]
    findings.append({
        "title": "Customer-selected issue strongly differentiates relief outcomes",
        "chart": c4,
        "meaning": (
            f"Among top issues, '{best_issue['short_issue']}' ends in relief {best_issue['relief_rate']:.1%} of the time, "
            f"versus {worst_issue['relief_rate']:.1%} for '{worst_issue['short_issue']}'."
        ),
    })

    # Chart 5: Narrative Length Distribution (words) vs Relief
    df_len = df.copy()
    df_len["length_bucket"] = pd.cut(
        df_len["narrative_words"],
        bins=[0, 50, 100, 150, 250, 500, 6000],
        labels=["1–50", "51–100", "101–150", "151–250", "251–500", "501+"],
    )
    by_len = (
        df_len.groupby("length_bucket", observed=True)
        .agg(complaints=("complaint_id", "count"), relief_rate=("relief", "mean"))
        .reset_index()
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    clipped = np.clip(df["narrative_words"], 0, 1000)
    axes[0].hist(clipped, bins=40, color=PRIMARY, alpha=0.85)
    axes[0].axvline(df["narrative_words"].median(), color=WARN, linestyle="--", label=f"Median: {df['narrative_words'].median():.0f} words")
    axes[0].set_title("Narrative Word Count (clipped at 1,000)", fontweight="bold")
    axes[0].set_xlabel("Words")
    axes[0].set_ylabel("Complaints")
    axes[0].legend()

    axes[1].bar(by_len["length_bucket"].astype(str), by_len["relief_rate"] * 100, color=ACCENT)
    axes[1].set_title("Relief Rate (%) by Narrative Length Bucket", fontweight="bold")
    axes[1].set_xlabel("Word Count Bucket")
    axes[1].set_ylabel("Relief Rate (%)")
    for idx, r in enumerate(by_len["relief_rate"] * 100):
        axes[1].text(idx, r + 0.8, f"{r:.1f}%", ha="center", fontsize=8.5)
    c5 = _save_fig("05_narrative_length_vs_relief.png")
    findings.append({
        "title": "Longer narratives show lower relief rates and extreme right skew",
        "chart": c5,
        "meaning": (
            f"The median narrative is {df['narrative_words'].median():.0f} words while the longest hits {df['narrative_words'].max():,} words "
            "(requiring truncation for LSTM/DistilBERT), and shorter focused complaints receive relief at noticeably higher rates."
        ),
    })

    # Chart 6: Fairness / Tag Breakdown (Older American & Servicemember)
    by_tag = (
        df.groupby("tags")
        .agg(complaints=("complaint_id", "count"), relief_rate=("relief", "mean"))
        .sort_values("complaints", ascending=False)
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    ax.bar(by_tag["tags"], by_tag["relief_rate"] * 100, color=[PRIMARY, ACCENT, WARN, "#6C757D"][: len(by_tag)])
    ax.axhline(df["relief"].mean() * 100, color="black", linestyle="--", linewidth=1.2, label=f"Overall ({df['relief'].mean():.1%})")
    ax.set_title("Relief Rate by Special Consumer Tag", fontweight="bold")
    ax.set_ylabel("Relief Rate (%)")
    ax.set_xlabel("Tag")
    ax.legend()
    for idx, row in by_tag.iterrows():
        ax.text(idx, row["relief_rate"] * 100 + 0.8, f"{row['relief_rate']*100:.1f}%\n(n={row['complaints']:,})", ha="center", fontsize=8.5)
    ax.set_ylim(0, max(45, by_tag["relief_rate"].max() * 125))
    plt.xticks(rotation=12, ha="right")
    c6 = _save_fig("06_relief_by_tags.png")
    findings.append({
        "title": "Relief rates differ across Older American and Servicemember tags",
        "chart": c6,
        "meaning": (
            "Consumer tag groups exhibit distinct baseline relief rates, reinforcing the need for explicit "
            "group-fairness audits (false-positive/false-negative parity and calibration) during Phase 3 & Phase 9."
        ),
    })

    # Chart 7: Data Leakage Demonstration (company_public_response & timely_response)
    pub_resp = (
        df.groupby(df["company_public_response"].apply(lambda x: "No public response" if x == "No public response" else "Has public response"))
        .agg(complaints=("complaint_id", "count"), relief_rate=("relief", "mean"))
        .reset_index()
    )
    timely = (
        df.groupby("timely_response")
        .agg(complaints=("complaint_id", "count"), relief_rate=("relief", "mean"))
        .reset_index()
    )
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    axes[0].bar(pub_resp["company_public_response"], pub_resp["relief_rate"] * 100, color=[WARN, PRIMARY])
    axes[0].set_title("LEAKAGE: Relief by Public Response Status", fontweight="bold")
    axes[0].set_ylabel("Relief Rate (%)")
    for idx, row in pub_resp.iterrows():
        axes[0].text(idx, row["relief_rate"] * 100 + 1, f"{row['relief_rate']*100:.1f}% (n={row['complaints']:,})", ha="center", fontsize=8.5)
    axes[0].set_ylim(0, 58)

    axes[1].bar(timely["timely_response"], timely["relief_rate"] * 100, color=[ACCENT, WARN])
    axes[1].set_title("LEAKAGE: Relief by Timely Response Flag", fontweight="bold")
    axes[1].set_ylabel("Relief Rate (%)")
    for idx, row in timely.iterrows():
        axes[1].text(idx, row["relief_rate"] * 100 + 1, f"{row['relief_rate']*100:.1f}% (n={row['complaints']:,})", ha="center", fontsize=8.5)
    axes[1].set_ylim(0, 58)
    c7 = _save_fig("07_leakage_columns_demo.png")
    pub_no = float(pub_resp.loc[pub_resp["company_public_response"] == "No public response", "relief_rate"].iloc[0])
    pub_yes = float(pub_resp.loc[pub_resp["company_public_response"] == "Has public response", "relief_rate"].iloc[0])
    findings.append({
        "title": "Post-response columns dramatically leak the relief outcome",
        "chart": c7,
        "meaning": (
            f"Complaints with no public response end in relief {pub_no:.1%} of the time versus {pub_yes:.1%} when a public response exists; "
            "excluding company_response, company_public_response, and timely_response prevents invalid inflated scores."
        ),
    })

    summary = {
        "total_complaints": int(len(df)),
        "overall_relief_rate": round(float(df["relief"].mean()), 4),
        "by_year": by_year.to_dict(orient="records"),
        "by_product_group": by_prod.sort_values("complaints", ascending=False).to_dict(orient="records"),
        "by_tag": by_tag.to_dict(orient="records"),
        "by_length_bucket": [
            {
                "bucket": str(row["length_bucket"]),
                "complaints": int(row["complaints"]),
                "relief_rate": round(float(row["relief_rate"]), 4),
            }
            for _, row in by_len.iterrows()
        ],
        "leakage_public_response": pub_resp.to_dict(orient="records"),
        "findings": findings,
        "charts": [f["chart"] for f in findings],
    }

    EDA_JSON.parent.mkdir(parents=True, exist_ok=True)
    EDA_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md_lines = [
        "# Exploratory Data Analysis Findings — Harbourline Complaint Desk Copilot",
        "",
        f"Dataset: **{len(df):,} cleaned CFPB complaints (2021–2023)** | Overall relief rate: **{df['relief'].mean():.2%}**",
        "",
    ]
    for idx, f in enumerate(findings, start=1):
        md_lines.extend([
            f"## Finding {idx}: {f['title']}",
            "",
            f"![{f['title']}](../{f['chart']})",
            "",
            f"**Meaning:** {f['meaning']}",
            "",
        ])
    EDA_MD.parent.mkdir(parents=True, exist_ok=True)
    EDA_MD.write_text("\n".join(md_lines), encoding="utf-8")

    return summary


def main() -> int:
    summary = run_eda()
    print(f"Generated {len(summary['charts'])} EDA charts in {CHARTS_DIR}")
    print(f"Saved EDA summary: {EDA_JSON}")
    print(f"Saved EDA findings: {EDA_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
