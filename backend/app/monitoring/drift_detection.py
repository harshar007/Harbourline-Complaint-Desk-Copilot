"""Data drift check comparing 2021–2022 training window against 2023 test window."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_drift_report(df: pd.DataFrame) -> dict[str, Any]:
    """Check year-over-year drift in product mix (PSI) and relief rate."""
    train = df.loc[df["year"].isin([2021, 2022])]
    test = df.loc[df["year"] == 2023]

    train_dist = train["product_group"].value_counts(normalize=True)
    test_dist = test["product_group"].value_counts(normalize=True)
    groups = sorted(set(train_dist.index) | set(test_dist.index))

    eps = 1e-6
    psi = 0.0
    product_drift: list[dict[str, Any]] = []
    for g in groups:
        p_tr = float(train_dist.get(g, 0.0)) + eps
        p_te = float(test_dist.get(g, 0.0)) + eps
        psi_part = (p_te - p_tr) * np.log(p_te / p_tr)
        psi += float(psi_part)
        product_drift.append({
            "product_group": g,
            "train_share": round(float(train_dist.get(g, 0.0)), 4),
            "test_share": round(float(test_dist.get(g, 0.0)), 4),
            "delta_pp": round((float(test_dist.get(g, 0.0)) - float(train_dist.get(g, 0.0))) * 100, 2),
            "psi_component": round(float(psi_part), 4),
        })

    train_relief = float(train["relief"].mean())
    test_relief = float(test["relief"].mean())
    relief_delta_pp = round((test_relief - train_relief) * 100, 2)

    severity = "low"
    if psi >= 0.20 or abs(relief_delta_pp) >= 10:
        severity = "high"
    elif psi >= 0.10 or abs(relief_delta_pp) >= 5:
        severity = "moderate"

    return {
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "product_mix_psi": round(psi, 4),
        "train_relief_rate": round(train_relief, 4),
        "test_relief_rate": round(test_relief, 4),
        "relief_rate_delta_pp": relief_delta_pp,
        "drift_severity": severity,
        "by_product_group": product_drift,
    }
