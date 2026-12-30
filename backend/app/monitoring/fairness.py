"""Loader for Responsible AI fairness audit artifacts."""

from __future__ import annotations

import json
from typing import Any

from backend.app.core.constants import ARTIFACTS_DIR


def load_fairness_audit() -> dict[str, Any]:
    path = ARTIFACTS_DIR / "reports" / "fairness_audit.json"
    if not path.exists():
        return {"available": False, "by_tag": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    data["available"] = True
    return data
