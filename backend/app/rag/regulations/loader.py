"""Loader for cleaned eCFR banking regulations (Regulations E, Z, F, and V)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend.app.core.constants import CLEAN_REGULATIONS_PATH


def load_regulations(path: Path = CLEAN_REGULATIONS_PATH) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows
