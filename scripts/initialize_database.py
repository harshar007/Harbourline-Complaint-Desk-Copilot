"""Load cleaned complaints and regulations into the SQL database (SQLite/PostgreSQL)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.constants import (
    CLEAN_COMPLAINTS_PATH,
    CLEAN_REGULATIONS_PATH,
)
from backend.app.database.connection import Base, create_db_engine, get_db_session
from backend.app.database.models import Complaint, Regulation


def initialize_database(
    *,
    database_url: str | None = None,
    complaints_path: Path = CLEAN_COMPLAINTS_PATH,
    regulations_path: Path = CLEAN_REGULATIONS_PATH,
    reset: bool = True,
    batch_size: int = 2000,
) -> dict[str, int]:
    """Create tables and bulk-load cleaned datasets into SQL."""
    if not complaints_path.exists() or not regulations_path.exists():
        raise FileNotFoundError(
            "Cleaned datasets not found. Run `python scripts/prepare_data.py` first."
        )

    engine = create_db_engine(database_url)
    if reset:
        Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)

    complaints_df = pd.read_parquet(complaints_path)
    complaint_records = complaints_df.to_dict(orient="records")

    regulation_records: list[dict] = []
    with regulations_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                regulation_records.append(json.loads(stripped))

    with get_db_session(engine) as session:
        if not reset:
            session.execute(text("DELETE FROM complaints"))
            session.execute(text("DELETE FROM regulations"))

        for start in range(0, len(complaint_records), batch_size):
            session.bulk_insert_mappings(Complaint, complaint_records[start : start + batch_size])
        session.bulk_insert_mappings(Regulation, regulation_records)

    with engine.connect() as conn:
        c_count = int(conn.execute(text("SELECT COUNT(*) FROM complaints")).scalar_one())
        r_count = int(conn.execute(text("SELECT COUNT(*) FROM regulations")).scalar_one())

    return {"complaints": c_count, "regulations": r_count}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Initialize Harbourline SQL database.")
    parser.add_argument("--database-url", type=str, default=None)
    parser.add_argument("--no-reset", action="store_true")
    args = parser.parse_args(argv)

    counts = initialize_database(database_url=args.database_url, reset=not args.no_reset)
    print(json.dumps({"status": "ok", "loaded_rows": counts}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
