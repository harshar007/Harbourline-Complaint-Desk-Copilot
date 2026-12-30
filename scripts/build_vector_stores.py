"""Build both FAISS vector stores (regulations + similar historical complaints)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.rag.regulations.vector_store import build_regulations_index
from backend.app.rag.similar_cases.vector_store import build_similar_cases_index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Harbourline FAISS vector stores.")
    parser.add_argument("--only", choices=["all", "regulations", "similar_cases"], default="all")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args(argv)

    output = {}
    if args.only in ("all", "regulations"):
        output["regulations"] = build_regulations_index()
    if args.only in ("all", "similar_cases"):
        output["similar_cases"] = build_similar_cases_index(batch_size=args.batch_size)

    print(json.dumps({"status": "ok", "indexes": output}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
