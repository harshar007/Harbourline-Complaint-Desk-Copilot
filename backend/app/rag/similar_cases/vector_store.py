"""FAISS vector store builder for historical complaints (with metadata & PII masking)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import faiss
import pandas as pd

from backend.app.core.constants import CLEAN_COMPLAINTS_PATH, VECTOR_STORES_DIR
from backend.app.guardrails.privacy import truncate_and_mask
from backend.app.rag.similar_cases.embeddings import DEFAULT_EMBEDDING_MODEL, embed_texts
from backend.app.rag.similar_cases.preprocessing import prepare_case_text

DEFAULT_SIMILAR_CASES_INDEX_DIR = VECTOR_STORES_DIR / "similar_cases"


def build_similar_cases_index(
    *,
    complaints_path: Path = CLEAN_COMPLAINTS_PATH,
    index_dir: Path = DEFAULT_SIMILAR_CASES_INDEX_DIR,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Embed all cleaned complaints and store FAISS IndexFlatIP + masked metadata."""
    df = pd.read_parquet(complaints_path)
    texts = [prepare_case_text(n, max_words=180) for n in df["narrative"].tolist()]
    print(f"[CasesRAG] Embedding {len(texts):,} historical complaints (batch_size={batch_size})...")
    vectors = embed_texts(texts, model_name=model_name, batch_size=batch_size, show_progress_bar=False)

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    metadata = []
    for row in df.itertuples(index=False):
        metadata.append(
            {
                "complaint_id": int(row.complaint_id),
                "year": int(row.year),
                "date_received": str(row.date_received),
                "product_group": str(row.product_group),
                "issue": str(row.issue),
                "sub_issue": str(row.sub_issue),
                "company": str(row.company),
                "company_response": str(row.company_response),
                "relief": int(row.relief),
                "narrative_excerpt": truncate_and_mask(str(row.narrative), max_chars=260),
            }
        )

    index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_dir / "index.faiss"))
    (index_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
    manifest = {
        "model_name": model_name,
        "cases_count": len(metadata),
        "embedding_dim": int(vectors.shape[1]),
    }
    (index_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[CasesRAG] Saved index to {index_dir} ({len(metadata):,} vectors, dim={vectors.shape[1]})")
    return manifest
