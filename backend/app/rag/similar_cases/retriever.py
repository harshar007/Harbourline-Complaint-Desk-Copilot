"""Metadata-filtered FAISS retriever for similar historical complaints."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import faiss

from backend.app.core.constants import VECTOR_STORES_DIR
from backend.app.core.exceptions import ArtifactMissingError
from backend.app.rag.similar_cases.embeddings import DEFAULT_EMBEDDING_MODEL, embed_texts
from backend.app.rag.similar_cases.preprocessing import prepare_case_text

DEFAULT_SIMILAR_CASES_INDEX_DIR = VECTOR_STORES_DIR / "similar_cases"


class SimilarCaseRetriever:
    """Finds similar past complaints with product_group and year filters and PII masking."""

    def __init__(self, index_dir: Path = DEFAULT_SIMILAR_CASES_INDEX_DIR) -> None:
        index_path = index_dir / "index.faiss"
        meta_path = index_dir / "metadata.json"
        manifest_path = index_dir / "manifest.json"
        if not index_path.exists() or not meta_path.exists():
            raise ArtifactMissingError(
                f"Similar cases FAISS index not found in {index_dir}. Run scripts/build_vector_stores.py."
            )
        self.index = faiss.read_index(str(index_path))
        self.metadata: list[dict[str, Any]] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.id_to_row = {int(m["complaint_id"]): m for m in self.metadata}
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        self.model_name = manifest.get("model_name", DEFAULT_EMBEDDING_MODEL)

    def search(
        self,
        query_text: str,
        *,
        top_k: int = 3,
        product_group: str | None = None,
        year: int | None = None,
        exclude_complaint_id: int | None = None,
    ) -> list[dict[str, Any]]:
        clean = prepare_case_text(query_text, max_words=180)
        if not clean:
            return []

        q_vec = embed_texts([clean], model_name=self.model_name, batch_size=1)
        # Search a wider pool when filters are applied
        pool_size = min(len(self.metadata), 250 if (product_group or year) else 40)
        scores, indices = self.index.search(q_vec, pool_size)

        results: list[dict[str, Any]] = []
        seen_excerpts: set[str] = set()
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            item = self.metadata[int(idx)]
            if exclude_complaint_id is not None and int(item["complaint_id"]) == int(exclude_complaint_id):
                continue
            if product_group and item["product_group"].lower() != product_group.lower():
                continue
            if year is not None and int(item["year"]) != int(year):
                continue
            # Deduplicate identical copy-pasted bureau template letters
            norm_excerpt = item["narrative_excerpt"][:120].lower()
            if norm_excerpt in seen_excerpts:
                continue
            seen_excerpts.add(norm_excerpt)
            results.append({
                **item,
                "similarity_score": round(float(score), 4),
                "source": f"complaint #{item['complaint_id']}",
            })
            if len(results) >= top_k:
                break
        return results


@lru_cache(maxsize=1)
def get_similar_case_retriever() -> SimilarCaseRetriever:
    return SimilarCaseRetriever()
