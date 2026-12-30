"""Hybrid dense (FAISS) + lexical retriever for US banking regulations."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import faiss
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from backend.app.core.constants import VECTOR_STORES_DIR
from backend.app.core.exceptions import ArtifactMissingError
from backend.app.rag.regulations.embeddings import DEFAULT_EMBEDDING_MODEL, embed_texts

DEFAULT_REGULATIONS_INDEX_DIR = VECTOR_STORES_DIR / "regulations"
_NORM_SEC_RE = re.compile(r"[^0-9.]")


class RegulationRetriever:
    """Retrieves top-k unique regulation sections with grounded source excerpts."""

    def __init__(self, index_dir: Path = DEFAULT_REGULATIONS_INDEX_DIR) -> None:
        index_path = index_dir / "index.faiss"
        meta_path = index_dir / "metadata.json"
        manifest_path = index_dir / "manifest.json"
        if not index_path.exists() or not meta_path.exists():
            raise ArtifactMissingError(
                f"Regulations FAISS index not found in {index_dir}. Run scripts/build_vector_stores.py."
            )
        self.index = faiss.read_index(str(index_path))
        self.chunks: list[dict[str, Any]] = json.loads(meta_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        self.model_name = manifest.get("model_name", DEFAULT_EMBEDDING_MODEL)

        # Lightweight lexical index for hybrid fusion (helps exact legal numbers/terms)
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
        self.tfidf_matrix = self.tfidf.fit_transform([c["embed_text"] for c in self.chunks])

    def search(
        self,
        query: str,
        *,
        top_k: int = 3,
        regulation_filter: str | None = None,
        min_score: float = 0.18,
    ) -> list[dict[str, Any]]:
        clean_query = (query or "").strip()
        if not clean_query:
            return []

        q_vec = embed_texts([clean_query], model_name=self.model_name, batch_size=1)
        dense_scores, dense_ids = self.index.search(q_vec, min(len(self.chunks), 60))

        lex_vec = self.tfidf.transform([clean_query])
        lex_all = linear_kernel(lex_vec, self.tfidf_matrix).ravel()

        # Reciprocal hybrid scoring combining normalized semantic + lexical scores
        candidate_scores: dict[int, tuple[float, float, float]] = {}
        for idx in range(len(self.chunks)):
            lex = float(lex_all[idx])
            if lex > 0.0:
                candidate_scores[idx] = (0.0, lex, 0.35 * lex)

        for score, idx in zip(dense_scores[0], dense_ids[0]):
            if idx < 0:
                continue
            d = float(score)
            lex = float(lex_all[int(idx)])
            combined = 0.65 * d + 0.35 * lex
            candidate_scores[int(idx)] = (d, lex, combined)

        ranked = sorted(candidate_scores.items(), key=lambda kv: kv[1][2], reverse=True)

        results: list[dict[str, Any]] = []
        seen_sections: set[tuple[str, str]] = set()
        for idx, (d_score, l_score, combo) in ranked:
            chunk = self.chunks[idx]
            if regulation_filter and chunk["regulation"].lower() != regulation_filter.lower():
                continue
            sec_key = (chunk["regulation"], chunk["section"])
            if sec_key in seen_sections:
                continue
            if combo < min_score and d_score < min_score:
                continue
            seen_sections.add(sec_key)
            excerpt = chunk["text"]
            if len(excerpt) > 520:
                excerpt = excerpt[:520].rsplit(" ", 1)[0] + "..."
            results.append(
                {
                    "regulation": chunk["regulation"],
                    "part": chunk["part"],
                    "section": chunk["section"],
                    "section_number": _NORM_SEC_RE.sub("", chunk["section"]),
                    "heading": chunk["heading"],
                    "excerpt": excerpt,
                    "score": round(combo, 4),
                    "semantic_score": round(d_score, 4),
                    "lexical_score": round(l_score, 4),
                    "source": f"{chunk['regulation']}, section {_NORM_SEC_RE.sub('', chunk['section'])}",
                }
            )
            if len(results) >= top_k:
                break
        return results


@lru_cache(maxsize=1)
def get_regulation_retriever() -> RegulationRetriever:
    return RegulationRetriever()
