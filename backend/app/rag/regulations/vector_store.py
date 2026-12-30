"""FAISS vector store builder/loader for federal regulation chunks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import faiss

from backend.app.core.constants import CLEAN_REGULATIONS_PATH, VECTOR_STORES_DIR
from backend.app.rag.regulations.chunker import chunk_regulation_sections
from backend.app.rag.regulations.embeddings import DEFAULT_EMBEDDING_MODEL, embed_texts
from backend.app.rag.regulations.loader import load_regulations

DEFAULT_REGULATIONS_INDEX_DIR = VECTOR_STORES_DIR / "regulations"


def build_regulations_index(
    *,
    regulations_path: Path = CLEAN_REGULATIONS_PATH,
    index_dir: Path = DEFAULT_REGULATIONS_INDEX_DIR,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    chunk_words: int = 240,
    overlap_words: int = 50,
) -> dict[str, Any]:
    """Chunk regulations, embed with Sentence Transformers, and save FAISS index + metadata."""
    sections = load_regulations(regulations_path)
    chunks = chunk_regulation_sections(
        sections, chunk_words=chunk_words, overlap_words=overlap_words
    )
    texts = [c["embed_text"] for c in chunks]
    print(f"[RegRAG] Embedding {len(chunks)} chunks from {len(sections)} regulation sections...")
    vectors = embed_texts(texts, model_name=model_name, batch_size=64, show_progress_bar=False)

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    index_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_dir / "index.faiss"))
    (index_dir / "metadata.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    manifest = {
        "model_name": model_name,
        "sections_count": len(sections),
        "chunks_count": len(chunks),
        "embedding_dim": int(vectors.shape[1]),
        "chunk_words": chunk_words,
        "overlap_words": overlap_words,
    }
    (index_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[RegRAG] Saved index to {index_dir} ({len(chunks)} vectors, dim={vectors.shape[1]})")
    return manifest
