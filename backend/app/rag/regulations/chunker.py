"""Chunk regulation sections with contextual headers and overlap."""

from __future__ import annotations

from typing import Any


def chunk_regulation_sections(
    sections: list[dict[str, Any]],
    *,
    chunk_words: int = 240,
    overlap_words: int = 50,
) -> list[dict[str, Any]]:
    """Split each regulation section into overlapping chunks preserving citations."""
    if overlap_words >= chunk_words:
        raise ValueError("overlap_words must be smaller than chunk_words")

    chunks: list[dict[str, Any]] = []
    step = chunk_words - overlap_words
    for sec in sections:
        reg = sec["regulation"]
        part = sec["part"]
        section = sec["section"]
        heading = sec["heading"]
        words = str(sec["text"]).split()
        header = f"{reg} ({part}) {section} — {heading}"

        if len(words) <= chunk_words:
            body = " ".join(words)
            chunks.append({
                "chunk_id": f"{reg}:{section}:0",
                "regulation": reg,
                "part": part,
                "section": section,
                "heading": heading,
                "text": body,
                "embed_text": f"{header}\n{body}",
                "chunk_index": 0,
            })
            continue

        chunk_idx = 0
        for start in range(0, len(words), step):
            slice_words = words[start : start + chunk_words]
            if not slice_words:
                break
            body = " ".join(slice_words)
            chunks.append({
                "chunk_id": f"{reg}:{section}:{chunk_idx}",
                "regulation": reg,
                "part": part,
                "section": section,
                "heading": heading,
                "text": body,
                "embed_text": f"{header}\n{body}",
                "chunk_index": chunk_idx,
            })
            chunk_idx += 1
            if start + chunk_words >= len(words):
                break
    return chunks
