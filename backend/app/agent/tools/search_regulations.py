"""Tool 3: search_regulations — Hybrid FAISS + lexical RAG over Reg E, Z, F, and V."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from backend.app.rag.regulations.retriever import get_regulation_retriever


def run_search_regulations(
    query: str,
    *,
    top_k: int = 3,
    regulation_filter: str | None = None,
) -> dict[str, Any]:
    """Retrieve grounded US federal banking regulation sections with citations."""
    retriever = get_regulation_retriever()
    hits = retriever.search(query, top_k=top_k, regulation_filter=regulation_filter)
    return {
        "query": query,
        "count": len(hits),
        "results": hits,
        "sources": [h["source"] for h in hits],
        "grounded_note": (
            "All excerpts come directly from eCFR Title 12 (Regulations E, Z, F, and V). "
            "No legal rules are fabricated."
            if hits
            else "No matching regulation section was found in the supplied Regulations E, Z, F, and V corpus."
        ),
    }


@tool
def search_regulations(query: str, regulation_filter: str | None = None) -> dict[str, Any]:
    """Search US consumer-finance regulations (Regulation E, Z, F, V) and return top 3 grounded sections with citations."""
    return run_search_regulations(query, top_k=3, regulation_filter=regulation_filter)
