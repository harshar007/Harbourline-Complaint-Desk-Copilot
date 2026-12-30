"""Embedding wrapper for historical complaints (reuses cached SentenceTransformer)."""

from backend.app.rag.regulations.embeddings import DEFAULT_EMBEDDING_MODEL, embed_texts, load_embedding_model

__all__ = ["DEFAULT_EMBEDDING_MODEL", "embed_texts", "load_embedding_model"]
