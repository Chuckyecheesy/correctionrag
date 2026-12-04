"""Retrieval layer (spec.md §9): fusion, reranking and band classification.

Only pure helpers live here for now — the Qdrant and sentence-transformers objects are
constructed in the callers, so this package stays importable without torch.
"""
