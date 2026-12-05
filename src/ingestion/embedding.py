"""Dense and sparse encoders used at index and query time (spec.md §8.3, §9.1).

Dense vectors come from Ollama ``bge-m3`` via ``POST /api/embed`` and are L2-normalised
client-side before they reach Qdrant. Sparse vectors come from fastembed's local BM25
encoder; Qdrant applies IDF from collection statistics, so the collection must be created
with ``modifier="idf"`` (``ingestion.indexer``).

BM25 has two different encodings: documents are embedded with term-frequency saturation and
length normalisation using the measured mean document length, while queries use unit term
weights (``query_embed``). Using the document path for a query — or leaving ``avg_len`` at
fastembed's 256 default — silently changes the ranking on every corpus whose children are
not ~256 tokens, so the pipeline configures the measured mean before indexing.

The retrieval path must use the *same* sparse encoder and settings as the index; a different
tokenizer produces indices that never intersect. Both concrete encoders are built once per
process and passed to ingestion and retrieval.

Imports of httpx/fastembed stay lazy so the contract suite can import this module.
"""

from __future__ import annotations

import math
from typing import Any, Protocol

from config import AppConfig
from errors import IngestionError
from ingestion.records import Sparse

DEFAULT_AVG_LEN = 256.0
"""fastembed's default; only a fallback when no corpus mean has been measured."""


class DenseEncoder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class SparseEncoder(Protocol):
    def configure_avg_len(self, avg_len: float) -> None: ...

    def embed(self, texts: list[str]) -> list[Sparse]: ...

    def embed_queries(self, texts: list[str]) -> list[Sparse]: ...


def l2_normalise(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        raise IngestionError("embedder returned a zero vector")
    return [value / norm for value in vector]


class OllamaDenseEncoder:
    """Batched ``/api/embed`` client. The only host permitted is loopback Ollama."""

    def __init__(
        self,
        cfg: AppConfig,
        *,
        base_url: str = "http://127.0.0.1:11434",
        timeout_s: float = 120.0,
    ) -> None:
        self._tag = cfg.models.embedder.tag
        self._dim = cfg.models.embedder.dense_dim
        self._batch_size = cfg.models.embedder.batch_size
        self._base_url = base_url.rstrip("/")
        self._timeout_s = timeout_s

    def embed(self, texts: list[str]) -> list[list[float]]:
        import httpx

        vectors: list[list[float]] = []
        with httpx.Client(timeout=self._timeout_s) as client:
            for start in range(0, len(texts), self._batch_size):
                batch = texts[start : start + self._batch_size]
                try:
                    response = client.post(
                        f"{self._base_url}/api/embed",
                        json={"model": self._tag, "input": batch},
                    )
                    response.raise_for_status()
                    payload = response.json()
                except httpx.HTTPError as exc:
                    raise IngestionError(
                        f"dense embedding failed at {self._base_url}: {exc}"
                    ) from exc
                embeddings = payload.get("embeddings")
                if not isinstance(embeddings, list) or len(embeddings) != len(batch):
                    raise IngestionError(
                        "dense embedding response does not match the input batch"
                    )
                for embedding in embeddings:
                    vector = [float(value) for value in embedding]
                    if len(vector) != self._dim:
                        raise IngestionError(
                            f"embedder returned {len(vector)} dimensions, "
                            f"config expects {self._dim}"
                        )
                    vectors.append(l2_normalise(vector))
        return vectors


class FastEmbedSparseEncoder:
    """Local ``Qdrant/bm25`` encoder. Never the server-side Document inference path."""

    def __init__(self, cfg: AppConfig, *, avg_len: float = DEFAULT_AVG_LEN) -> None:
        self._tag = cfg.models.sparse.tag
        self._avg_len = avg_len
        self._model: Any | None = None

    def configure_avg_len(self, avg_len: float) -> None:
        if avg_len <= 0:
            raise IngestionError(f"avg_len must be positive, got {avg_len}")
        self._avg_len = float(avg_len)
        self._model = None  # rebuilt with the measured corpus mean

    def _load(self) -> Any:
        if self._model is None:
            try:
                from fastembed import SparseTextEmbedding
            except ImportError as exc:  # pragma: no cover - dependency is in pyproject
                raise IngestionError(
                    "sparse encoding needs fastembed; install it with: pip install fastembed"
                ) from exc
            # The English Snowball stemmer and stopword list are the spec default; the
            # corpus is expected to be English unless the operator changes this.
            self._model = SparseTextEmbedding(
                model_name=self._tag,
                language="english",
                avg_len=self._avg_len,
            )
        return self._model

    @staticmethod
    def _to_sparse(vector: Any) -> Sparse:
        return Sparse(
            indices=[int(index) for index in vector.indices],
            values=[float(value) for value in vector.values],
        )

    def embed(self, texts: list[str]) -> list[Sparse]:
        return [self._to_sparse(vector) for vector in self._load().embed(texts)]

    def embed_queries(self, texts: list[str]) -> list[Sparse]:
        return [
            self._to_sparse(vector) for vector in self._load().query_embed(texts)
        ]
