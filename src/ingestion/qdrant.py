"""One lazy accessor for Qdrant's models module (shared by indexing and retrieval).

``qdrant_client`` is a declared dependency, but keeping the import behind a function means
``ingestion.parser``/``chunker`` and their tests stay importable without it, and there is a
single place that decides where the models come from.
"""

from __future__ import annotations

from typing import Any


def qdrant_models() -> Any:
    from qdrant_client import models

    return models
