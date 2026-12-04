"""Logical id -> Qdrant point id (spec.md §8.3).

Qdrant accepts only unsigned integers or UUIDs as point ids, on the server as well as in
embedded mode. The engine's ids (``p_<12 hex>``, ``c_<12 hex>``) are neither, so they stay
logical: they are carried in the payload and in every citation, while the stored point id is
a UUIDv5 derived from them. Deriving rather than generating keeps re-ingestion idempotent.
"""

from __future__ import annotations

import uuid

ID_NAMESPACE = uuid.NAMESPACE_URL
ID_PREFIX = "pei-rag:"


def point_id(logical_id: str) -> uuid.UUID:
    """Return the stable Qdrant point id for ``logical_id`` (``child_id``/``parent_id``)."""
    return uuid.uuid5(ID_NAMESPACE, f"{ID_PREFIX}{logical_id}")
