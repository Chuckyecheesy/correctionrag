"""Cross-encoder scoring policy (spec.md §9.2).

``sentence_transformers.CrossEncoder.predict`` applies its own activation, and for a
``num_labels == 1`` model that activation is ``nn.Sigmoid()``. ``bge-reranker-v2-m3`` is
exactly that shape, so a second sigmoid on the returned values squashes every score into
``[0.500, 0.731]``: above ``rerank_low`` and below ``rerank_high``, which turns the routing
bands into a silent no-op and makes every query look like ``MID``.

The reranker is therefore constructed with ``RERANKER_ACTIVATION`` and
``sigmoid_once`` is the only place a probability is produced. ``config.reranker.activation
= "sigmoid"`` names that single post-hoc mapping; it is not the constructor argument.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

RERANKER_ACTIVATION = "Identity"
"""``torch.nn.Identity`` resolved at construction — see the module docstring."""


def sigmoid_once(logits: Sequence[float]) -> list[float]:
    """Map raw cross-encoder logits to ``[0, 1]`` exactly once.

    Split at zero so that an extreme negative logit cannot overflow ``math.exp``.
    """
    probabilities: list[float] = []
    for value in logits:
        if value >= 0.0:
            probabilities.append(1.0 / (1.0 + math.exp(-value)))
        else:
            exp = math.exp(value)
            probabilities.append(exp / (1.0 + exp))
    return probabilities
