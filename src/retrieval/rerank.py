"""Cross-encoder scoring policy (spec.md §9.2).

``sentence_transformers.CrossEncoder.predict`` applies its own activation, and for a
``num_labels == 1`` model that activation is ``nn.Sigmoid()``. ``bge-reranker-v2-m3`` is
exactly that shape, so a second sigmoid on the returned values squashes every score into
``[0.500, 0.731]``: above ``rerank_low`` and below ``rerank_high``, which turns the routing
bands into a silent no-op and makes every query look like ``MID``.

Construction is therefore funnelled through ``build_reranker``, which passes
``torch.nn.Identity`` so ``predict()`` returns raw logits, and ``sigmoid_once`` is the only
place a probability is produced. ``config.reranker.activation = "sigmoid"`` names that single
post-hoc mapping; it is not the constructor argument.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Sequence
from typing import Any


def build_reranker(tag: str, max_length: int, device: str = "cpu") -> Any:
    """Construct the cross-encoder with identity activation on the configured device.

    ``device`` is explicit: sentence-transformers otherwise chooses the accelerator it
    finds (MPS on Apple silicon), which ignores ``runtime.device`` and has crashed inside
    torch's MPS linear on this stack. The runtime preset decides where inference runs.

    The imports are lazy so this module stays importable in the contract suite, where
    neither torch nor sentence-transformers is installed. The return type is the library's
    ``CrossEncoder``; it is ``Any`` because that class cannot be imported here.
    """
    torch = importlib.import_module("torch")
    cross_encoder = importlib.import_module("sentence_transformers").CrossEncoder
    return cross_encoder(
        tag,
        max_length=max_length,
        activation_fn=torch.nn.Identity(),
        device=device,
    )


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
