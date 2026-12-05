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

import gc
import importlib
import math
from collections.abc import Sequence
from functools import lru_cache
from typing import Any


def build_reranker(
    tag: str, max_length: int, device: str = "cpu", dtype: str = "float32"
) -> Any:
    """Construct the cross-encoder with identity activation on the configured device.

    ``device`` is explicit: sentence-transformers otherwise chooses the accelerator it
    finds (MPS on Apple silicon), which ignores ``runtime.device`` and has crashed inside
    torch's MPS linear on this stack. The runtime preset decides where inference runs.

    The imports are lazy so this module stays importable in the contract suite, where
    neither torch nor sentence-transformers is installed. The return type is the library's
    ``CrossEncoder``; it is ``Any`` because that class cannot be imported here.

    ``dtype`` comes from ``runtime.dtype``: ``bfloat16`` halves the weights (2.3 GB to
    1.1 GB at ``bge-reranker-v2-m3``) without changing the score scale, which is what lets
    the CPU preset keep the calibrated ``rerank_low``/``rerank_high`` bands.
    """
    torch = importlib.import_module("torch")
    cross_encoder = importlib.import_module("sentence_transformers").CrossEncoder
    return cross_encoder(
        tag,
        max_length=max_length,
        activation_fn=torch.nn.Identity(),
        device=device,
        model_kwargs={"torch_dtype": getattr(torch, dtype)},
    )


@lru_cache(maxsize=1)
def get_reranker(
    tag: str, max_length: int, device: str = "cpu", dtype: str = "float32"
) -> Any:
    """Return the process-wide cross-encoder for this configuration, loading it once."""
    return build_reranker(tag, max_length, device, dtype)


def release_reranker() -> None:
    """Drop the cached cross-encoder; the next retrieval pass reloads it.

    The model is ~2.1 GB resident, and the request path releases it before asking an 8B
    Ollama model for a draft: on an 8 GB host the two together are swap, not slowness
    (spec.md §3.3). The cache stays process-wide, so a repair retrieval reloads the same
    model instead of keeping a second copy alive.
    """
    get_reranker.cache_clear()
    gc.collect()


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
