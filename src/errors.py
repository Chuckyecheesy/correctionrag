"""Exception hierarchy (spec.md §15.2).

Only ``PeiRagError`` is caught for a clean CLI message; anything else is a bug and should
surface a traceback. ``ModelFamilyCollision`` deliberately does not subclass ValueError so
that pydantic propagates it untouched instead of folding it into a ValidationError.
"""

from __future__ import annotations


class PeiRagError(Exception):
    """Base class for every expected failure in this project."""


class ConfigError(PeiRagError):
    """A preset is missing, malformed, or violates a design law."""


class PresetParityError(ConfigError):
    """lite.yaml and full.yaml differ outside PRESET_DIFF_ALLOWLIST (law L12)."""


class ModelFamilyCollision(ConfigError):
    """Drafter and critic share a model family (law L4)."""


class IngestionError(PeiRagError):
    """A source file could not be parsed, or ingestion was asked to drop data without
    the explicit confirmation flag (spec.md §8.3)."""


class IndexNotReady(PeiRagError):
    """The Qdrant collections are missing or empty."""


class RetrievalError(PeiRagError):
    """Retrieval failed for a reason other than a missing index."""


class RetrievalBudgetExceeded(RetrievalError):
    """More retrieval passes than max_retrieval_passes were attempted."""


class ModelUnavailable(PeiRagError):
    """A local model could not be reached or loaded."""


class DrafterUnavailable(ModelUnavailable):
    """The PEI drafter failed at transport level."""


class CriticUnavailable(ModelUnavailable):
    """The interpretation critic failed at transport level; the request fails closed."""


class ModelLabelError(PeiRagError):
    """An NLI model does not expose the entailment/neutral/contradiction labels."""


class SchemaViolation(PeiRagError):
    """Model output did not match its schema (envelope-level only, for drafts)."""


class ContextBudgetExceeded(PeiRagError):
    """A prompt would exceed the usable fraction of num_ctx."""
