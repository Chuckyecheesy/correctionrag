"""Field bounds in ``src/models.py`` must equal the protocol constants.

``spec.md`` §21.1 admits one duplication: the three bounded fields carry their limits as
literals in ``src/models.py`` (so pydantic validates them) and as named constants in
``src/constants.py`` (so the pre-validation repair path of §10.2.1 can measure a claim
before ``AtomicClaim.model_validate`` would reject it). Until this file existed the pair
was checked by eye, which is the same as not being checked.

These assertions are deliberately taken from ``model_json_schema()`` rather than from
``model_fields[...].metadata``: the same JSON Schema is what ``format=`` receives from
Ollama (§5), so a passing test also proves the decoder grammar carries the bounds.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

import constants as C
from models import AtomicClaim, Evidence, PEIDraftOutput

#: ``(model name, field, min constant, max constant)``. Every bounded claim field appears
#: once, so adding a fourth bound without adding a row here is itself the bug.
BOUND_FIELDS = [
    ("AtomicClaim", "point", C.MIN_POINT_CHARS, C.MAX_POINT_CHARS),
    (
        "AtomicClaim",
        "interpretation",
        C.MIN_INTERPRETATION_CHARS,
        C.MAX_INTERPRETATION_CHARS,
    ),
    ("Evidence", "exact_quote", C.MIN_QUOTE_CHARS, C.MAX_QUOTE_CHARS),
]

PARENT_ID = "p_0123456789ab"


def _properties(schema: dict[str, object], name: str) -> dict[str, object]:
    """Return the JSON Schema ``properties`` for ``name``, at top level or in ``$defs``."""
    if schema.get("title") == name:
        return schema["properties"]  # type: ignore[return-value]
    defs = schema["$defs"]
    return defs[name]["properties"]  # type: ignore[index,no-any-return]


def _claim(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "claim_id": "c01",
        "point": "p" * C.MIN_POINT_CHARS,
        "evidence": [{"parent_id": PARENT_ID, "exact_quote": "q" * C.MIN_QUOTE_CHARS}],
        "interpretation": "i" * C.MIN_INTERPRETATION_CHARS,
    }
    payload.update(overrides)
    return payload


@pytest.mark.parametrize(("model_name", "field", "minimum", "maximum"), BOUND_FIELDS)
def test_field_bounds_match_constants(
    model_name: str, field: str, minimum: int, maximum: int
) -> None:
    schema = AtomicClaim.model_json_schema()
    prop = _properties(schema, model_name)[field]

    # A missing bound would silently unconstrain the decoder grammar, so absence is a
    # failure rather than a skip.
    assert "minLength" in prop and "maxLength" in prop, f"{model_name}.{field} is unbounded"
    assert (prop["minLength"], prop["maxLength"]) == (minimum, maximum), (
        f"{model_name}.{field} is {prop['minLength']}-{prop['maxLength']} in src/models.py "
        f"but {minimum}-{maximum} in src/constants.py"
    )


@pytest.mark.parametrize(("model_name", "field", "minimum", "maximum"), BOUND_FIELDS)
def test_bounds_survive_into_the_decoder_schema(
    model_name: str, field: str, minimum: int, maximum: int
) -> None:
    """The envelope passed to ``format=`` nests these models in ``$defs``; the numbers
    must be identical there, or the grammar constrains different values than validation."""
    prop = _properties(PEIDraftOutput.model_json_schema(), model_name)[field]
    assert (prop["minLength"], prop["maxLength"]) == (minimum, maximum)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("point", "p" * (C.MIN_POINT_CHARS - 1)),
        ("point", "p" * (C.MAX_POINT_CHARS + 1)),
        ("interpretation", "i" * (C.MIN_INTERPRETATION_CHARS - 1)),
        ("interpretation", "i" * (C.MAX_INTERPRETATION_CHARS + 1)),
    ],
)
def test_claim_bounds_reject_one_past_the_edge(field: str, value: str) -> None:
    """Metadata can be inert; these prove the constraint actually fires."""
    with pytest.raises(ValidationError):
        AtomicClaim.model_validate(_claim(**{field: value}))


@pytest.mark.parametrize(
    "length", [C.MIN_QUOTE_CHARS - 1, C.MAX_QUOTE_CHARS + 1]
)
def test_quote_bounds_reject_one_past_the_edge(length: int) -> None:
    with pytest.raises(ValidationError):
        Evidence.model_validate({"parent_id": PARENT_ID, "exact_quote": "q" * length})


def test_evidence_cardinality_matches_the_constant() -> None:
    """One quote per claim is a bound like any other: the schema and constants must agree."""
    prop = AtomicClaim.model_json_schema()["properties"]["evidence"]
    assert (prop["minItems"], prop["maxItems"]) == (1, C.MAX_EVIDENCE_PER_CLAIM)


def test_a_second_quote_is_rejected() -> None:
    """The second entry is what would overflow the 512-position NLI pair (§11.3)."""
    with pytest.raises(ValidationError):
        AtomicClaim.model_validate(
            _claim(
                evidence=[
                    {"parent_id": PARENT_ID, "exact_quote": "q" * C.MIN_QUOTE_CHARS},
                    {"parent_id": PARENT_ID, "exact_quote": "q" * C.MIN_QUOTE_CHARS},
                ]
            )
        )


def test_claim_bounds_accept_the_edges() -> None:
    """Exactly at both limits must pass, or the repair path and the validator disagree
    about which side of the boundary is legal."""
    for point_length in (C.MIN_POINT_CHARS, C.MAX_POINT_CHARS):
        claim = AtomicClaim.model_validate(_claim(point="p" * point_length))
        assert len(claim.point) == point_length
    for quote_length in (C.MIN_QUOTE_CHARS, C.MAX_QUOTE_CHARS):
        evidence = Evidence.model_validate(
            {"parent_id": PARENT_ID, "exact_quote": "q" * quote_length}
        )
        assert len(evidence.exact_quote) == quote_length


@pytest.mark.parametrize(("model_name", "field", "minimum", "maximum"), BOUND_FIELDS)
def test_constant_pairs_are_ordered(
    model_name: str, field: str, minimum: int, maximum: int
) -> None:
    assert 0 < minimum < maximum, (
        f"src/constants.py has an empty range for {model_name}.{field}"
    )
