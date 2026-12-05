"""The retry budget is exercised by the compiled graph, not by a hand-rolled loop.

G1 (spec.md §19.1): a critic that fails every claim terminates after exactly three drafts
with ``retry_count == 2`` and one assembly. Only the model transports are faked; the
graph, the gates, the funnel, routing and assembly are real.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from config import AppConfig, load_preset
from constants import FALLBACK_TEXT
from graph import nodes
from graph.build import build_graph
from models import ExitReason, ParentChunk
from state import RAGState
from verification import critic_agent, nli_gate
from verification.nli_gate import NliOutput

P1 = "p_000000000001"
QUESTION = "What was revenue growth in 2021?"
QUOTE = "Revenue grew 21% in 2021 across every region."
PARENT_TEXT = (
    "Revenue grew 21% in 2021 across every region. Costs fell in every region. "
    "Margin improved by 3 points."
)
POINT = "Revenue grew 21% in 2021."


@pytest.fixture
def cfg() -> AppConfig:
    return load_preset("lite")


class FakeDrafter:
    def __init__(self, raw: str) -> None:
        self.raw = raw
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> str:
        self.calls.append(kwargs)
        return self.raw


class FakeCritic:
    def __init__(self, raw: str) -> None:
        self.raw = raw
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return kwargs["schema"].model_validate_json(self.raw)


class FakeNli:
    tag = "fake-nli"
    max_length = 512

    def count_tokens(self, text: str) -> int:
        return len(text)

    def score_batch(self, pairs: list[tuple[str, str]]) -> list[NliOutput]:
        return [NliOutput(0.95, 0.04, 0.01) for _ in pairs]


def draft_json(
    *,
    point: str = POINT,
    quote: str = QUOTE,
    interpretation: str = "Revenue rose across the region last year.",
) -> str:
    return json.dumps(
        {
            "claims": [
                {
                    "claim_id": "c01",
                    "point": point,
                    "evidence": [{"parent_id": P1, "exact_quote": quote}],
                    "interpretation": interpretation,
                }
            ],
            "unanswerable_aspects": [],
        }
    )


def verdict_json(status: str, category: str) -> str:
    return json.dumps(
        {"status": status, "flaw_category": category, "critique": "Named defect."}
    )


def make_parent() -> ParentChunk:
    return ParentChunk(
        parent_id=P1,
        doc_id="d_0123456789ab",
        title="Annual report",
        heading_path=["Results", "Revenue"],
        text=PARENT_TEXT,
        token_count=30,
        ordinal=0,
    )


def run_graph(
    cfg: AppConfig,
    monkeypatch: pytest.MonkeyPatch,
    *,
    critic: str,
    draft: str | None = None,
) -> tuple[Any, FakeDrafter, FakeCritic]:
    drafter = FakeDrafter(draft if draft is not None else draft_json())
    critic_fake = FakeCritic(critic)
    monkeypatch.setattr(nodes, "structured_call", drafter)
    monkeypatch.setattr(critic_agent, "structured_call", critic_fake)
    monkeypatch.setattr(nli_gate, "get_nli", lambda _cfg: FakeNli())

    initial = RAGState(
        query=QUESTION,
        band="HIGH",
        selected_parent_ids=[P1],
        parents_by_id={P1: make_parent()},
    )
    result = build_graph(cfg).invoke(initial.model_dump())
    return result, drafter, critic_fake


def field(result: Any, name: str) -> Any:
    return result[name] if isinstance(result, dict) else getattr(result, name)


def test_g1_three_drafts_then_one_assembly(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, drafter, critic = run_graph(
        cfg, monkeypatch, critic=verdict_json("FAIL", "CAUSAL_LEAP")
    )

    assert field(result, "draft_attempts") == 3
    assert field(result, "retry_count") == cfg.limits.max_retries
    assert field(result, "exit_reason") == ExitReason.VERIFICATION_FAILED
    assert field(result, "final_answer") == FALLBACK_TEXT
    assert len(drafter.calls) == 3  # exactly three drafts, no hidden fourth
    assert len(critic.calls) == 3  # one claim per attempt
    assert field(result, "telemetry").llm_calls == 6  # 3 drafts + 3 critics


def test_a_passing_critic_locks_the_claim_and_assembles_once(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, drafter, critic = run_graph(
        cfg, monkeypatch, critic=verdict_json("PASS", "NONE")
    )

    assert field(result, "retry_count") == 0
    assert field(result, "exit_reason") == ExitReason.VERIFIED
    assert [claim.claim_id for claim in field(result, "locked_claims")] == ["c01"]
    assert POINT in field(result, "final_answer")
    assert len(drafter.calls) == 1
    assert len(critic.calls) == 1
    assert field(result, "telemetry").llm_calls == 2


def test_graph_records_the_route_and_assembly_in_the_trace(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _, _ = run_graph(cfg, monkeypatch, critic=verdict_json("FAIL", "SCOPE_OVERREACH"))

    events = field(result, "trace")
    nodes_seen = [event["node"] if isinstance(event, dict) else event.node for event in events]

    assert nodes_seen.count("draft_pei") == 3
    assert nodes_seen.count("verify_claims") == 3
    assert nodes_seen.count("repair_route") == 3
    assert nodes_seen.count("assemble") == 1


def test_build_binds_the_config_into_every_node(cfg: AppConfig) -> None:
    """The compiled graph must run without a second positional config argument."""
    graph = build_graph(cfg)

    assert set(graph.nodes) >= {
        "draft_pei",
        "verify_claims",
        "repair_route",
        "assemble",
    }


def test_evidence_gap_assembles_instead_of_crashing(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An A-packet with an evidence gap routes to a repair retrieval; with none wired, the
    graph must assemble the verified subset (here: nothing) instead of raising."""
    result, drafter, critic = run_graph(
        cfg,
        monkeypatch,
        critic=verdict_json("PASS", "NONE"),
        draft=draft_json(
            point="Profits collapsed sharply.",
            quote="Profits collapsed across every division.",
            interpretation="Profits fell sharply.",
        ),
    )

    assert field(result, "repair_retrievals") == 1
    assert field(result, "retry_count") == 1
    assert field(result, "exit_reason") == ExitReason.INSUFFICIENT_RETRIEVAL
    assert field(result, "final_answer") == FALLBACK_TEXT
    assert len(drafter.calls) == 1
    assert len(critic.calls) == 0  # never reaches C after the A failure
