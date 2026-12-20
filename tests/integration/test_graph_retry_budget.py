"""The compiled graph drives retrieval, rewrite, drafting, verification and repair.

Only the models and the retriever are faked; gates, funnel, routing, rewrite node and
assembly are real. G1 (retry budget), R1-R3 (bands/rewrite) and the A/B repair retrieval
are all asserted here (spec.md §19.1).
"""

from __future__ import annotations

import json
import time
from typing import Any

import pytest

import graph.build as graph_build
import timing
from config import AppConfig, load_preset
from constants import FALLBACK_TEXT
from graph import nodes
from graph.build import build_graph
from llm import structured
from models import ExitReason, ParentChunk, RetrievalResult, Telemetry, TraceEvent
from state import RAGState
from verification import critic_agent, nli_gate
from verification.nli_gate import NliOutput

P1 = "p_000000000001"
P2 = "p_000000000002"
QUESTION = "What was revenue growth in 2021?"
QUOTE = "Revenue grew 21% in 2021 across every region."
PARENT_TEXT = (
    "Revenue grew 21% in 2021 across every region. Costs fell in every region. "
    "Margin improved by 3 points."
)
POINT = "Revenue grew 21% in 2021."
PROFITS_QUOTE = "Profits collapsed across every division."
PROFITS_TEXT = "Profits collapsed across every division. Profits fell sharply."
PROFITS_POINT = "Profits collapsed sharply."


@pytest.fixture
def cfg() -> AppConfig:
    return load_preset("lite")


class FakeTransport:
    """Role-aware stand-in for ``structured_call``."""

    def __init__(self, drafts: list[str], rewrites: list[str] | None = None) -> None:
        self.drafts = list(drafts)
        self.rewrites = list(rewrites or [])
        self.calls: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if kwargs["role"] == "rewriter":
            # Mirrors structured_call: the rewriter path validates against its schema.
            return kwargs["schema"].model_validate_json(self.rewrites.pop(0))
        return self.drafts.pop(0) if len(self.drafts) > 1 else self.drafts[0]

    def draft_calls(self) -> list[dict[str, Any]]:
        return [call for call in self.calls if call["role"] == "drafter"]

    def rewrite_calls(self) -> list[dict[str, Any]]:
        return [call for call in self.calls if call["role"] == "rewriter"]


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


class FakeRetriever:
    def __init__(self, results: list[RetrievalResult]) -> None:
        self.results = list(results)
        self.queries: list[list[str]] = []
        self.key_terms: list[list[str]] = []

    def retrieve(
        self, queries: list[str], key_terms: list[str] | None = None
    ) -> RetrievalResult:
        self.queries.append(list(queries))
        self.key_terms.append(list(key_terms or []))
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]


def draft_json(
    *,
    parent_id: str = P1,
    point: str = POINT,
    quote: str = QUOTE,
    interpretation: str = (
        "The 2021 gain was broad rather than confined to one market, "
        "because revenue increased by 21% in every region."
    ),
) -> str:
    return json.dumps(
        {
            "claims": [
                {
                    "claim_id": "c01",
                    "point": point,
                    "evidence": [{"parent_id": parent_id, "exact_quote": quote}],
                    "interpretation": interpretation,
                }
            ],
            "unanswerable_aspects": [],
        }
    )


def rewrite_json(*queries: str) -> str:
    return json.dumps(
        {
            "queries": list(queries),
            "strategy": "synonym_expansion",
            "key_terms": ["revenue growth"],
        }
    )


def verdict_json(status: str, category: str) -> str:
    return json.dumps(
        {"status": status, "flaw_category": category, "critique": "Named defect."}
    )


def make_parent(parent_id: str = P1, text: str = PARENT_TEXT) -> ParentChunk:
    return ParentChunk(
        parent_id=parent_id,
        doc_id="d_0123456789ab",
        title="Annual report",
        heading_path=["Results", "Revenue"],
        text=text,
        token_count=30,
        ordinal=0,
    )


def retrieval(
    parent: ParentChunk, *, band: str = "HIGH", top_score: float = 0.90
) -> RetrievalResult:
    return RetrievalResult(
        top_score=top_score,
        candidates=[],
        selected_parent_ids=[parent.parent_id],
        parents=[parent],
        band=band,
    )


def run_graph(
    cfg: AppConfig,
    monkeypatch: pytest.MonkeyPatch,
    *,
    critic: str,
    drafts: list[str],
    rewrites: list[str] | None = None,
    results: list[RetrievalResult] | None = None,
) -> tuple[Any, FakeTransport, FakeCritic, FakeRetriever]:
    transport = FakeTransport(drafts, rewrites)
    critic_fake = FakeCritic(critic)
    retriever = FakeRetriever(results or [retrieval(make_parent())])
    monkeypatch.setattr(nodes, "structured_call", transport)
    monkeypatch.setattr(critic_agent, "structured_call", critic_fake)
    monkeypatch.setattr(nli_gate, "get_nli", lambda _cfg: FakeNli())

    initial = RAGState(query=QUESTION)
    result = build_graph(cfg, retriever=retriever).invoke(initial.model_dump())
    return result, transport, critic_fake, retriever


def field(result: Any, name: str) -> Any:
    return result[name] if isinstance(result, dict) else getattr(result, name)


def llm_calls(result: Any) -> int:
    telemetry = field(result, "telemetry")
    return telemetry["llm_calls"] if isinstance(telemetry, dict) else telemetry.llm_calls


# ------------------------------------------------------------------------------ R1


def test_r1_initial_hard_low_short_circuits_with_zero_llm_calls(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, transport, critic, retriever = run_graph(
        cfg,
        monkeypatch,
        critic=verdict_json("PASS", "NONE"),
        drafts=[draft_json()],
        results=[retrieval(make_parent(), band="HARD_LOW", top_score=0.44)],
    )

    assert field(result, "exit_reason") == ExitReason.INSUFFICIENT_RETRIEVAL
    assert field(result, "final_answer") == FALLBACK_TEXT
    assert llm_calls(result) == 0
    assert transport.calls == []
    assert critic.calls == []
    assert len(retriever.queries) == 1


# ------------------------------------------------------------------------------ R2


def test_r2_mid_band_rewrites_once_then_drafts(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = make_parent()
    result, transport, _, retriever = run_graph(
        cfg,
        monkeypatch,
        critic=verdict_json("PASS", "NONE"),
        drafts=[draft_json()],
        rewrites=[rewrite_json("revenue growth 2021")],
        results=[
            retrieval(parent, band="MID", top_score=0.60),
            retrieval(parent, band="MID", top_score=0.61),
        ],
    )

    assert field(result, "rewrite_count") == 1
    assert field(result, "retrieval_passes") == 2
    assert field(result, "retrieval_mode") == "rewrite"
    assert field(result, "exit_reason") == ExitReason.VERIFIED
    assert len(transport.rewrite_calls()) == 1
    assert len(transport.draft_calls()) == 1
    assert retriever.queries[1] == ["revenue growth 2021"]
    assert retriever.key_terms[1] == ["revenue growth"]
    assert "band: MID" in transport.rewrite_calls()[0]["user"]


# ------------------------------------------------------------------------------ R3


def test_r3_post_rewrite_below_floor_assembles_without_drafting(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, transport, critic, _ = run_graph(
        cfg,
        monkeypatch,
        critic=verdict_json("PASS", "NONE"),
        drafts=[draft_json()],
        rewrites=[rewrite_json("revenue growth 2021")],
        results=[
            retrieval(make_parent(), band="MID", top_score=0.60),
            retrieval(make_parent(), band="HARD_LOW", top_score=0.40),
        ],
    )

    assert field(result, "exit_reason") == ExitReason.INSUFFICIENT_RETRIEVAL
    assert field(result, "final_answer") == FALLBACK_TEXT
    assert llm_calls(result) == 1  # the rewrite only
    assert len(transport.draft_calls()) == 0
    assert critic.calls == []


# ------------------------------------------------------------------------------ G1


def test_g1_three_drafts_then_one_assembly(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, transport, critic, _ = run_graph(
        cfg,
        monkeypatch,
        critic=verdict_json("FAIL", "CAUSAL_LEAP"),
        drafts=[draft_json()] * 3,
    )

    assert field(result, "draft_attempts") == 3
    assert field(result, "retry_count") == cfg.limits.max_retries
    assert field(result, "exit_reason") == ExitReason.VERIFICATION_FAILED
    assert field(result, "final_answer") == FALLBACK_TEXT
    assert len(transport.draft_calls()) == 3
    assert len(critic.calls) == 3
    assert llm_calls(result) == 6


def test_a_passing_critic_locks_the_claim_and_assembles_once(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, transport, critic, _ = run_graph(
        cfg, monkeypatch, critic=verdict_json("PASS", "NONE"), drafts=[draft_json()]
    )

    assert field(result, "retry_count") == 0
    assert field(result, "exit_reason") == ExitReason.VERIFIED
    assert [claim.claim_id for claim in field(result, "locked_claims")] == ["c01"]
    assert POINT in field(result, "final_answer")
    assert len(transport.draft_calls()) == 1
    assert len(critic.calls) == 1
    assert llm_calls(result) == 2


# --------------------------------------------------------------- repair retrieval


def test_a_failure_re_retrieves_and_redrafts_instead_of_assembling_early(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Attempt 1 cannot quote its parent; the repair pass finds a parent that can."""
    gap_parent = make_parent()
    found_parent = make_parent(P2, PROFITS_TEXT)
    result, transport, _, retriever = run_graph(
        cfg,
        monkeypatch,
        critic=verdict_json("PASS", "NONE"),
        drafts=[
            draft_json(
                point=PROFITS_POINT,
                quote=PROFITS_QUOTE,
                interpretation=(
                    "Profits fell sharply across every division, so the drop was steep."
                ),
            ),
            draft_json(
                parent_id=P2,
                point=PROFITS_POINT,
                quote=PROFITS_QUOTE,
                interpretation=(
                    "Profits fell sharply across every division, so the drop was steep."
                ),
            ),
        ],
        rewrites=[rewrite_json("profits collapsed division")],
        results=[retrieval(gap_parent), retrieval(found_parent)],
    )

    assert field(result, "repair_retrievals") == 1
    assert field(result, "retrieval_passes") == 2
    assert field(result, "rewrite_count") == 1
    assert field(result, "retrieval_mode") == "repair"
    assert field(result, "exit_reason") == ExitReason.VERIFIED
    assert [claim.parent_id for claim in field(result, "locked_claims")] == [P2]
    assert len(transport.draft_calls()) == 2
    assert len(transport.rewrite_calls()) == 1
    assert retriever.queries[1] == ["profits collapsed division"]


def test_repair_retrieval_that_finds_nothing_assembles_partial(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second pass that still cannot help must not loop or crash."""
    gap = draft_json(
        point=PROFITS_POINT,
        quote=PROFITS_QUOTE,
        interpretation=(
            "Profits fell sharply across every division, so the drop was steep."
        ),
    )
    result, transport, _, retriever = run_graph(
        cfg,
        monkeypatch,
        critic=verdict_json("PASS", "NONE"),
        drafts=[gap],
        rewrites=[rewrite_json("profits collapsed division")],
        results=[retrieval(make_parent()), retrieval(make_parent(P2, PROFITS_TEXT))],
    )

    assert field(result, "repair_retrievals") == 1
    # The repair draft still cites the old parent, so it is dropped as unselected and the
    # remaining attempts exhaust the retry budget instead of looping.
    assert field(result, "exit_reason") == ExitReason.VERIFICATION_FAILED
    assert field(result, "final_answer") == FALLBACK_TEXT
    assert len(transport.draft_calls()) == 3
    assert len(retriever.queries) == 2


def test_graph_records_the_route_and_assembly_in_the_trace(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    result, _, _, _ = run_graph(
        cfg,
        monkeypatch,
        critic=verdict_json("FAIL", "SCOPE_OVERREACH"),
        drafts=[draft_json()] * 3,
    )

    events = field(result, "trace")
    nodes_seen = [event["node"] if isinstance(event, dict) else event.node for event in events]

    assert nodes_seen.count("retrieve") == 1
    assert nodes_seen.count("draft_pei") == 3
    assert nodes_seen.count("verify_claims") == 3
    assert nodes_seen.count("repair_route") == 3
    assert nodes_seen.count("assemble") == 1


def test_retry_replaces_the_gate_trace_for_the_same_point(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed attempt's verdict must not survive beside the claim that passed later."""
    rejected = draft_json(interpretation=POINT)
    accepted = draft_json(
        interpretation=(
            "The 2021 gain was broad rather than confined to one market, "
            "because revenue increased by 21% in every region."
        )
    )
    result, transport, critic, _ = run_graph(
        cfg,
        monkeypatch,
        critic=verdict_json("PASS", "NONE"),
        drafts=[rejected, accepted],
    )

    assert field(result, "exit_reason") == ExitReason.VERIFIED
    assert field(result, "retry_count") == 1
    assert len(transport.draft_calls()) == 2
    assert len(critic.calls) == 1
    gate_c = field(result, "gate_c")
    assert len(gate_c) == 1
    verdict = next(iter(gate_c.values()))
    status = verdict["status"] if isinstance(verdict, dict) else verdict.status
    assert status == "PASS"


def test_torch_models_are_released_before_every_draft_and_no_rewrite(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Neither the first draft nor a retry may start with the reranker and NLI resident;
    the rewrite must not release the reranker the next retrieval needs back."""
    transport = FakeTransport([draft_json()] * 3, [rewrite_json("revenue growth 2021")])
    retriever = FakeRetriever(
        [
            retrieval(make_parent(), band="MID", top_score=0.60),
            retrieval(make_parent(), band="HIGH", top_score=0.90),
        ]
    )
    released_at: list[int] = []
    monkeypatch.setattr(nodes, "structured_call", transport)
    monkeypatch.setattr(
        critic_agent,
        "structured_call",
        FakeCritic(verdict_json("FAIL", "CAUSAL_LEAP")),
    )
    monkeypatch.setattr(nli_gate, "get_nli", lambda _cfg: FakeNli())
    monkeypatch.setattr(
        graph_build,
        "release_torch_models",
        lambda: released_at.append(len(transport.calls)),
    )

    result = build_graph(cfg, retriever=retriever).invoke(
        RAGState(query=QUESTION).model_dump()
    )

    # The rewrite is call 1; releases happen only after it, once before each of 3 drafts.
    assert released_at == [1, 2, 3]
    assert field(result, "draft_attempts") == 3


def test_trace_and_telemetry_carry_real_timings(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every node stamps its own elapsed_ms, and telemetry sums the phases it owns."""
    transport = FakeTransport([draft_json()])
    monkeypatch.setattr(nodes, "structured_call", transport)
    monkeypatch.setattr(
        critic_agent,
        "structured_call",
        FakeCritic(verdict_json("PASS", "NONE")),
    )
    monkeypatch.setattr(nli_gate, "get_nli", lambda _cfg: FakeNli())
    initial = RAGState(query=QUESTION, request_started_ms=time.perf_counter() * 1000.0)

    result = build_graph(
        cfg, retriever=FakeRetriever([retrieval(make_parent())])
    ).invoke(initial.model_dump())

    events = [TraceEvent.model_validate(ev) for ev in field(result, "trace")]
    telemetry = Telemetry.model_validate(field(result, "telemetry"))
    assert [event.node for event in events] == [
        "retrieve",
        "draft_pei",
        "verify_claims",
        "repair_route",
        "assemble",
    ]
    assert all(event.elapsed_ms >= 0.0 for event in events)
    assert any(event.elapsed_ms > 0.0 for event in events)
    assert telemetry.retrieval_ms > 0.0
    assert telemetry.gate_a_ms > 0.0
    assert telemetry.gate_b_ms >= 0.0
    assert telemetry.gate_c_ms >= 0.0
    assert telemetry.total_ms > 0.0


def test_token_counts_fold_into_telemetry(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Token counts recorded by the transport during a node land in telemetry."""

    class RecordingTransport(FakeTransport):
        def __call__(self, **kwargs: Any) -> Any:
            structured._record_usage(10, 5)
            return super().__call__(**kwargs)

    transport = RecordingTransport([draft_json()])
    monkeypatch.setattr(nodes, "structured_call", transport)
    monkeypatch.setattr(
        critic_agent,
        "structured_call",
        FakeCritic(verdict_json("PASS", "NONE")),
    )
    monkeypatch.setattr(nli_gate, "get_nli", lambda _cfg: FakeNli())

    result = build_graph(
        cfg, retriever=FakeRetriever([retrieval(make_parent())])
    ).invoke(RAGState(query=QUESTION).model_dump())

    telemetry = Telemetry.model_validate(field(result, "telemetry"))
    assert telemetry.llm_calls == 2
    assert (telemetry.prompt_tokens_est, telemetry.completion_tokens_est) == (10, 5)


class FakeClock:
    """Monotonic clock that advances 0.1 s on every reading, so durations are exact."""

    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        self.t += 0.1
        return self.t


def test_gate_timings_and_tokens_accumulate_over_retries(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three failed drafts: the sums hold every attempt, not just the last one."""

    class RecordingTransport(FakeTransport):
        def __call__(self, **kwargs: Any) -> Any:
            structured._record_usage(10, 5)
            return super().__call__(**kwargs)

    class RecordingCritic(FakeCritic):
        def __call__(self, **kwargs: Any) -> Any:
            structured._record_usage(100, 20)
            return super().__call__(**kwargs)

    transport = RecordingTransport([draft_json()] * 3)
    monkeypatch.setattr(nodes, "structured_call", transport)
    monkeypatch.setattr(
        critic_agent,
        "structured_call",
        RecordingCritic(verdict_json("FAIL", "CAUSAL_LEAP")),
    )
    monkeypatch.setattr(nli_gate, "get_nli", lambda _cfg: FakeNli())
    monkeypatch.setattr(timing, "perf_counter", FakeClock())
    retriever = FakeRetriever([retrieval(make_parent())])
    initial = RAGState(query=QUESTION, request_started_ms=100_000.0)

    result = build_graph(cfg, retriever=retriever).invoke(initial.model_dump())

    telemetry = Telemetry.model_validate(field(result, "telemetry"))
    events = [TraceEvent.model_validate(ev) for ev in field(result, "trace")]
    assert field(result, "draft_attempts") == 3
    assert [e.node for e in events].count("verify_claims") == 3
    assert telemetry.llm_calls == 6
    assert telemetry.prompt_tokens_est == 3 * 10 + 3 * 100
    assert telemetry.completion_tokens_est == 3 * 5 + 3 * 20
    # The clock advances 0.1 s between a phase's start and end, so each attempt adds
    # 100 ms; the sum over three attempts proves nothing is overwritten.
    assert telemetry.gate_a_ms == 300.0
    assert telemetry.gate_b_ms == 300.0
    assert telemetry.gate_c_ms == 300.0
    assert telemetry.total_ms > 0.0


def test_gate_b_time_excludes_the_cold_nli_reload(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reload after ``release_torch_models`` sits outside ``gate_b_ms`` but inside
    ``verify_claims``'s ``elapsed_ms``."""
    nli = FakeNli()
    loaded = False

    def cold_load(_cfg: AppConfig) -> FakeNli:
        nonlocal loaded
        if not loaded:
            loaded = True
            timing.perf_counter()  # 0.5 s of model loading on the fake clock
            timing.perf_counter()
            timing.perf_counter()
            timing.perf_counter()
            timing.perf_counter()
        return nli

    transport = FakeTransport([draft_json()])
    monkeypatch.setattr(nodes, "structured_call", transport)
    monkeypatch.setattr(
        critic_agent,
        "structured_call",
        FakeCritic(verdict_json("PASS", "NONE")),
    )
    monkeypatch.setattr(nli_gate, "get_nli", cold_load)
    monkeypatch.setattr(timing, "perf_counter", FakeClock())
    initial = RAGState(query=QUESTION, request_started_ms=100_000.0)

    result = build_graph(
        cfg, retriever=FakeRetriever([retrieval(make_parent())])
    ).invoke(initial.model_dump())

    telemetry = Telemetry.model_validate(field(result, "telemetry"))
    events = [TraceEvent.model_validate(ev) for ev in field(result, "trace")]
    (verify_event,) = [event for event in events if event.node == "verify_claims"]
    # One fake-clock read per phase boundary: each gate takes 100 ms. The load advances
    # the clock 500 ms before the Gate B timer starts, so it adds nothing to gate_b_ms.
    assert loaded is True
    assert telemetry.gate_a_ms == 100.0
    assert telemetry.gate_b_ms == 100.0
    assert telemetry.gate_c_ms == 100.0
    assert verify_event.elapsed_ms == 1200.0
    assert verify_event.elapsed_ms > (
        telemetry.gate_a_ms + telemetry.gate_b_ms + telemetry.gate_c_ms
    )


def test_rewrite_query_and_safe_fallback_stamp_elapsed_ms(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    transport = FakeTransport(
        [draft_json()], [rewrite_json("revenue growth 2021")]
    )
    monkeypatch.setattr(nodes, "structured_call", transport)
    monkeypatch.setattr(timing, "perf_counter", FakeClock())

    rewritten = nodes.rewrite_query(
        RAGState(query=QUESTION, band="MID", top_score=0.60), cfg
    )
    (rewrite_event,) = rewritten["trace"]
    assert rewrite_event.node == "rewrite_query"
    assert rewrite_event.elapsed_ms == 100.0

    monkeypatch.setattr(timing, "perf_counter", FakeClock())
    fallback = nodes.safe_fallback(RAGState(query=QUESTION, top_score=0.44), cfg)
    (fallback_event,) = fallback["trace"]
    assert fallback_event.node == "safe_fallback"
    assert fallback_event.elapsed_ms == 100.0


def test_build_wires_retrieval_and_rewrite(cfg: AppConfig) -> None:
    graph = build_graph(cfg, retriever=FakeRetriever([retrieval(make_parent())]))

    assert set(graph.nodes) >= {
        "retrieve",
        "rewrite_query",
        "safe_fallback",
        "draft_pei",
        "verify_claims",
        "repair_route",
        "assemble",
    }
