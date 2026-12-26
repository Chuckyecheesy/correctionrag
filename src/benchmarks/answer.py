"""Real-engine answerer adapter for answerability evaluation."""

from __future__ import annotations

import uuid

from benchmarks.e2e import Answerer, AnswerResult
from config import AppConfig
from state import RAGState
from timing import now_ms


def build_answerer(cfg: AppConfig) -> Answerer:
    """Build the graph once and return a callable that answers one question."""
    from graph.build import build_graph
    from retrieval.hybrid import build_retriever

    graph = build_graph(cfg, build_retriever(cfg))

    def answer(question: str) -> AnswerResult:
        initial = RAGState(
            query=question,
            query_id=uuid.uuid4().hex,
            request_started_ms=now_ms(),
        )
        raw = graph.invoke(initial.model_dump())
        state = raw if isinstance(raw, dict) else raw.model_dump()
        final = RAGState.model_validate({**initial.model_dump(), **state})
        return AnswerResult(
            exit_reason=final.exit_reason.value,
            claims=[
                f"{claim.point} {claim.interpretation}" for claim in final.locked_claims
            ],
        )

    return answer
