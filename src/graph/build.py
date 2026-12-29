"""LangGraph wiring (spec.md §13.2).

``retrieve`` opens the request and every rewrite or repair pass returns to it. The band
route then chooses the fallback, one confidence rewrite, a draft, or assembly from what is
already locked. After a draft the funnel runs, and ``repair_route`` either spends a retry,
asks for a repair retrieval, or assembles.

Both loops are bounded in state (``rewrite_count``, ``repair_retrievals``, ``retry_count``,
``retrieval_passes``); the graph only follows the routers, and the routers refuse to spend
a counter they have already spent.

Every draft goes through ``release_torch_models``: the reranker and the NLI classifier are
dropped before the drafter speaks, so the generation never shares the machine with torch
(spec.md §3.3). Gate B reloads the NLI it needs, and a repair retrieval reloads the
cross-encoder, from the same process-wide caches. A rewrite keeps the reranker, because
the retrieval it triggers needs it again immediately.
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from config import AppConfig
from graph import nodes
from graph.routing import route_after_repair, route_after_retrieve
from retrieval.rerank import release_reranker
from retrieval.service import Retriever
from state import RAGState
from verification.nli_gate import release_nli


def release_torch_models() -> None:
    """Free the reranker and the NLI classifier before the drafter needs the RAM.

    Both come back from their process-wide caches on the next retrieval or Gate B, so the
    only cost is a cold start. On an 8 GB host a drafter holding a 16k KV cache plus ~1.4 GB
    of torch weights is swap rather than a slow answer (spec.md §3.3).
    """
    release_reranker()
    release_nli()


def build_graph(
    cfg: AppConfig, retriever: Retriever
) -> CompiledStateGraph[RAGState, None, Any, Any]:
    """Compile the request graph with ``cfg`` and the retriever bound into the nodes."""
    graph: StateGraph[RAGState, None, Any, Any] = StateGraph(RAGState)
    graph.add_node("retrieve", lambda state: nodes.retrieve(state, cfg, retriever))
    graph.add_node("rewrite_query", lambda state: nodes.rewrite_query(state, cfg))
    graph.add_node("safe_fallback", lambda state: nodes.safe_fallback(state, cfg))
    graph.add_node(
        "draft_pei",
        lambda state: nodes.draft_pei(state, cfg, release_torch=release_torch_models),
    )
    graph.add_node("verify_claims", lambda state: nodes.verify_claims(state, cfg))
    graph.add_node("repair_route", lambda state: nodes.repair_route(state, cfg))
    graph.add_node("assemble", lambda state: nodes.assemble(state, cfg))

    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges(
        "retrieve",
        lambda state: route_after_retrieve(state, cfg),
        {
            "short_circuit": "safe_fallback",
            "rewrite": "rewrite_query",
            "draft": "draft_pei",
            "assemble": "assemble",
        },
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("draft_pei", "verify_claims")
    graph.add_edge("verify_claims", "repair_route")
    graph.add_conditional_edges(
        "repair_route",
        route_after_repair,
        {
            "draft_pei": "draft_pei",
            "rewrite_query": "rewrite_query",
            "assemble": "assemble",
        },
    )
    graph.add_edge("safe_fallback", END)
    graph.add_edge("assemble", END)
    compiled: CompiledStateGraph[RAGState, None, Any, Any] = graph.compile()
    return compiled
