"""LangGraph wiring (spec.md §13.2).

``retrieve`` opens the request and every rewrite or repair pass returns to it. The band
route then chooses the fallback, one confidence rewrite, a draft, or assembly from what is
already locked. After a draft the funnel runs, and ``repair_route`` either spends a retry,
asks for a repair retrieval, or assembles.

Both loops are bounded in state (``rewrite_count``, ``repair_retrievals``, ``retry_count``,
``retrieval_passes``); the graph only follows the routers, and the routers refuse to spend
a counter they have already spent.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from config import AppConfig
from graph import nodes
from graph.routing import route_after_repair, route_after_retrieve
from retrieval.service import Retriever
from state import RAGState


def build_graph(cfg: AppConfig, retriever: Retriever) -> CompiledStateGraph:
    """Compile the request graph with ``cfg`` and the retriever bound into the nodes."""
    graph: StateGraph = StateGraph(RAGState)
    graph.add_node("retrieve", lambda state: nodes.retrieve(state, cfg, retriever))
    graph.add_node("rewrite_query", lambda state: nodes.rewrite_query(state, cfg))
    graph.add_node("safe_fallback", lambda state: nodes.safe_fallback(state, cfg))
    graph.add_node("draft_pei", lambda state: nodes.draft_pei(state, cfg))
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
    return graph.compile()
