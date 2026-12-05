"""LangGraph wiring for the verification loop (spec.md §13.2).

This graph starts at drafting because retrieval is not implemented yet: the request path
here is draft -> verify -> repair -> (draft | assemble). ``route_after_repair`` can ask for
``rewrite_query`` when an A/B failure leaves an evidence gap; with no retrieval service
there is nothing to re-fetch, so that route assembles the verified subset instead of
raising. Assembly reports ``INSUFFICIENT_RETRIEVAL`` when nothing was locked, and never
emits an unverified claim.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from config import AppConfig
from graph import nodes
from graph.routing import route_after_repair
from state import RAGState


def build_graph(cfg: AppConfig) -> CompiledStateGraph:
    """Compile the loop with ``cfg`` bound into every node."""
    graph: StateGraph = StateGraph(RAGState)
    # One-argument closures: LangGraph passes ``config`` only to nodes that declare it.
    graph.add_node("draft_pei", lambda state: nodes.draft_pei(state, cfg))
    graph.add_node("verify_claims", lambda state: nodes.verify_claims(state, cfg))
    graph.add_node("repair_route", lambda state: nodes.repair_route(state, cfg))
    graph.add_node("assemble", lambda state: nodes.assemble(state, cfg))

    graph.add_edge(START, "draft_pei")
    graph.add_edge("draft_pei", "verify_claims")
    graph.add_edge("verify_claims", "repair_route")
    graph.add_conditional_edges(
        "repair_route",
        route_after_repair,
        {
            "draft_pei": "draft_pei",
            # No retrieval service yet: assemble what verified rather than crash the request.
            "rewrite_query": "assemble",
            "assemble": "assemble",
        },
    )
    graph.add_edge("assemble", END)
    return graph.compile()
