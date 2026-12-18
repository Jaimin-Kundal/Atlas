r"""The LangGraph query workflow.

    START --route_method--> keyword_search and/or semantic_search
    keyword_search, semantic_search --> merge --> evidence_check
    evidence_check --route_evidence--> abstain --> END
                                   \-> generate --> validate_citations --> END

* hybrid: route_method returns BOTH search nodes; LangGraph runs them in the same step (in
  parallel threads) and `merge` runs once, after both have finished (fan-in).
* low evidence goes to `abstain`, so the chat model is never called.
* compiled once per process (build_query_graph), invoked once per request (run_query).
"""

import time
from typing import cast

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from backend.auth.deps import TenantContext
from backend.rag.nodes import GraphDeps, QueryNodes
from backend.rag.state import QueryState
from backend.retrieval.service import Method

QueryGraph = CompiledStateGraph[QueryState, None, QueryState, QueryState]


def route_method(state: QueryState) -> list[str]:
    if state["method"] is Method.KEYWORD:
        return ["keyword_search"]
    if state["method"] is Method.SEMANTIC:
        return ["semantic_search"]
    return ["keyword_search", "semantic_search"]


def route_evidence(state: QueryState) -> str:
    return "generate" if state["evidence"].sufficient else "abstain"


def build_query_graph(deps: GraphDeps) -> QueryGraph:
    nodes = QueryNodes(deps)
    graph = StateGraph(QueryState)
    graph.add_node("keyword_search", nodes.keyword_search)
    graph.add_node("semantic_search", nodes.semantic_search)
    graph.add_node("merge", nodes.merge)
    graph.add_node("evidence_check", nodes.evidence_check)
    graph.add_node("abstain", nodes.abstain)
    graph.add_node("generate", nodes.generate)
    graph.add_node("validate_citations", nodes.validate_citations)

    graph.add_conditional_edges(START, route_method, ["keyword_search", "semantic_search"])
    graph.add_edge("keyword_search", "merge")
    graph.add_edge("semantic_search", "merge")
    graph.add_edge("merge", "evidence_check")
    graph.add_conditional_edges(
        "evidence_check", route_evidence, {"generate": "generate", "abstain": "abstain"}
    )
    graph.add_edge("generate", "validate_citations")
    graph.add_edge("validate_citations", END)
    graph.add_edge("abstain", END)
    return graph.compile()  # no checkpointer: no state survives a request


def run_query(
    graph: QueryGraph, tenant: TenantContext, query: str, *, method: Method, top_k: int
) -> QueryState:
    """One request. The tenant comes from the caller's verified token, never from user input."""
    started = time.perf_counter()
    initial: QueryState = {
        "tenant": tenant,
        "query": query,
        "method": method,
        "top_k": top_k,
        "timings": {},
    }
    final = cast(QueryState, graph.invoke(initial))
    final["timings"] = {**final["timings"], "total_ms": (time.perf_counter() - started) * 1000}
    return final
