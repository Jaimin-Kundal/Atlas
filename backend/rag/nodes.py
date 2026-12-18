"""The query graph's nodes. Each takes the state and returns only the keys it changes.

Dependencies (session factory, embedder, chat model, settings) are fixed when the graph is
compiled, once per process. Per-request data lives only in the state.
"""

import logging
import time
from dataclasses import dataclass
from typing import Any

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from sqlalchemy.orm import Session, sessionmaker

from backend.rag.citations import validate_answer
from backend.rag.evidence import check_evidence
from backend.rag.prompt import build_messages, source_labels
from backend.rag.state import QueryState
from backend.retrieval import keyword, semantic
from backend.retrieval.service import Method, rank_results

log = logging.getLogger(__name__)

Update = dict[str, Any]


@dataclass(frozen=True)
class GraphDeps:
    sessions: sessionmaker[Session]  # each retrieval branch opens its own session
    embedder: Embeddings
    chat_model: BaseChatModel
    candidates: int = 20
    rrf_k: int = 60
    min_similarity: float = 0.65


def _ms_since(start: float) -> float:
    return (time.perf_counter() - start) * 1000


class QueryNodes:
    def __init__(self, deps: GraphDeps) -> None:
        self.deps = deps

    # ---------- retrieval (keyword and semantic may run in parallel threads) ----------

    def keyword_search(self, state: QueryState) -> Update:
        t = time.perf_counter()
        with self.deps.sessions() as db:  # own session: never shared across threads
            hits = keyword.search(db, state["tenant"], state["query"], limit=self.deps.candidates)
        return {"keyword_hits": hits, "timings": {"keyword_ms": _ms_since(t)}}

    def semantic_search(self, state: QueryState) -> Update:
        t = time.perf_counter()
        vector = self.deps.embedder.embed_query(state["query"])
        embed_ms = _ms_since(t)
        t = time.perf_counter()
        with self.deps.sessions() as db:
            hits = semantic.search(db, state["tenant"], vector, limit=self.deps.candidates)
        return {
            "semantic_hits": hits,
            "timings": {"embed_ms": embed_ms, "semantic_ms": _ms_since(t)},
        }

    def merge(self, state: QueryState) -> Update:
        """Fan-in: the single method's list, or RRF of both for hybrid."""
        t = time.perf_counter()
        context = rank_results(
            state["method"],
            state.get("keyword_hits"),
            state.get("semantic_hits"),
            top_k=state["top_k"],
            rrf_k=self.deps.rrf_k,
        )
        timings = {"fusion_ms": _ms_since(t)} if state["method"] is Method.HYBRID else {}
        return {"context": context, "timings": timings}

    # ---------- evidence, then abstain or generate ----------

    def evidence_check(self, state: QueryState) -> Update:
        t = time.perf_counter()
        decision = check_evidence(state["context"], min_similarity=self.deps.min_similarity)
        return {"evidence": decision, "timings": {"evidence_ms": _ms_since(t)}}

    def abstain(self, state: QueryState) -> Update:
        return {"answer": "", "cited_chunk_ids": [], "abstain_reason": state["evidence"].reason}

    def generate(self, state: QueryState) -> Update:
        messages = build_messages(state["query"], state["context"])
        t = time.perf_counter()
        try:
            reply = self.deps.chat_model.invoke(messages)
        except Exception as exc:  # provider outage, rate limit, timeout: answer safely
            log.warning("generation failed: %s: %.200s", type(exc).__name__, exc)
            return {
                "raw_output": None,
                "generation_error": type(exc).__name__,
                "timings": {"generate_ms": _ms_since(t)},
            }
        usage = getattr(reply, "usage_metadata", None)
        return {
            "raw_output": reply.text,
            "usage": (
                {"input_tokens": usage["input_tokens"], "output_tokens": usage["output_tokens"]}
                if usage
                else None
            ),
            "timings": {"generate_ms": _ms_since(t)},
        }

    def validate_citations(self, state: QueryState) -> Update:
        t = time.perf_counter()
        raw = state.get("raw_output")
        if raw is None:
            return {"answer": "", "cited_chunk_ids": [], "abstain_reason": "generation_error"}
        result = validate_answer(raw, source_labels(state["context"]))
        return {
            "answer": result.answer,
            "cited_chunk_ids": result.cited_chunk_ids,
            "abstain_reason": result.abstain_reason,
            "timings": {"validate_ms": _ms_since(t)},
        }
