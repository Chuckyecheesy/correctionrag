#!/usr/bin/env python3
"""Run a small offline PEI-RAG demo over the committed demo corpus.

The real graph, Gate A, routing, and assembly run against the demo documents. Model
roles use scripted replies so the walkthrough is deterministic and needs no models or
network. It shows the VERIFIED, PARTIAL_VERIFIED, and INSUFFICIENT_RETRIEVAL paths with
their gate traces.

Run from anywhere: ``python scripts/demo_walkthrough.py``
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from config import AppConfig, load_preset  # noqa: E402
from graph import nodes  # noqa: E402
from graph.build import build_graph  # noqa: E402
from models import (  # noqa: E402
    CriticVerdict,
    ParentChunk,
    QueryRewriteOutput,
    RetrievalResult,
)
from state import RAGState  # noqa: E402
from verification import critic_agent, nli_gate  # noqa: E402
from verification.nli_gate import NliOutput  # noqa: E402

CORPUS_DIR = ROOT / "examples" / "demo_corpus"


def _parent_for(name: str) -> ParentChunk:
    path = CORPUS_DIR / name
    text = path.read_text(encoding="utf-8").strip()
    title = next(
        (line[2:].strip() for line in text.splitlines() if line.startswith("# ")),
        path.stem,
    )
    digest = hashlib.sha1(f"demo:{name}:{text}".encode()).hexdigest()[:12]
    return ParentChunk(
        parent_id=f"p_{digest}",
        doc_id=f"d_{digest}",
        title=title,
        heading_path=[title],
        text=text,
        token_count=len(text.split()),
        ordinal=0,
    )


def _draft(
    parent_id: str,
    claims: list[tuple[str, str, str, str]],
    *,
    unanswerable: list[str] | None = None,
) -> str:
    return json.dumps(
        {
            "claims": [
                {
                    "claim_id": claim_id,
                    "point": point,
                    "evidence": [
                        {"parent_id": parent_id, "exact_quote": quote}
                    ],
                    "interpretation": interpretation,
                }
                for claim_id, point, quote, interpretation in claims
            ],
            "unanswerable_aspects": unanswerable or [],
        }
    )


class DemoRetriever:
    def __init__(self, result: RetrievalResult) -> None:
        self._result = result

    def retrieve(
        self, queries: list[str], key_terms: list[str] | None = None
    ) -> RetrievalResult:
        del queries, key_terms
        return self._result


class ScriptedTransport:
    def __init__(self, draft: str) -> None:
        self._draft = draft

    def __call__(self, **kwargs: Any) -> Any:
        if kwargs["role"] == "rewriter":
            schema = kwargs["schema"]
            return schema.model_validate(
                QueryRewriteOutput(
                    queries=["demo rewritten query"], strategy="verbatim"
                )
            )
        return self._draft


class ScriptedCritic:
    def __call__(self, **kwargs: Any) -> CriticVerdict:
        schema = kwargs["schema"]
        return schema.model_validate_json(
            json.dumps(
                {
                    "status": "PASS",
                    "flaw_category": "NONE",
                    "critique": (
                        "The quote supports the point, and the interpretation "
                        "explains the link without adding facts."
                    ),
                }
            )
        )


class ScriptedNli:
    tag = "scripted-demo-nli"
    max_length = 512

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def score_batch(self, pairs: list[tuple[str, str]]) -> list[NliOutput]:
        results: list[NliOutput] = []
        for _quote, point in pairs:
            if "legal team" in point.casefold():
                results.append(NliOutput(0.10, 0.75, 0.15))
            else:
                results.append(NliOutput(0.96, 0.03, 0.01))
        return results


def _run(
    cfg: AppConfig,
    question: str,
    result: RetrievalResult,
    draft: str,
) -> dict[str, Any]:
    from unittest.mock import patch

    initial = RAGState(query=question)
    graph = build_graph(cfg, retriever=DemoRetriever(result))
    with (
        patch.object(nodes, "structured_call", ScriptedTransport(draft)),
        patch.object(critic_agent, "structured_call", ScriptedCritic()),
        patch.object(nli_gate, "get_nli", lambda _cfg: ScriptedNli()),
    ):
        raw = graph.invoke(initial.model_dump())
    state = raw if isinstance(raw, dict) else raw.model_dump()
    return RAGState.model_validate({**initial.model_dump(), **state}).model_dump(
        mode="json"
    )


def _result_for(
    parent: ParentChunk | None, *, band: str, top_score: float
) -> RetrievalResult:
    if parent is None:
        return RetrievalResult(
            top_score=top_score,
            candidates=[],
            selected_parent_ids=[],
            parents=[],
            band=band,
        )
    return RetrievalResult(
        top_score=top_score,
        candidates=[],
        selected_parent_ids=[parent.parent_id],
        parents=[parent],
        band=band,
    )


def _demo_scenarios(cfg: AppConfig) -> list[tuple[str, dict[str, Any]]]:
    alder = _parent_for("alder_city.md")
    returns = _parent_for("returns.md")
    verified_draft = _draft(
        alder.parent_id,
        [
            (
                "c01",
                "The Alder City commuter bicycle includes a 10-year frame warranty.",
                (
                    "The Alder City commuter bicycle includes a 10-year frame "
                    "warranty, while the battery pack is covered by a 2-year warranty."
                ),
                (
                    "The 10-year frame term is longer than the 2-year battery term, "
                    "so the frame has the longer warranty."
                ),
            )
        ],
    )
    partial_draft = json.dumps(
        {
            "claims": [
                {
                    "claim_id": "c01",
                    "point": (
                        "Unused bicycles can be returned within 30 days of delivery."
                    ),
                    "evidence": [
                        {
                            "parent_id": returns.parent_id,
                            "exact_quote": (
                                "Unused bicycles can be returned within 30 days of "
                                "delivery for a full refund."
                            ),
                        }
                    ],
                    "interpretation": (
                        "The 30-day return window gives buyers a full refund when "
                        "unused bicycles are sent back in time."
                    ),
                },
                {
                    "claim_id": "c02",
                    "point": (
                        "Every warranty claim requires approval from the legal team."
                    ),
                    "evidence": [
                        {
                            "parent_id": alder.parent_id,
                            "exact_quote": (
                                "The Alder City commuter bicycle includes a 10-year "
                                "frame warranty, while the battery pack is covered "
                                "by a 2-year warranty."
                            ),
                        }
                    ],
                    "interpretation": (
                        "The legal team must approve all warranty claims before "
                        "a repair can be issued."
                    ),
                },
            ],
            "unanswerable_aspects": [],
        }
    )
    refused_question = "What is the weather forecast for Mars tomorrow?"
    return [
        (
            "VERIFIED",
            _run(
                cfg,
                "What is the frame warranty on the Alder City commuter bicycle?",
                _result_for(alder, band="HIGH", top_score=0.97),
                verified_draft,
            ),
        ),
        (
            "PARTIAL_VERIFIED",
            _run(
                cfg,
                "What are the return rules and the frame warranty?",
                RetrievalResult(
                    top_score=0.94,
                    candidates=[],
                    selected_parent_ids=[returns.parent_id, alder.parent_id],
                    parents=[returns, alder],
                    band="HIGH",
                ),
                partial_draft,
            ),
        ),
        (
            "INSUFFICIENT_RETRIEVAL",
            _run(
                cfg,
                refused_question,
                _result_for(None, band="HARD_LOW", top_score=0.12),
                "",
            ),
        ),
    ]


def _short(text: str, limit: int = 110) -> str:
    clean = " ".join(text.split())
    return clean if len(clean) <= limit else clean[: limit - 3] + "..."


def _print_gate_traces(data: dict[str, Any]) -> None:
    gate_a = data.get("gate_a", {})
    gate_b = data.get("gate_b", {})
    gate_c = data.get("gate_c", {})
    if not (gate_a or gate_b or gate_c):
        print("Gate traces: skipped (retrieval band is HARD_LOW; 0 LLM calls)")
        return
    print("Gate traces:")
    for result in sorted(gate_a.values(), key=lambda item: item["claim_id"]):
        failures = ", ".join(
            f"{item['code']}: {_short(item['detail'], 80)}"
            for item in result.get("failures", [])
        )
        status = "PASS" if result.get("passed") else "FAIL"
        print(
            f"  Gate A [{result.get('claim_id')}]: {status} "
            f"quote_match={result.get('quote_match')} "
            f"partial_ratio={result.get('partial_ratio', 0.0):.1f}"
            + (f" failures=[{failures}]" if failures else "")
        )
    for result in sorted(gate_b.values(), key=lambda item: item["claim_id"]):
        status = "PASS" if result.get("passed") else "FAIL"
        print(
            f"  Gate B [{result.get('claim_id')}]: {status} "
            f"entailment={result.get('entailment', 0.0):.2f} "
            f"contradiction={result.get('contradiction', 0.0):.2f} "
            f"code={result.get('code')}"
        )
    b_by_key = {key: result.get("claim_id") for key, result in gate_b.items()}
    for key, verdict in gate_c.items():
        claim_id = b_by_key.get(key, "?")
        print(
            f"  Gate C [{claim_id}]: {verdict.get('status')} "
            f"flaw={verdict.get('flaw_category')} "
            f"critique={_short(str(verdict.get('critique', '')), 90)}"
        )
    packets = data.get("failure_packets", [])
    if packets:
        counts = Counter(
            (packet["claim_id"], packet["origin"], packet["code"])
            for packet in packets
        )
        print("Failure packets:")
        for (claim_id, origin, code), count in counts.items():
            print(f"  [{claim_id}] origin={origin} code={code} x{count}")


def _print_scenario(title: str, data: dict[str, Any]) -> None:
    print(f"\n=== {title} ===")
    print(f"Question: {data['query']}")
    print(f"Exit reason: {data['exit_reason']}")
    print(
        f"Retrieval: band={data['band']} "
        f"top_score={float(data['top_score']):.2f} "
        f"mode={data['retrieval_mode']} passes={data['retrieval_passes']}"
    )
    print("Trace:")
    for event in data.get("trace", []):
        detail = ", ".join(
            f"{key}={value}" for key, value in event.get("detail", {}).items()
        )
        print(f"  {event['node']}: {detail}" if detail else f"  {event['node']}")
    _print_gate_traces(data)
    print("Final answer:")
    for line in str(data.get("final_answer", "")).splitlines():
        print(f"  {line}")
    print(
        f"Telemetry: llm_calls={data['telemetry']['llm_calls']} "
        f"gate_a_ms={data['telemetry']['gate_a_ms']:.1f} "
        f"gate_b_ms={data['telemetry']['gate_b_ms']:.1f} "
        f"gate_c_ms={data['telemetry']['gate_c_ms']:.1f}"
    )


def main() -> int:
    if not CORPUS_DIR.is_dir():
        print(f"demo corpus missing: {CORPUS_DIR}", file=sys.stderr)
        return 1
    cfg = load_preset("lite")
    print(
        "PEI-RAG offline demo: real graph, Gate A, routing, and assembly; "
        "scripted model replies."
    )
    print(f"Demo corpus: {CORPUS_DIR}")
    for title, data in _demo_scenarios(cfg):
        _print_scenario(title, data)
    print(
        "\nThis walkthrough uses scripted model replies so it is deterministic and "
        "runs without models or network."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
