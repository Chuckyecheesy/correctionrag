"""Both prompt-window guards must bracket every structured call (spec.md §3.2).

The pre-call estimate and the post-call ``prompt_eval_count`` check protect different
things, and the second is the only exact one. These tests drive ``structured_call`` through
a fake transport so they need no Ollama and no model weights.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from config import AppConfig, load_preset
from errors import (
    ContextBudgetExceeded,
    CriticUnavailable,
    DrafterUnavailable,
    ModelUnavailable,
    SchemaViolation,
)
from llm import structured
from llm.budget import PROMPT_COUNT_SLACK, ollama_prompt_limit, usable_prompt_tokens
from llm.structured import collect_usage, structured_call
from models import CriticVerdict

NUM_CTX = 16384
LIMIT = ollama_prompt_limit(NUM_CTX)
VERDICT = '{"status": "PASS", "flaw_category": "NONE", "critique": "ok"}'


class FakeChat:
    """Stands in for ``ChatOllama``: records the call, returns a canned message."""

    def __init__(
        self, message: AIMessage | None = None, error: Exception | None = None
    ) -> None:
        self.message = message
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def invoke(self, messages: list[Any], **kwargs: Any) -> AIMessage:
        self.calls.append({"messages": messages, **kwargs})
        if self.error is not None:
            raise self.error
        assert self.message is not None
        return self.message


def with_count(content: str, count: int) -> AIMessage:
    """The path langchain-ollama 0.3.x actually produces: count in usage metadata."""
    return AIMessage(
        content=content,
        usage_metadata={
            "input_tokens": count,
            "output_tokens": 1,
            "total_tokens": count + 1,
        },
    )


def with_metadata(content: str, count: Any) -> AIMessage:
    """The documented path: count in response metadata."""
    return AIMessage(
        content=content, response_metadata={"prompt_eval_count": count, "eval_count": 3}
    )


@pytest.fixture
def cfg() -> AppConfig:
    return load_preset("lite")


def install(monkeypatch: pytest.MonkeyPatch, chat: FakeChat) -> list[str]:
    """Replace the one ChatOllama factory; return the role tags it was asked to build."""
    built: list[str] = []

    def build(role_cfg: Any, _cfg: AppConfig) -> FakeChat:
        built.append(role_cfg.tag)
        return chat

    monkeypatch.setattr(structured, "_build_chat", build)
    return built


def test_pre_call_guard_stops_before_the_transport_is_built(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An oversized prompt must never reach Ollama, not even as a constructed client."""
    chat = FakeChat(with_count(VERDICT, 100))
    built = install(monkeypatch, chat)
    oversized = "x" * (usable_prompt_tokens(NUM_CTX) * 3 + 10)

    with pytest.raises(ContextBudgetExceeded):
        structured_call(
            role="critic",
            schema=CriticVerdict,
            system=oversized,
            user="question",
            cfg=cfg,
        )

    assert built == []
    assert chat.calls == []


def test_missing_prompt_eval_count_fails_closed(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No count is not evidence of no truncation, and it must beat schema validation."""
    chat = FakeChat(AIMessage(content="not json at all"))
    install(monkeypatch, chat)

    with pytest.raises(ContextBudgetExceeded, match="no prompt_eval_count"):
        structured_call(
            role="critic", schema=CriticVerdict, system="rules", user="question", cfg=cfg
        )

    assert len(chat.calls) == 1


@pytest.mark.parametrize("count", [None, "2050", True, 2050.0])
def test_unusable_metadata_counts_as_missing(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch, count: Any
) -> None:
    install(monkeypatch, FakeChat(with_metadata(VERDICT, count)))

    with pytest.raises(ContextBudgetExceeded, match="no prompt_eval_count"):
        structured_call(
            role="critic", schema=CriticVerdict, system="rules", user="question", cfg=cfg
        )


def test_count_at_the_shift_limit_is_rejected(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Measured case: the runner counts what it kept, so it reports limit-1, not limit."""
    install(monkeypatch, FakeChat(with_count(VERDICT, LIMIT - PROMPT_COUNT_SLACK)))

    with pytest.raises(ContextBudgetExceeded, match="shift limit"):
        structured_call(
            role="critic", schema=CriticVerdict, system="rules", user="question", cfg=cfg
        )


@pytest.mark.parametrize("make_message", [with_count, with_metadata])
def test_a_proven_intact_response_returns_the_validated_verdict(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch, make_message: Any
) -> None:
    install(monkeypatch, FakeChat(make_message(VERDICT, 700)))

    verdict = structured_call(
        role="critic", schema=CriticVerdict, system="rules", user="question", cfg=cfg
    )

    assert isinstance(verdict, CriticVerdict)
    assert verdict.status == "PASS"


def test_collect_usage_sums_prompt_and_completion_tokens(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    install(monkeypatch, FakeChat(with_metadata(VERDICT, 700)))

    with collect_usage() as usage:
        structured_call(
            role="critic", schema=CriticVerdict, system="rules", user="q", cfg=cfg
        )
        structured_call(
            role="critic", schema=CriticVerdict, system="rules", user="q", cfg=cfg
        )

    assert (usage.prompt_tokens, usage.completion_tokens) == (1400, 6)


def test_collect_usage_reads_the_usage_metadata_path_too(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    install(monkeypatch, FakeChat(with_count(VERDICT, 700)))

    with collect_usage() as usage:
        structured_call(
            role="critic", schema=CriticVerdict, system="rules", user="q", cfg=cfg
        )

    assert (usage.prompt_tokens, usage.completion_tokens) == (700, 1)


def test_call_carries_the_ollama_contract(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    chat = FakeChat(with_count(VERDICT, 700))
    install(monkeypatch, chat)

    structured_call(
        role="critic", schema=CriticVerdict, system="rules", user="question", cfg=cfg
    )

    (call,) = chat.calls
    assert call["format"] == CriticVerdict.model_json_schema()
    assert call["think"] is False
    assert call["keep_alive"] == cfg.models.keep_alive
    assert call["options"] == {
        "temperature": 0.0,
        "seed": cfg.models.seed,
        "num_ctx": NUM_CTX,
        "num_predict": cfg.models.critic.num_predict,
        "top_p": 1.0,
        "repeat_penalty": 1.0,
    }
    system, human = call["messages"]
    assert (system.content, human.content) == ("rules", "question")


def test_validate_none_returns_the_raw_response(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The drafter owns per-claim parsing, so the transport must not parse for it."""
    raw = '{"claims": [], "unanswerable_aspects": []}'
    install(monkeypatch, FakeChat(with_count(raw, 700)))

    text = structured_call(
        role="drafter",
        schema=CriticVerdict,
        system="rules",
        user="question",
        cfg=cfg,
        validate=None,
    )

    assert text == raw


def test_validation_error_propagates_for_the_caller_to_map(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gate C maps a bad verdict to CRITIC_ERROR; it never becomes a PASS."""
    bad_verdict = '{"status": "PASS", "flaw_category": "CAUSAL_LEAP"}'
    install(monkeypatch, FakeChat(with_count(bad_verdict, 700)))

    with pytest.raises(ValidationError):
        structured_call(
            role="critic", schema=CriticVerdict, system="rules", user="question", cfg=cfg
        )


def test_non_text_content_is_a_schema_violation(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    message = AIMessage(
        content=[{"type": "text", "text": "fenced"}],
        usage_metadata={"input_tokens": 700, "output_tokens": 1, "total_tokens": 701},
    )
    install(monkeypatch, FakeChat(message))

    with pytest.raises(SchemaViolation):
        structured_call(
            role="critic", schema=CriticVerdict, system="rules", user="question", cfg=cfg
        )


@pytest.mark.parametrize(
    ("role", "error"),
    [
        ("drafter", DrafterUnavailable),
        ("critic", CriticUnavailable),
        ("rewriter", ModelUnavailable),
    ],
)
def test_transport_failure_is_role_specific(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch, role: Any, error: type[Exception]
) -> None:
    install(monkeypatch, FakeChat(error=httpx.ConnectError("connection refused")))

    with pytest.raises(error):
        structured_call(
            role=role, schema=CriticVerdict, system="rules", user="question", cfg=cfg
        )


def test_prompt_exactly_at_the_budget_is_admitted(
    cfg: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guard has no off-by-one: the estimate equalling the budget is allowed."""
    install(monkeypatch, FakeChat(with_count(VERDICT, 700)))
    # The prompt is system + "\n" + user, so one char goes to the separator.
    at_budget = "x" * (usable_prompt_tokens(NUM_CTX) * 3 - 1)

    verdict = structured_call(
        role="critic", schema=CriticVerdict, system=at_budget, user="", cfg=cfg
    )

    assert isinstance(verdict, CriticVerdict)
