"""Schema-constrained Ollama transport, guarded before and after every call.

``structured_call`` is the only place in the engine that constructs a ``ChatOllama``
(spec.md §3.2, §5, §10.1). Two guards bracket the request, and they are not
interchangeable:

- ``assert_prompt_fits`` runs *before* it, on the exact rendered prompt. It is an estimate
  (``PROMPT_CHARS_PER_TOKEN``), so it can be wrong in the optimistic direction; it exists to
  stop a request that is already too long.
- ``assert_not_truncated`` runs *after* it, on the response's ``prompt_eval_count``. That is
  the exact evidence, and it fails closed when the field is absent or unusable: a missing
  count is not proof that the middle of the prompt survived.

Order matters. Truncation is checked before the schema is validated, because a truncated
prompt means the model generated without the closed-world system rules — a well-formed
verdict from that call is still not one the engine may use. Validation errors propagate as
pydantic ``ValidationError`` rather than ``SchemaViolation``: Gate C maps them to
``CRITIC_ERROR`` per claim (spec.md §11.4), while drafts pass ``validate=None`` and leave the
envelope and per-claim parsing to ``graph.draft_validation.parse_draft`` (spec.md §10.2).
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Final, Literal, TypeVar, cast, overload

from httpx import HTTPError
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama
from ollama import ResponseError
from pydantic import BaseModel

from config import AppConfig, LlmRoleCfg
from errors import (
    CriticUnavailable,
    DrafterUnavailable,
    ModelUnavailable,
    SchemaViolation,
)
from llm.budget import assert_not_truncated, assert_prompt_fits

log = logging.getLogger(__name__)

LlmRole = Literal["rewriter", "drafter", "critic"]

#: Hosted endpoints are forbidden in the request path (CLAUDE.md §5). Pinned rather than
#: inherited, so ``OLLAMA_HOST`` cannot redirect a request off the machine.
OLLAMA_BASE_URL: Final = "http://127.0.0.1:11434"

ModelT = TypeVar("ModelT", bound=BaseModel)


class _SchemaDefault:
    """Marks ``validate`` as omitted: validate against ``schema`` (the default).

    A sentinel, not ``None``, because ``validate=None`` is meaningful and different: it
    returns the raw response text so the caller owns parsing (spec.md §10.1).
    """

    __slots__ = ()


_SCHEMA_DEFAULT: Final = _SchemaDefault()

#: Transport failures abort the request under the role's own exception (spec.md §12.4).
_ROLE_ERRORS: Final[dict[LlmRole, type[ModelUnavailable]]] = {
    "rewriter": ModelUnavailable,
    "drafter": DrafterUnavailable,
    "critic": CriticUnavailable,
}


def response_prompt_eval_count(resp: AIMessage) -> int | None:
    """Read ``prompt_eval_count`` from an Ollama response, or ``None`` when it is absent.

    ``langchain-ollama`` exposes the count as ``response_metadata["prompt_eval_count"]`` and
    derives ``usage_metadata["input_tokens"]`` from the same field, so both are read: a
    transport version that keeps only one must not be able to disable the post-call guard.
    Anything that is not a real integer (including ``bool`` and a numeric string) is treated
    as missing, and missing fails closed in ``assert_not_truncated``.
    """
    count = resp.response_metadata.get("prompt_eval_count")
    if count is None and resp.usage_metadata is not None:
        count = resp.usage_metadata.get("input_tokens")
    if isinstance(count, int) and not isinstance(count, bool):
        return count
    return None


@dataclass
class TokenUsage:
    """Exact prompt and completion token counts reported by Ollama for one phase."""

    prompt_tokens: int = 0
    completion_tokens: int = 0


#: Set only inside ``collect_usage``; ``structured_call`` adds to it when present, so a
#: direct call (tests, scripts) needs no collector and every existing caller is unchanged.
_USAGE: ContextVar[TokenUsage | None] = ContextVar("ollama_token_usage", default=None)


@contextmanager
def collect_usage() -> Iterator[TokenUsage]:
    """Sum the token counts of every ``structured_call`` made inside the block."""
    usage = TokenUsage()
    token = _USAGE.set(usage)
    try:
        yield usage
    finally:
        _USAGE.reset(token)


def _record_usage(prompt_tokens: int, completion_tokens: int) -> None:
    usage = _USAGE.get()
    if usage is not None:
        usage.prompt_tokens += prompt_tokens
        usage.completion_tokens += completion_tokens


def response_output_tokens(resp: AIMessage) -> int | None:
    """Read ``eval_count`` from an Ollama response, or ``None`` when it is absent.

    Same two sources and same strictness as ``response_prompt_eval_count``: a value that
    is not a real integer is treated as missing. Missing completion tokens are recorded as
    zero; unlike the prompt count they are not a truncation signal.
    """
    count = resp.response_metadata.get("eval_count")
    if count is None and resp.usage_metadata is not None:
        count = resp.usage_metadata.get("output_tokens")
    if isinstance(count, int) and not isinstance(count, bool):
        return count
    return None


def _role_config(cfg: AppConfig, role: LlmRole) -> LlmRoleCfg:
    if role == "rewriter":
        return cfg.models.rewriter
    if role == "drafter":
        return cfg.models.drafter
    return cfg.models.critic


def _build_chat(role_cfg: LlmRoleCfg, cfg: AppConfig) -> ChatOllama:
    """The one place a ``ChatOllama`` is constructed (CLAUDE.md §5)."""
    return ChatOllama(
        model=role_cfg.tag,
        base_url=OLLAMA_BASE_URL,
        temperature=0.0,
        client_kwargs={"timeout": cfg.runtime.llm_timeout_s},
    )


@overload
def structured_call(
    *,
    role: LlmRole,
    schema: type[BaseModel],
    system: str,
    user: str,
    cfg: AppConfig,
    validate: None,
) -> str: ...


@overload
def structured_call(
    *,
    role: LlmRole,
    schema: type[ModelT],
    system: str,
    user: str,
    cfg: AppConfig,
    validate: type[ModelT] | _SchemaDefault = ...,
) -> ModelT: ...


def structured_call(
    *,
    role: LlmRole,
    schema: type[BaseModel],
    system: str,
    user: str,
    cfg: AppConfig,
    validate: type[BaseModel] | _SchemaDefault | None = _SCHEMA_DEFAULT,
) -> BaseModel | str:
    """Call Ollama under the §3.2 contract, guarded before and after.

    Raises ``ContextBudgetExceeded`` when the rendered prompt cannot fit the usable window
    (before sending) or when the response's ``prompt_eval_count`` shows the prompt was cut,
    is within one token of the shift limit, or is missing (after). Transport failures raise
    the role's ``ModelUnavailable`` subclass. With ``validate=None`` the raw response text is
    returned; otherwise the response is validated against ``schema`` by default.
    """
    role_cfg = _role_config(cfg, role)
    prompt = f"{system}\n{user}"

    # Pre-call: an estimate, but the only check that can prevent a doomed request.
    estimated = assert_prompt_fits(prompt, num_ctx=role_cfg.num_ctx)

    messages: list[BaseMessage] = [
        SystemMessage(content=system),
        HumanMessage(content=user),
    ]
    chat = _build_chat(role_cfg, cfg)
    try:
        resp = cast(
            AIMessage,
            chat.invoke(
                messages,
                format=schema.model_json_schema(),
                think=False,
                keep_alive=cfg.models.keep_alive,
                options={
                    "temperature": 0.0,
                    "seed": cfg.models.seed,
                    "num_ctx": role_cfg.num_ctx,
                    "num_predict": role_cfg.num_predict,
                    "top_p": 1.0,
                    "repeat_penalty": 1.0,
                },
            ),
        )
    except (HTTPError, ResponseError, OSError) as exc:
        raise _ROLE_ERRORS[role](f"{role} call failed: {exc}") from exc

    # Post-call: the exact check, and it must run before anything believes the content.
    count = response_prompt_eval_count(resp)
    assert_not_truncated(count, num_ctx=role_cfg.num_ctx)
    output_count = response_output_tokens(resp)
    _record_usage(
        count if count is not None else 0,
        output_count if output_count is not None else 0,
    )

    log.debug(
        "ollama %s: prompt~%d tokens, prompt_eval_count=%s, eval_count=%s",
        role,
        estimated,
        count,
        resp.response_metadata.get("eval_count"),
    )

    if not isinstance(resp.content, str):
        raise SchemaViolation(
            f"{role} returned non-text content: {type(resp.content).__name__}"
        )
    text = resp.content

    target = schema if isinstance(validate, _SchemaDefault) else validate
    if target is None:
        return text
    return target.model_validate_json(text)
