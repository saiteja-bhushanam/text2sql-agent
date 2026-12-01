"""Amazon Bedrock Guardrails, integrated through Converse `guardrailConfig` (+ `guardContent`).

How it is wired
  * Every LLM call goes through ChatBedrockConverse(guardrail_config=...), so the guardrail screens the
    request and the model's reply on every call: content filters, PII/PHI masking, prompt-attack detection.
  * The user's question is sent in a `guardContent` block. That is how Converse is told which text is
    untrusted user input: the PROMPT_ATTACK filter only inspects tagged input. Schema text and error
    feedback are developer-controlled and deliberately left outside the tag.
  * When the guardrail intervenes, Converse answers HTTP 200 with stopReason "guardrail_intervened" and
    the guardrail's blocked-message text. The graph treats that as a hard stop: nothing reaches Salesforce.

What this does NOT cover (by design of the Converse mode): Salesforce result rows never pass through the
model, so they are not scanned or masked. See README -> "What the guardrails do not cover".
"""

from __future__ import annotations

import os

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage

# Converse stop reasons that mean "the model/guardrail did not give an answer"
_BLOCKED_STOP_REASONS = {"guardrail_intervened"}
_REFUSED_STOP_REASONS = {"refusal", "content_filtered"}


def guardrail_config_from_env() -> dict | None:
    """BEDROCK_GUARDRAIL_ID + BEDROCK_GUARDRAIL_VERSION -> Converse guardrailConfig (None if unset)."""
    gid = os.environ.get("BEDROCK_GUARDRAIL_ID", "").strip()
    if not gid:
        return None
    version = os.environ.get("BEDROCK_GUARDRAIL_VERSION", "").strip()
    if not version or version.upper() == "DRAFT":
        # DRAFT is mutable; a silent edit would change production behaviour. Omitting the version is a silent no-op.
        raise ValueError("BEDROCK_GUARDRAIL_VERSION must be a numbered version (e.g. '1'), not empty or DRAFT.")
    # trace stays disabled: trace output echoes the original PII / harmful text that tripped a filter
    return {"guardrailIdentifier": gid, "guardrailVersion": version, "trace": "disabled"}


def is_guarded(llm: BaseChatModel) -> bool:
    return bool(getattr(llm, "guardrail_config", None))


def user_message(llm: BaseChatModel, context: str, question: str) -> HumanMessage:
    """A user turn made of trusted `context` plus the untrusted `question`.

    On a guarded model the question is wrapped in a guardContent block, so the guardrail evaluates exactly
    that text (and the model's reply). On any other model it is plain text with the same wording.
    """
    if is_guarded(llm):
        return HumanMessage(content=[
            {"type": "text", "text": f"{context}\n\nQuestion:"},
            {"guardContent": {"text": {"text": question}}},
        ])
    return HumanMessage(f"{context}\n\nQuestion: {question}")


def _stop(reply: AIMessage) -> str | None:
    return reply.response_metadata.get("stopReason") or reply.response_metadata.get("stop_reason")


def intervened(reply: AIMessage) -> bool:
    """True when a guardrail (not the model) replaced the answer."""
    return _stop(reply) in _BLOCKED_STOP_REASONS


def block_reason(reply: AIMessage) -> str | None:
    """Why the reply should not be used, or None if it is a normal answer."""
    stop = _stop(reply)
    if stop in _BLOCKED_STOP_REASONS:
        return f"Blocked by guardrails: {reply.text.strip() or 'the request violated a guardrail policy'}"
    if stop in _REFUSED_STOP_REASONS:
        return "The model refused this request."
    return None
