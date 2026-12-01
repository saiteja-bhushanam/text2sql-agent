"""State shared by both agents. Sharing one schema is the tight coupling: the SQL agent's graph reads
exactly what the schema agent's graph wrote (`schema_text`, `selected`) with no adapter in between."""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from langgraph.types import RetryPolicy

from .errors import TransientError


class AgentState(TypedDict, total=False):
    question: str
    # --- written by the schema agent ---
    candidates: list[str]               # hybrid BM25 + cosine shortlist, best first
    selected: dict[str, str]            # object API name -> why the LLM chose it
    domain_summary: str
    schema_text: str                    # fields, data types, picklists, relationships of the selected objects
    # --- written by the SQL agent ---
    messages: Annotated[list[AnyMessage], add_messages]   # the LLM conversation, incl. error feedback
    soql: str
    checked_soql: str
    attempts: Annotated[list[dict], operator.add]         # {"soql", "stage": validation|salesforce|ok, "error"}
    columns: list[str]
    rows: list[dict]
    total_size: int
    truncated: bool
    # --- control ---
    status: str                         # running | retry | ok | failed
    error: str
    blocked: bool                       # a Bedrock guardrail intervened


def default_retry_policy(**overrides) -> RetryPolicy:
    """Exponential backoff with jitter (0.5s, 1s, 2s ...) for TransientError only."""
    params = dict(initial_interval=0.5, backoff_factor=2.0, max_interval=20.0, max_attempts=4,
                  jitter=True, retry_on=TransientError)
    params.update(overrides)
    return RetryPolicy(**params)
