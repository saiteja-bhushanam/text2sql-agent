"""The public entry point: the schema agent's graph feeds the SQL agent's graph inside one parent graph.

    START -> [ schema_agent: retrieve -> select -> describe ] -> [ sql_agent: generate -> validate -> execute ] -> END
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from .catalog import Catalog
from .errors import SalesforceError
from .providers import build_llm
from .salesforce import SalesforceClient
from .schema_agent import SchemaAgent
from .sql_agent import SQLAgent
from .state import AgentState, default_retry_policy


@dataclass
class AgentResult:
    question: str
    ok: bool
    soql: str | None = None
    columns: list[str] = field(default_factory=list)
    rows: list[dict] = field(default_factory=list)
    total_size: int = 0
    truncated: bool = False
    error: str | None = None
    blocked: bool = False                                     # a Bedrock guardrail stopped the request
    attempts: list[dict] = field(default_factory=list)
    candidates: list[str] = field(default_factory=list)       # what hybrid search shortlisted
    selected: dict[str, str] = field(default_factory=dict)    # what the schema agent picked, and why
    schema_text: str = ""                                     # what the SQL agent was told about them


class TextToSQLAgent:
    def __init__(
        self,
        catalog: str | Path | Catalog,
        sf: SalesforceClient | None = None,
        llm: BaseChatModel | None = None,
        embeddings=None,
        max_attempts: int = 4,
        row_limit: int = 200,
        top_k: int = 8,
        sample_rows: int = 0,
        retry=None,
    ):
        """
        catalog: path to the catalog JSON (or a Catalog) used for BM25 + cosine object search.
        retry: a langgraph RetryPolicy for transient Salesforce failures (default: 4 tries, 0.5s -> 20s, jitter).
        """
        self.catalog = catalog if isinstance(catalog, Catalog) else Catalog.load(catalog)
        self.sf = sf or SalesforceClient.from_env()
        self.llm = llm or build_llm()      # TEXT2SQL_LLM_PROVIDER: anthropic (default) | bedrock (+ guardrail)
        self.retry = retry or default_retry_policy()
        self.schema_agent = SchemaAgent(self.sf, self.llm, self.catalog, embeddings, top_k,
                                        sample_rows=sample_rows, retry=self.retry)
        self.sql_agent = SQLAgent(self.schema_agent, max_attempts, row_limit, self.retry)
        self.graph = self._build()

    def _build(self):
        g = StateGraph(AgentState)
        g.add_node("schema_agent", self.schema_agent.graph)
        g.add_node("sql_agent", self.sql_agent.graph)
        g.add_edge(START, "schema_agent")
        g.add_conditional_edges("schema_agent", lambda s: END if s.get("status") == "failed" else "sql_agent",
                                ["sql_agent", END])
        g.add_edge("sql_agent", END)
        return g.compile()

    def ask(self, question: str) -> AgentResult:
        state: dict = {"question": question}
        escaped: SalesforceError | None = None
        try:
            # subgraphs=True also yields the inner graphs' states, so partial progress survives a crash
            for _ns, state in self.graph.stream({"question": question}, stream_mode="values", subgraphs=True):
                pass
        except SalesforceError as exc:    # TransientError that outlived every RetryPolicy attempt
            escaped = exc
        error = state.get("error")
        if escaped is not None:
            error = f"{type(escaped).__name__}: {escaped} (retries exhausted)"
        return AgentResult(
            question=question, ok=state.get("status") == "ok" and escaped is None,
            soql=state.get("soql"), columns=state.get("columns", []), rows=state.get("rows", []),
            total_size=state.get("total_size", 0), truncated=state.get("truncated", False), error=error,
            blocked=bool(state.get("blocked")),
            attempts=state.get("attempts", []), candidates=state.get("candidates", []),
            selected=state.get("selected", {}), schema_text=state.get("schema_text", ""))
