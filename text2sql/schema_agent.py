"""Agent 1 (a LangGraph graph): understand the catalog, then retrieve everything about the chosen objects.

    START -> retrieve -> select -> describe -> END

  retrieve  hybrid BM25 + cosine search over the catalog JSON -> shortlist of candidate objects
  select    Claude reads the shortlist (name, label, description, keywords) and picks what the question needs
  describe  live Salesforce describe of the picked objects: fields, data types, lengths, nullability,
            picklist values, lookup relationships, child relationships -> `schema_text`
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, replace

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langgraph.graph import END, START, StateGraph

from .catalog import Catalog
from .errors import SalesforceError
from .guardrails import block_reason, intervened, user_message
from .retrieval import HybridObjectSearch
from .salesforce import SalesforceClient
from .state import AgentState, default_retry_policy

SELECT_SYSTEM = """You are a Salesforce data analyst. You are given a shortlist of Salesforce objects \
(API name, label, description, keywords) retrieved for a user question. Decide which of them are needed \
to answer the question, including objects whose fields are only reachable through relationships.

Reply with JSON only, in exactly this shape:
{"domain_summary": "<1-2 sentences on what this org's data looks like, as relevant to the question>",
 "objects": [{"name": "<API name from the shortlist>", "why": "<short reason>"}]}
Only use API names that appear in the shortlist. Prefer few objects, but never omit one that is needed."""


# --------------------------------------------------------------------------- metadata


@dataclass
class FieldInfo:
    name: str
    label: str
    type: str
    length: int = 0
    nillable: bool = True
    reference_to: list[str] = field(default_factory=list)
    relationship_name: str | None = None
    picklist_values: list[str] = field(default_factory=list)

    def render(self) -> str:
        t = f"{self.type}({self.length})" if self.type in ("string", "textarea") and self.length else self.type
        parts = [f"{self.name} {t}"]
        if not self.nillable:
            parts.append("required")
        if self.reference_to:
            targets = "|".join(self.reference_to)
            parts.append(f"-> {targets} (path: {self.relationship_name}.<field>)" if self.relationship_name
                         else f"-> {targets}")
        if self.picklist_values:
            more = "…" if len(self.picklist_values) > 12 else ""
            parts.append("[" + ", ".join(self.picklist_values[:12]) + more + "]")
        line = " ".join(parts)
        if self.label and self.label.lower().replace(" ", "") != self.name.lower().replace("_", ""):
            line += f"  -- {self.label}"
        return line


@dataclass
class ObjectInfo:
    name: str
    label: str
    description: str
    fields: list[FieldInfo]
    child_relationships: dict[str, str] = field(default_factory=dict)   # relationshipName -> child object
    sample_rows: list[dict] = field(default_factory=list)
    why_relevant: str = ""

    def field_map(self) -> dict[str, FieldInfo]:
        return {f.name.lower(): f for f in self.fields}

    def relationship_map(self) -> dict[str, FieldInfo]:
        return {f.relationship_name.lower(): f for f in self.fields if f.relationship_name}

    def render(self) -> str:
        lines = [f"OBJECT {self.name}" + (f" -- {self.description}" if self.description else "")]
        if self.why_relevant:
            lines.append(f"  relevance: {self.why_relevant}")
        lines.append("  fields:")
        lines += [f"    - {f.render()}" for f in self.fields]
        if self.child_relationships:
            lines.append("  child relationships (use as FROM name inside a subquery):")
            lines += [f"    - {rel} -> {child}" for rel, child in list(self.child_relationships.items())[:60]]
        if self.sample_rows:
            lines.append("  sample rows:")
            lines += [f"    {json.dumps(r, default=str)}" for r in self.sample_rows]
        return "\n".join(lines)


# --------------------------------------------------------------------------- agent


class SchemaAgent:
    def __init__(
        self,
        sf: SalesforceClient,
        llm: BaseChatModel,
        catalog: Catalog,
        embeddings=None,
        top_k: int = 8,
        fallback_picks: int = 3,
        sample_rows: int = 0,
        retry=None,
    ):
        """
        top_k: size of the BM25+cosine shortlist shown to the LLM.
        fallback_picks: if the LLM returns nothing usable, use this many top hits.
        sample_rows: >0 pulls that many example records per object (off by default: PII).
        """
        self.sf, self.llm, self.catalog = sf, llm, catalog
        self.fallback_picks, self.sample_rows = fallback_picks, sample_rows
        self.retry = retry or default_retry_policy()
        self.search = HybridObjectSearch(catalog, embeddings, k=top_k)
        self._all: dict[str, str] | None = None
        self._describe_cache: dict[str, ObjectInfo] = {}
        self.graph = self._build()

    def _build(self):
        g = StateGraph(AgentState)
        g.add_node("retrieve", self._retrieve)
        g.add_node("select", self._select)
        g.add_node("describe", self._describe, retry_policy=self.retry)   # talks to Salesforce
        g.add_edge(START, "retrieve")
        g.add_edge("retrieve", "select")
        g.add_conditional_edges("select", lambda s: END if s.get("status") == "failed" else "describe",
                                ["describe", END])
        g.add_edge("describe", END)
        return g.compile()

    # -- graph nodes ----------------------------------------------------------

    def _retrieve(self, state: AgentState) -> dict:
        return {"candidates": self.search.search(state["question"])}

    def _select(self, state: AgentState) -> dict:
        lines = []
        for name in state["candidates"]:
            e = self.catalog.entries[name]
            line = f"- {name}" + (f" ({e.label})" if e.label and e.label != name else "")
            if e.description:
                line += f": {e.description}"
            if e.keywords:
                line += f" [keywords: {', '.join(e.keywords)}]"
            lines.append(line)
        context = "Shortlist:\n" + "\n".join(lines)
        reply = self.llm.invoke([SystemMessage(SELECT_SYSTEM), user_message(self.llm, context, state["question"])])
        if reason := block_reason(reply):       # guardrail intervened / model refused: stop before any Salesforce call
            return {"status": "failed", "error": reason, "blocked": intervened(reply)}
        data = _extract_json(reply.text)

        selected: dict[str, str] = {}
        for item in data.get("objects", []) if isinstance(data, dict) else []:
            name = item.get("name") if isinstance(item, dict) else None
            if name in state["candidates"]:
                selected[name] = str(item.get("why", ""))
        if not selected:  # model gave nothing usable: trust the retrieval ranking
            selected = {n: "top hybrid-search hit" for n in state["candidates"][: self.fallback_picks]}
        return {"selected": selected, "domain_summary": str(data.get("domain_summary", "")) if isinstance(data, dict) else ""}

    def _describe(self, state: AgentState) -> dict:
        infos = []
        for name, why in state["selected"].items():
            real = self.resolve_object(name)
            if real is None:          # in the catalog JSON but not queryable in this org (stale catalog)
                continue
            info = self.describe(real)
            infos.append(replace(info, why_relevant=why, sample_rows=self._samples(real)))
        if not infos:
            return {"status": "failed", "error": "None of the selected objects exist in this Salesforce org. "
                                                 "Refresh the catalog with `text2sql build-catalog`."}
        head = "Query language: SOQL (Salesforce Object Query Language)"
        if state.get("domain_summary"):
            head += f"\nOrg context: {state['domain_summary']}"
        return {"schema_text": head + "\n\n" + "\n\n".join(i.render() for i in infos), "status": "running"}

    # -- Salesforce metadata (also used directly by the SQL agent's validator) --

    def all_objects(self) -> dict[str, str]:
        """Every queryable object in the org: API name -> label."""
        if self._all is None:
            self._all = {o["name"]: o.get("label", "") for o in self.sf.list_objects() if o.get("queryable")}
        return self._all

    def resolve_object(self, name: str) -> str | None:
        wanted = name.strip().lower()
        return next((o for o in self.all_objects() if o.lower() == wanted), None)

    def describe(self, name: str) -> ObjectInfo:
        real = self.resolve_object(name) or name
        if real not in self._describe_cache:
            raw = self.sf.describe(real)
            entry = self.catalog.entries.get(real)
            self._describe_cache[real] = ObjectInfo(
                name=raw.get("name", real),
                label=raw.get("label", ""),
                description=(entry.description if entry and entry.description else raw.get("label", "")),
                fields=[FieldInfo(
                    name=f["name"], label=f.get("label", ""), type=f.get("type", ""),
                    length=f.get("length", 0) or 0, nillable=bool(f.get("nillable", True)),
                    reference_to=list(f.get("referenceTo") or []), relationship_name=f.get("relationshipName"),
                    picklist_values=[p["value"] for p in f.get("picklistValues", []) if p.get("active", True)],
                ) for f in raw.get("fields", [])],
                child_relationships={c["relationshipName"]: c["childSObject"]
                                     for c in raw.get("childRelationships", []) if c.get("relationshipName")},
            )
        return self._describe_cache[real]

    def _samples(self, name: str) -> list[dict]:
        if self.sample_rows <= 0:
            return []
        try:
            return self.sf.query(f"SELECT FIELDS(STANDARD) FROM {name} LIMIT {self.sample_rows}",
                                 limit=self.sample_rows).rows
        except SalesforceError:
            return []


def _extract_json(text: str):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
