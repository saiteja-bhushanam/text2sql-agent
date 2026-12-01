"""Agent 2 (a LangGraph graph): question + schema -> SOQL -> sqlglot validation -> Salesforce -> self-correction.

                 +---------------------------------------------+
                 v                                             |
    START -> generate -> validate -> execute -> END            | feedback (error text appended to the
                 |           |          |                      | conversation, LLM rewrites the query)
                 |           +--error---+----------------------+
                 +-- CANNOT_ANSWER / refusal -> END

Recovery is chosen by error type:
  SoqlValidationError (sqlglot / metadata)  -> feedback to the LLM                (counts as an attempt)
  QueryError (Salesforce rejected the SOQL) -> feedback + field hints to the LLM  (counts as an attempt)
  TransientError                            -> the node is re-run by LangGraph's RetryPolicy with exponential
                                               backoff + jitter; the LLM is not involved
  expired token (401)                       -> SalesforceClient generates a new token and replays once
  FatalError / CredentialsError / ...       -> stop at once; a different query cannot fix them

Tightly coupled to SchemaAgent on purpose: it is built from one, reads the `schema_text` that agent
wrote into the shared state, and validates against that agent's live Salesforce metadata.
"""

from __future__ import annotations

import datetime
import difflib
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from .errors import QueryError, SalesforceError, SoqlValidationError, TransientError
from .guardrails import block_reason, intervened, user_message
from .schema_agent import SchemaAgent
from .soql_validator import SoqlValidator
from .state import AgentState

SYSTEM = """You are an expert Salesforce developer who writes SOQL (not SQL) to answer questions.

Rules:
- Output exactly one read-only SOQL SELECT inside a ```sql code block, with no commentary.
- Use only the objects, fields, relationship names and picklist values from the schema you are given.
- SOQL has NO joins and NO SELECT *: list fields explicitly. COUNT() takes no argument.
- Child-to-parent: use relationship paths, e.g. SELECT Name, Account.Name, Account.Owner.Name FROM Contact.
- Parent-to-child: use a subquery over the child relationship name, e.g.
  SELECT Name, (SELECT LastName FROM Contacts) FROM Account.
- Filtering by related records: WHERE AccountId IN (SELECT AccountId FROM Opportunity WHERE IsWon = true).
- Aggregates: COUNT(), COUNT(Id), COUNT_DISTINCT(f), SUM, AVG, MIN, MAX with GROUP BY / HAVING.
  Give aggregate expressions an alias if you want to ORDER BY them.
- Dates: use date literals (TODAY, THIS_YEAR, LAST_N_DAYS:30, THIS_QUARTER, ...) or YYYY-MM-DD / \
YYYY-MM-DDThh:mm:ssZ without quotes. Strings use single quotes; booleans are true/false.
- Do not use WITH SECURITY_ENFORCED, FOR VIEW/UPDATE, ALL ROWS, INCLUDES/EXCLUDES or bind variables.
- Always add a sensible LIMIT unless the user asked for an aggregate.
- If the question cannot be answered from the schema, reply with exactly: CANNOT_ANSWER: <reason>"""


class SQLAgent:
    def __init__(self, schema_agent: SchemaAgent, max_attempts: int = 4, row_limit: int = 200, retry=None):
        self.schema_agent = schema_agent           # tight coupling: we hold a reference to agent 1
        self.sf = schema_agent.sf
        self.llm = schema_agent.llm
        self.max_attempts = max_attempts
        self.row_limit = row_limit
        self.retry = retry or schema_agent.retry
        self.validator = SoqlValidator(schema_agent, row_limit)
        self.graph = self._build()

    def _build(self):
        g = StateGraph(AgentState)
        g.add_node("generate", self._generate)
        g.add_node("validate", self._validate, retry_policy=self.retry)   # may call Salesforce describe
        g.add_node("execute", self._execute, retry_policy=self.retry)     # Salesforce query
        g.add_node("give_up", self._give_up)
        g.add_edge(START, "generate")
        targets = ["generate", "validate", "execute", "give_up", END]
        g.add_conditional_edges("generate", lambda s: self._route(s, "validate"), targets)
        g.add_conditional_edges("validate", lambda s: self._route(s, "execute"), targets)
        g.add_conditional_edges("execute", lambda s: self._route(s, END), targets)
        g.add_edge("give_up", END)
        return g.compile()

    # -- routing --------------------------------------------------------------

    def _failures(self, state: AgentState) -> int:
        return sum(1 for a in state.get("attempts", []) if a["stage"] != "ok")

    def _route(self, state: AgentState, nxt):
        status = state.get("status")
        if status in ("ok", "failed"):
            return END
        if status == "retry":
            return "generate" if self._failures(state) < self.max_attempts else "give_up"
        return nxt

    # -- nodes ----------------------------------------------------------------

    def _generate(self, state: AgentState) -> dict:
        new_messages = []
        if not state.get("messages"):
            context = f"Today's date: {datetime.date.today().isoformat()}\n\nSchema:\n{state['schema_text']}"
            new_messages.append(user_message(self.llm, context, state["question"]))
        reply: AIMessage = self.llm.invoke([SystemMessage(SYSTEM)] + list(state.get("messages", [])) + new_messages)
        new_messages.append(reply)

        if reason := block_reason(reply):       # guardrail intervened / model refused: nothing is executed
            return {"messages": new_messages, "status": "failed", "error": reason, "blocked": intervened(reply)}
        text = reply.text.strip()
        if text.upper().startswith("CANNOT_ANSWER"):
            return {"messages": new_messages, "status": "failed", "error": text}
        return {"messages": new_messages, "soql": extract_soql(text), "status": "running"}

    def _validate(self, state: AgentState) -> dict:
        soql = state["soql"]
        try:
            checked = self.validator.validate(soql)           # sqlglot + live describe metadata
        except SoqlValidationError as exc:
            return self._feedback(soql, "validation", str(exc), f"Your query was rejected before it ran: {exc}")
        except TransientError:
            raise                                             # LangGraph RetryPolicy: exponential backoff
        except SalesforceError as exc:
            return self._fail(soql, exc)
        return {"checked_soql": checked.soql}

    def _execute(self, state: AgentState) -> dict:
        soql = state["checked_soql"]
        try:
            data = self.sf.query(soql, limit=self.row_limit)
        except QueryError as exc:
            return self._feedback(soql, "salesforce", str(exc),
                                  f"Salesforce rejected the query: {exc}{self._hint(exc)}")
        except TransientError:
            raise                                             # LangGraph RetryPolicy: exponential backoff
        except SalesforceError as exc:                        # fatal, bad credentials, 401 after token refresh
            return self._fail(soql, exc)
        return {"status": "ok", "soql": soql, "attempts": [{"soql": soql, "stage": "ok", "error": None}],
                "columns": data.columns, "rows": data.rows, "total_size": data.total_size,
                "truncated": data.truncated}

    def _give_up(self, state: AgentState) -> dict:
        last = state["attempts"][-1]
        return {"status": "failed", "error": f"gave up after {self.max_attempts} attempts: {last['error']}"}

    # -- helpers --------------------------------------------------------------

    def _feedback(self, soql: str, stage: str, error: str, message: str) -> dict:
        return {"status": "retry",
                "attempts": [{"soql": soql, "stage": stage, "error": error}],
                "messages": [HumanMessage(message + "\nReturn a corrected SOQL query in a ```sql block.")]}

    def _fail(self, soql: str, exc: SalesforceError) -> dict:
        return {"status": "failed", "error": f"{type(exc).__name__}: {exc}",
                "attempts": [{"soql": soql, "stage": "salesforce", "error": str(exc)}]}

    def _hint(self, exc: QueryError) -> str:
        msg = exc.message
        if m := re.search(r"No such column '(\w+)' on entity '(\w+)'", msg):
            return "\n" + self.validator.fields_hint(m.group(2), m.group(1))
        if m := re.search(r"sObject type '(\w+)' is not supported", msg):
            close = difflib.get_close_matches(m.group(1), list(self.schema_agent.all_objects()), n=3)
            return f"\nDid you mean: {', '.join(close)}?" if close else ""
        if exc.code == "QUERY_TIMEOUT":
            return "\nMake the query more selective: add WHERE filters (e.g. on CreatedDate) and a smaller LIMIT."
        return ""


def extract_soql(text: str) -> str:
    m = re.search(r"```(?:sql|soql)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return (m.group(1) if m else text).strip()
