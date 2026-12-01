"""Test doubles: a scripted fake Salesforce HTTP layer and a fake LLM. No network, no credentials."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest
import requests
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from text2sql.agent import TextToSQLAgent
from text2sql.catalog import Catalog, ObjectEntry
from text2sql.retrieval import tokenize
from text2sql.salesforce import SalesforceClient, TokenManager
from text2sql.state import default_retry_policy


INSTANCE = "https://acme.my.salesforce.com"


class FakeResponse:
    def __init__(self, status=200, body=None, headers=None):
        self.status_code = status
        self._body = body
        self.headers = headers or {}
        self.text = json.dumps(body) if body is not None else ""

    def json(self):
        if self._body is None:
            raise ValueError("no body")
        return self._body


def sf_error(status, code, message, headers=None):
    return FakeResponse(status, [{"errorCode": code, "message": message}], headers)


def fld(name, type_="string", **kw):
    d = {"name": name, "label": kw.pop("label", name), "type": type_, "length": kw.pop("length", 0),
         "nillable": kw.pop("nillable", True), "referenceTo": kw.pop("referenceTo", []),
         "relationshipName": kw.pop("relationshipName", None), "picklistValues": kw.pop("picklistValues", [])}
    d.update(kw)
    return d


DESCRIBE = {
    "Account": {"name": "Account", "label": "Account", "fields": [
        fld("Id", "id", nillable=False), fld("Name", "string", length=255, nillable=False),
        fld("Industry", "picklist", picklistValues=[{"value": "Banking", "active": True},
                                                    {"value": "Retail", "active": True}]),
        fld("AnnualRevenue", "currency"), fld("CreatedDate", "datetime"),
        fld("OwnerId", "reference", referenceTo=["User"], relationshipName="Owner"),
    ], "childRelationships": [{"relationshipName": "Contacts", "childSObject": "Contact"},
                              {"relationshipName": "Opportunities", "childSObject": "Opportunity"}]},
    "Contact": {"name": "Contact", "label": "Contact", "fields": [
        fld("Id", "id"), fld("LastName", "string"), fld("Email", "email"),
        fld("AccountId", "reference", referenceTo=["Account"], relationshipName="Account"),
    ], "childRelationships": []},
    "Opportunity": {"name": "Opportunity", "label": "Opportunity", "fields": [
        fld("Id", "id"), fld("Name", "string"), fld("StageName", "picklist"), fld("Amount", "currency"),
        fld("IsWon", "boolean"), fld("CloseDate", "date"),
        fld("AccountId", "reference", referenceTo=["Account"], relationshipName="Account"),
    ], "childRelationships": []},
    "User": {"name": "User", "label": "User", "fields": [fld("Id", "id"), fld("Name", "string")],
             "childRelationships": []},
}
SOBJECTS = [{"name": n, "label": n, "queryable": True} for n in ("Account", "Contact", "Opportunity", "User")] + \
           [{"name": "AccountHistory", "label": "Account History", "queryable": True},
            {"name": "Network", "label": "Network", "queryable": False}]


class FakeSalesforce:
    """Plays the role of requests.Session. Script behaviour via the public queues."""

    def __init__(self):
        self.calls: list[tuple[str, str, dict]] = []
        self.token_queue: list[FakeResponse] = []   # consumed before default token behaviour
        self.query_queue: list = []                 # FakeResponse | Exception | callable(q)->FakeResponse
        self.tokens_issued = 0

    # requests.Session API subset
    def request(self, method, url, **kw):
        self.calls.append((method, url, kw))
        if url.endswith("/services/oauth2/token"):
            if self.token_queue:
                item = self.token_queue.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item
            self.tokens_issued += 1
            return FakeResponse(200, {"access_token": f"tok{self.tokens_issued}", "instance_url": INSTANCE})
        if url.rstrip("/").endswith("/services/data"):
            return FakeResponse(200, [{"version": "61.0"}, {"version": "65.0"}])
        if url.endswith("/sobjects"):
            return FakeResponse(200, {"sobjects": SOBJECTS})
        if m := re.search(r"/sobjects/(\w+)/describe$", url):
            return FakeResponse(200, DESCRIBE[m.group(1)]) if m.group(1) in DESCRIBE else \
                sf_error(404, "NOT_FOUND", "The requested resource does not exist")
        if "/query" in url:
            item = self.query_queue.pop(0)
            if isinstance(item, Exception):
                raise item
            return item(kw.get("params", {}).get("q")) if callable(item) else item
        raise AssertionError(f"unexpected call {method} {url}")

    @property
    def query_calls(self):
        return [kw["params"]["q"] for m, u, kw in self.calls if u.endswith("/query") and "params" in kw]

    @property
    def auth_headers(self):
        return [kw["headers"]["Authorization"] for m, u, kw in self.calls if "headers" in kw]


def ok_query(records, total=None, done=True, next_url=None):
    body = {"totalSize": total if total is not None else len(records), "done": done,
            "records": [{"attributes": {"type": "X"}, **r} for r in records]}
    if next_url:
        body["nextRecordsUrl"] = next_url
    return FakeResponse(200, body)


class ScriptedChat(BaseChatModel):
    """A LangChain chat model that plays back scripted replies and records every prompt it receives."""

    replies: list = Field(default_factory=list)
    calls: list = Field(default_factory=list)
    guardrail_config: dict | None = None      # set it to behave like a guarded ChatBedrockConverse

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(list(messages))
        reply = self.replies.pop(0)
        reply = reply(messages) if callable(reply) else reply
        message = reply if isinstance(reply, AIMessage) else AIMessage(content=reply)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def sent(self, call: int, index: int = -1) -> str:
        """Text of one message of one call (default: the last message); guardContent text is included."""
        content = self.calls[call][index].content
        if isinstance(content, str):
            return content
        return "".join(b.get("text") or b.get("guardContent", {}).get("text", {}).get("text", "") for b in content)

    def guarded_text(self, call: int, index: int = -1) -> list[str]:
        """Only the text that sits inside guardContent blocks (what the guardrail is told to evaluate)."""
        content = self.calls[call][index].content
        return [b["guardContent"]["text"]["text"] for b in content if isinstance(b, dict) and "guardContent" in b] \
            if not isinstance(content, str) else []


def FakeLLM(*replies):
    return ScriptedChat(replies=list(replies))


GUARDRAIL = {"guardrailIdentifier": "gr-test", "guardrailVersion": "1", "trace": "disabled"}


def GuardedLLM(*replies):
    return ScriptedChat(replies=list(replies), guardrail_config=GUARDRAIL)


def intervention(text="Your request was blocked by the content safety policy."):
    return AIMessage(content=text, response_metadata={"stopReason": "guardrail_intervened"})


CONCEPTS = {
    "org": {"account", "company", "customer", "client", "organization", "industry"},
    "deal": {"opportunity", "deal", "pipeline", "stage", "won", "revenue"},
    "person": {"contact", "person", "people", "email", "lastname"},
    "support": {"case", "ticket", "support", "complaint"},
    "user": {"user", "rep", "owner", "employee"},
}


class ConceptEmbeddings(Embeddings):
    """Deterministic stand-in for a real embedding model: words from the same concept group are 'close'."""

    DIM = len(CONCEPTS) + 16

    def _vec(self, text):
        v = np.zeros(self.DIM, dtype=float)
        for tok in tokenize(text):
            hit = False
            for i, words in enumerate(CONCEPTS.values()):
                if tok in words:
                    v[i] += 1.0
                    hit = True
            if not hit:
                v[len(CONCEPTS) + hash(tok) % 16] += 0.05
        n = np.linalg.norm(v)
        return (v / n if n else v).tolist()

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def make_catalog():
    return Catalog({e.name: e for e in [
        ObjectEntry("Account", "Account", "Companies we sell to", ["customer", "company"], ["Name", "Industry"]),
        ObjectEntry("Contact", "Contact", "People who work at an account", ["person"], ["Last Name", "Email"]),
        ObjectEntry("Opportunity", "Opportunity", "Sales deals in the pipeline", ["deal", "revenue"], ["Stage", "Amount"]),
        ObjectEntry("User", "User", "Salesforce users who own records", ["rep", "owner"], ["Full Name"]),
        ObjectEntry("Case", "Case", "Customer support tickets", ["ticket", "complaint"], ["Subject"]),
    ]})


def make_agent(sf, llm, **kw):
    kw.setdefault("retry", default_retry_policy(initial_interval=0.001, max_interval=0.01, jitter=False))
    return TextToSQLAgent(make_catalog(), sf=sf, llm=llm, embeddings=ConceptEmbeddings(), **kw)


def select_reply(*names):
    return json.dumps({"domain_summary": "CRM data", "objects": [{"name": n, "why": "needed"} for n in names]})


def sql_block(soql):
    return f"```sql\n{soql}\n```"


@pytest.fixture
def http():
    return FakeSalesforce()


@pytest.fixture
def sf(http):
    tokens = TokenManager("https://acme.my.salesforce.com", "cid", "secret", http=http)
    return SalesforceClient(tokens, api_version="62.0", http=http)


NETWORK_ERROR = requests.ConnectionError("connection reset")
