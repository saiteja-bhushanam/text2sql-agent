"""Salesforce REST client: OAuth token generation and error classification.

This module raises *typed* errors; the LangGraph agents decide what to do with each (see errors.py):
  * transient (network, timeout, 429/5xx, concurrent limit) -> TransientError  -> graph RetryPolicy (exponential backoff)
  * expired/invalid session (401)                          -> handled here: a new token is generated, request replayed once
  * bad SOQL (400 MALFORMED_QUERY / INVALID_FIELD / ...)   -> QueryError       -> graph loops back to the LLM
  * everything else (403, 404, bad credentials, API limit) -> FatalError / CredentialsError -> graph stops
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import requests

from .errors import (
    AuthError,
    CredentialsError,
    FatalError,
    QueryError,
    SalesforceError,
    TransientError,
)

DEFAULT_API_VERSION = "62.0"
_TRANSIENT_STATUS = {429, 500, 502, 503, 504}
# Salesforce error codes that mean "the query itself is the problem", whatever the HTTP status
_QUERY_CODES = {"MALFORMED_QUERY", "INVALID_FIELD", "INVALID_TYPE", "INVALID_QUERY_FILTER_OPERATOR",
                "QUERY_TIMEOUT", "INVALID_OPERATOR_FOR_FIELD", "NUMBER_OUTSIDE_VALID_RANGE"}


# --------------------------------------------------------------------------- OAuth tokens


class TokenManager:
    """Generates, caches and refreshes the OAuth access token.

    * refresh_token given  -> OAuth "refresh_token" grant
    * otherwise            -> OAuth "client_credentials" grant (External Client App / Connected App
                              with the Client Credentials flow enabled and a run-as user)
    The token is regenerated proactively after `ttl` seconds and reactively on a 401.
    """

    def __init__(self, login_url: str, client_id: str, client_secret: str | None = None,
                 refresh_token: str | None = None, http: Any = None, ttl: float = 1500.0,
                 clock=time.monotonic, timeout: float = 30.0):
        self.login_url = login_url.rstrip("/")
        self.client_id = client_id
        self.client_secret = client_secret
        self.refresh_token = refresh_token
        self.http = http or requests.Session()
        self.ttl = ttl
        self.clock = clock
        self.timeout = timeout
        self._lock = threading.Lock()
        self._token: str | None = None
        self._instance_url: str | None = None
        self._expires_at = 0.0
        self.generated = 0  # how many tokens we have minted (handy for tests / logging)

    def get(self) -> tuple[str, str]:
        with self._lock:
            if self._token is None or self.clock() >= self._expires_at:
                self._generate()
            return self._token, self._instance_url  # type: ignore[return-value]

    def invalidate(self) -> None:
        with self._lock:
            self._token = None

    def _generate(self) -> None:
        if self.refresh_token:
            data = {"grant_type": "refresh_token", "client_id": self.client_id,
                    "refresh_token": self.refresh_token}
            if self.client_secret:
                data["client_secret"] = self.client_secret
        else:
            if not self.client_secret:
                raise CredentialsError("client_credentials flow needs a client secret")
            data = {"grant_type": "client_credentials", "client_id": self.client_id,
                    "client_secret": self.client_secret}
        try:
            resp = self.http.request("POST", f"{self.login_url}/services/oauth2/token",
                                     data=data, timeout=self.timeout)
        except requests.RequestException as exc:
            raise TransientError(f"token endpoint unreachable: {exc}") from exc

        if resp.status_code == 200:
            body = resp.json()
            self._token = body["access_token"]
            self._instance_url = body["instance_url"].rstrip("/")
            self._expires_at = self.clock() + self.ttl
            self.generated += 1
            return
        body = _json(resp)
        if resp.status_code in _TRANSIENT_STATUS:
            raise TransientError("token endpoint unavailable", resp.status_code,
                                 retry_after=_retry_after(resp))
        raise CredentialsError(
            (body.get("error_description") if isinstance(body, dict) else None) or resp.text[:200],
            resp.status_code, body.get("error") if isinstance(body, dict) else None)


# --------------------------------------------------------------------------- client


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[dict]
    total_size: int
    truncated: bool


@dataclass
class SalesforceClient:
    tokens: TokenManager
    api_version: str | None = None
    http: Any = field(default_factory=requests.Session)
    timeout: float = 60.0

    @classmethod
    def from_env(cls) -> "SalesforceClient":
        """SF_LOGIN_URL, SF_CLIENT_ID, SF_CLIENT_SECRET, [SF_REFRESH_TOKEN], [SF_API_VERSION]."""
        return cls.from_mapping(os.environ)

    @classmethod
    def from_mapping(cls, env) -> "SalesforceClient":
        """Same keys as from_env, from any mapping (e.g. a Secrets Manager JSON secret)."""
        missing = [k for k in ("SF_LOGIN_URL", "SF_CLIENT_ID") if not env.get(k)]
        if missing or not (env.get("SF_CLIENT_SECRET") or env.get("SF_REFRESH_TOKEN")):
            raise CredentialsError("Set SF_LOGIN_URL, SF_CLIENT_ID and SF_CLIENT_SECRET "
                                   "(or SF_REFRESH_TOKEN). Missing: " + ", ".join(
                                       missing or ["SF_CLIENT_SECRET/SF_REFRESH_TOKEN"]))
        http = requests.Session()
        tokens = TokenManager(env["SF_LOGIN_URL"], env["SF_CLIENT_ID"], env.get("SF_CLIENT_SECRET"),
                              env.get("SF_REFRESH_TOKEN"), http=http)
        return cls(tokens, env.get("SF_API_VERSION"), http=http)

    # -- plumbing -------------------------------------------------------------

    def _once(self, method: str, path: str, is_query: bool, **kw) -> Any:
        token, instance = self.tokens.get()
        url = path if path.startswith("http") else instance + path
        try:
            resp = self.http.request(method, url, headers={"Authorization": f"Bearer {token}"},
                                     timeout=self.timeout, **kw)
        except requests.RequestException as exc:  # connection reset, DNS, read timeout...
            raise TransientError(f"network error: {exc}") from exc
        if 200 <= resp.status_code < 300:
            return resp.json()
        raise classify(resp, is_query)

    def _send(self, method: str, path: str, is_query: bool = False, **kw) -> Any:
        """A 401 triggers one token regeneration + replay. Everything else is raised for the graph."""
        for already_refreshed in (False, True):
            try:
                return self._once(method, path, is_query, **kw)
            except AuthError:
                if already_refreshed:
                    raise
                self.tokens.invalidate()  # next _once() generates a brand-new token

    def _base(self) -> str:
        if not self.api_version:
            self.api_version = self._discover_version()
        return f"/services/data/v{self.api_version}"

    def _discover_version(self) -> str:
        try:
            _, instance = self.tokens.get()
            versions = self._once("GET", f"{instance}/services/data/", False)
            return str(versions[-1]["version"])
        except SalesforceError:
            return DEFAULT_API_VERSION

    # -- API ------------------------------------------------------------------

    def list_objects(self) -> list[dict]:
        return self._send("GET", f"{self._base()}/sobjects")["sobjects"]

    def describe(self, name: str) -> dict:
        return self._send("GET", f"{self._base()}/sobjects/{name}/describe")

    def query(self, soql: str, limit: int = 200) -> QueryResult:
        page = self._send("GET", f"{self._base()}/query", is_query=True, params={"q": soql})
        total = page.get("totalSize", 0)
        rows = [flatten(r) for r in page.get("records", [])]
        while not page.get("done", True) and len(rows) < limit and page.get("nextRecordsUrl"):
            page = self._send("GET", page["nextRecordsUrl"], is_query=True)
            rows += [flatten(r) for r in page.get("records", [])]
        truncated = len(rows) > limit or not page.get("done", True)
        rows = rows[:limit]
        columns = list(dict.fromkeys(k for r in rows for k in r))
        return QueryResult(columns, rows, total, truncated)


# --------------------------------------------------------------------------- helpers


def classify(resp: Any, is_query: bool) -> SalesforceError:
    """Map an error response to the exception type that selects the recovery strategy."""
    body = _json(resp)
    first = body[0] if isinstance(body, list) and body else {}
    code = first.get("errorCode") if isinstance(first, dict) else None
    msg = (first.get("message") if isinstance(first, dict) else None) or resp.text[:500]
    status = resp.status_code

    if is_query and code in _QUERY_CODES:
        return QueryError(msg, status, code)
    if status == 401 or code == "INVALID_SESSION_ID":
        return AuthError(msg, status, code)
    if code == "REQUEST_LIMIT_EXCEEDED" and "concurrent" in msg.lower():
        return TransientError(msg, status, code, _retry_after(resp))
    if status in _TRANSIENT_STATUS:
        return TransientError(msg, status, code, _retry_after(resp))
    if is_query and status == 400:
        return QueryError(msg, status, code)
    return FatalError(msg, status, code)  # 403 (permissions / daily API limit), 404, ...


def flatten(record: dict) -> dict:
    """Drop 'attributes' and turn parent records into dotted columns (Account.Name)."""
    out: dict = {}
    for key, value in record.items():
        if key == "attributes":
            continue
        if isinstance(value, dict) and "attributes" in value:           # parent record
            for k, v in flatten(value).items():
                out[f"{key}.{k}"] = v
        elif isinstance(value, dict) and "records" in value:            # child subquery
            out[key] = [flatten(r) for r in value["records"]]
        else:
            out[key] = value
    return out


def _json(resp: Any) -> Any:
    try:
        return resp.json()
    except ValueError:
        return None


def _retry_after(resp: Any) -> float | None:
    try:
        return float(resp.headers.get("Retry-After"))
    except (TypeError, ValueError, AttributeError):
        return None
