"""Error taxonomy. The *type* of an error decides how it is handled:

    TransientError  -> exponential backoff + jitter, same request        (retry.Backoff)
    AuthError       -> generate a fresh OAuth access token, replay once  (salesforce.SalesforceClient)
    QueryError      -> feed the message back to the LLM to rewrite SOQL  (sql_agent.SQLAgent)
    FatalError      -> stop immediately, retrying cannot help
"""

from __future__ import annotations


class SalesforceError(Exception):
    def __init__(self, message: str, status: int | None = None, code: str | None = None):
        super().__init__(message)
        self.message = message
        self.status = status
        self.code = code

    def __str__(self) -> str:
        bits = [b for b in (self.code, self.message) if b]
        return ": ".join(bits) if bits else "Salesforce error"


class TransientError(SalesforceError):
    """Network failure, timeout, 429/5xx, concurrent-request limit. Safe to retry unchanged."""

    def __init__(self, message: str, status: int | None = None, code: str | None = None,
                 retry_after: float | None = None):
        super().__init__(message, status, code)
        self.retry_after = retry_after


class AuthError(SalesforceError):
    """Access token expired or revoked (401 / INVALID_SESSION_ID). Fixed by generating a new token."""


class CredentialsError(SalesforceError):
    """The token endpoint rejected our credentials (invalid_client, invalid_grant, ...). Fatal."""


class QueryError(SalesforceError):
    """Salesforce rejected the SOQL itself (MALFORMED_QUERY, INVALID_FIELD, QUERY_TIMEOUT, ...)."""


class FatalError(SalesforceError):
    """Permissions, API disabled, daily API limit, unknown resource. Retrying cannot help."""


class SoqlValidationError(Exception):
    """Raised by the local sqlglot-based validator, before anything is sent to Salesforce."""
