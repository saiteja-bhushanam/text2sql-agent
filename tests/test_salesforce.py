"""OAuth token generation and error classification. (Backoff itself lives in the graph: see test_agents.py.)"""

import pytest

from conftest import INSTANCE, NETWORK_ERROR, FakeResponse, ok_query, sf_error
from text2sql.errors import AuthError, CredentialsError, FatalError, QueryError, TransientError
from text2sql.salesforce import TokenManager


def test_client_credentials_token_generated_once_and_reused(sf, http):
    http.query_queue += [ok_query([{"Id": "1"}]), ok_query([{"Id": "2"}])]
    sf.query("SELECT Id FROM Account")
    sf.query("SELECT Id FROM Account")
    token_calls = [kw for m, u, kw in http.calls if u.endswith("/oauth2/token")]
    assert len(token_calls) == 1
    assert token_calls[0]["data"] == {"grant_type": "client_credentials", "client_id": "cid", "client_secret": "secret"}
    assert set(http.auth_headers) == {"Bearer tok1"}


def test_refresh_token_flow(http):
    tm = TokenManager("https://login.salesforce.com", "cid", None, refresh_token="rt", http=http)
    assert tm.get() == ("tok1", INSTANCE)
    assert http.calls[0][2]["data"] == {"grant_type": "refresh_token", "client_id": "cid", "refresh_token": "rt"}


def test_token_proactively_regenerated_after_ttl(http):
    now = [0.0]
    tm = TokenManager("https://x", "cid", "s", http=http, ttl=100, clock=lambda: now[0])
    assert tm.get()[0] == "tok1"
    now[0] = 99
    assert tm.get()[0] == "tok1"
    now[0] = 101
    assert tm.get()[0] == "tok2"


def test_401_generates_new_token_and_replays_once(sf, http):
    http.query_queue += [sf_error(401, "INVALID_SESSION_ID", "Session expired or invalid"), ok_query([{"Id": "1"}])]
    assert sf.query("SELECT Id FROM Account").rows == [{"Id": "1"}]
    assert http.auth_headers == ["Bearer tok1", "Bearer tok2"]   # the replay used a freshly generated token


def test_second_401_is_not_replayed_forever(sf, http):
    http.query_queue += [sf_error(401, "INVALID_SESSION_ID", "bad")] * 2
    with pytest.raises(AuthError):
        sf.query("SELECT Id FROM Account")
    assert http.tokens_issued == 2


@pytest.mark.parametrize("response", [
    sf_error(503, "SERVER_UNAVAILABLE", "down"),
    sf_error(500, "UNKNOWN_EXCEPTION", "oops"),
    sf_error(429, "REQUEST_LIMIT_EXCEEDED", "slow down"),
    sf_error(403, "REQUEST_LIMIT_EXCEEDED", "ConcurrentPerOrgLongTxn Limit exceeded"),
    NETWORK_ERROR,
])
def test_transient_failures_raise_transient_error_once(sf, http, response):
    http.query_queue.append(response)
    with pytest.raises(TransientError):
        sf.query("SELECT Id FROM Account")
    assert len(http.query_calls) == 1      # retrying is the graph's job, not the client's


def test_retry_after_is_captured(sf, http):
    http.query_queue.append(sf_error(429, "REQUEST_LIMIT_EXCEEDED", "slow", {"Retry-After": "7"}))
    with pytest.raises(TransientError) as exc:
        sf.query("SELECT Id FROM Account")
    assert exc.value.retry_after == 7.0


@pytest.mark.parametrize("code", ["MALFORMED_QUERY", "INVALID_FIELD", "INVALID_TYPE", "QUERY_TIMEOUT"])
def test_bad_soql_is_a_query_error(sf, http, code):
    http.query_queue.append(sf_error(400, code, "problem"))
    with pytest.raises(QueryError) as exc:
        sf.query("SELECT FROM Account")
    assert exc.value.code == code


def test_daily_api_limit_and_permissions_are_fatal(sf, http):
    http.query_queue += [sf_error(403, "INSUFFICIENT_ACCESS", "no access"),
                         sf_error(403, "REQUEST_LIMIT_EXCEEDED", "TotalRequests Limit exceeded.")]
    for _ in range(2):
        with pytest.raises(FatalError):
            sf.query("SELECT Id FROM Account")


def test_bad_credentials_fail_fast(sf, http):
    http.token_queue.append(FakeResponse(400, {"error": "invalid_client", "error_description": "invalid client credentials"}))
    with pytest.raises(CredentialsError) as exc:
        sf.query("SELECT Id FROM Account")
    assert exc.value.code == "invalid_client"


def test_token_endpoint_outage_is_transient(sf, http):
    http.token_queue.append(FakeResponse(503, {"error": "unavailable"}))
    with pytest.raises(TransientError):
        sf.query("SELECT Id FROM Account")


def test_pagination_flattening_and_row_limit(sf, http):
    page1 = ok_query([{"Id": "1", "Account": {"attributes": {}, "Name": "Acme"}},
                      {"Id": "2", "Account": {"attributes": {}, "Name": "Globex"}}],
                     total=3, done=False, next_url="/services/data/v62.0/query/01gXX-2000")
    page2 = ok_query([{"Id": "3", "Account": None}], total=3)
    http.query_queue += [page1, page2]
    result = sf.query("SELECT Id, Account.Name FROM Contact", limit=10)
    assert [r["Id"] for r in result.rows] == ["1", "2", "3"]
    assert result.rows[0]["Account.Name"] == "Acme"

    http.query_queue += [ok_query([{"Id": "1"}, {"Id": "2"}, {"Id": "3"}], total=3)]
    limited = sf.query("SELECT Id FROM Account", limit=2)
    assert len(limited.rows) == 2 and limited.truncated


def test_api_version_discovered_when_not_configured(sf, http):
    sf.api_version = None
    http.query_queue.append(ok_query([]))
    sf.query("SELECT Id FROM Account")
    assert any("/services/data/v65.0/query" in u for m, u, kw in http.calls)
