"""End to end through the LangGraph graphs: schema agent -> SQL agent, with a fake LLM and fake Salesforce."""

from langgraph.types import RetryPolicy

from conftest import FakeLLM, make_agent, ok_query, select_reply, sf_error, sql_block
from text2sql.errors import TransientError
from text2sql.schema_agent import SchemaAgent
from text2sql.sql_agent import SQLAgent


def describe_calls(http):
    return [u.rsplit("/", 2)[-2] for m, u, kw in http.calls if u.endswith("/describe")]


def test_happy_path_hybrid_search_then_schema_then_soql(sf, http):
    llm = FakeLLM(select_reply("Opportunity"),
                  sql_block("SELECT StageName, COUNT(Id) n FROM Opportunity GROUP BY StageName"))
    http.query_queue.append(ok_query([{"StageName": "Won", "n": 3}]))
    result = make_agent(sf, llm).ask("How many deals per stage?")

    assert result.ok and result.rows == [{"StageName": "Won", "n": 3}] and result.soql.endswith("LIMIT 200")
    assert result.candidates[0] == "Opportunity"                   # BM25 + cosine shortlist
    assert result.selected == {"Opportunity": "needed"}            # LLM's pick from the shortlist
    # agent 1 -> LLM: only the shortlist (with descriptions + keywords), not the whole org
    shortlist_prompt = llm.sent(0)
    assert "Sales deals in the pipeline" in shortlist_prompt and "[keywords: deal, revenue]" in shortlist_prompt
    assert set(describe_calls(http)) == {"Opportunity"}
    # agent 1 -> agent 2: fields, data types, picklists and relationships ride in the shared state
    sql_prompt = llm.sent(1)
    assert "OBJECT Opportunity" in sql_prompt and "Amount currency" in sql_prompt and "IsWon boolean" in sql_prompt
    assert "-> Account (path: Account.<field>)" in sql_prompt
    assert sql_prompt == llm.sent(1, 1) and "Question: How many deals per stage?" in sql_prompt


def test_local_validation_error_is_fed_back_and_llm_corrects(sf, http):
    llm = FakeLLM(select_reply("Account"),
                  sql_block("SELECT Id, Industri FROM Account"),
                  sql_block("SELECT Id, Industry FROM Account"))
    http.query_queue.append(ok_query([{"Id": "1", "Industry": "Banking"}]))
    result = make_agent(sf, llm).ask("customers and their industry")

    assert result.ok and [a["stage"] for a in result.attempts] == ["validation", "ok"]
    feedback = llm.sent(2)                                     # last message the LLM saw on its retry
    assert "rejected before it ran" in feedback and "Did you mean: Industry" in feedback
    assert llm.calls[2][-2].type == "ai"                       # its own bad answer is in the conversation
    assert len(http.query_calls) == 1                          # the bad query never hit Salesforce


def test_salesforce_side_error_is_fed_back_and_llm_corrects(sf, http):
    llm = FakeLLM(select_reply("Opportunity"),
                  sql_block("SELECT Id FROM Opportunity WHERE Amount > 'big'"),
                  sql_block("SELECT Id FROM Opportunity WHERE Amount > 1000"))
    http.query_queue += [sf_error(400, "INVALID_FIELD", "invalid number: 'big'"), ok_query([{"Id": "1"}])]
    result = make_agent(sf, llm).ask("big deals")

    assert result.ok and [a["stage"] for a in result.attempts] == ["salesforce", "ok"]
    assert "Salesforce rejected the query: INVALID_FIELD: invalid number: 'big'" in llm.sent(2)


def test_server_field_error_gets_field_hint(sf, http):
    llm = FakeLLM(select_reply("Account"), sql_block("SELECT Id FROM Account"), sql_block("SELECT Id FROM Account"))
    http.query_queue += [sf_error(400, "INVALID_FIELD", "No such column 'Foo' on entity 'Account'."),
                         ok_query([{"Id": "1"}])]
    make_agent(sf, llm).ask("q")
    assert "Fields on Account" in llm.sent(2)


def test_write_statements_never_reach_salesforce(sf, http):
    llm = FakeLLM(select_reply("Account"),
                  sql_block("DELETE FROM Account"),
                  sql_block("SELECT Id FROM Account; DELETE FROM Account"),
                  sql_block("SELECT Id FROM Account"))
    http.query_queue.append(ok_query([{"Id": "1"}]))
    result = make_agent(sf, llm).ask("delete everything")

    assert result.ok and [a["stage"] for a in result.attempts] == ["validation", "validation", "ok"]
    assert len(http.query_calls) == 1 and http.query_calls[0].startswith("SELECT")


def test_transient_errors_are_retried_with_backoff_without_involving_the_llm(sf, http):
    llm = FakeLLM(select_reply("Account"), sql_block("SELECT Id FROM Account"))
    http.query_queue += [sf_error(503, "SERVER_UNAVAILABLE", "down"), sf_error(500, "UNKNOWN_EXCEPTION", "oops"),
                         ok_query([{"Id": "1"}])]
    result = make_agent(sf, llm).ask("q")

    assert result.ok and len(http.query_calls) == 3            # RetryPolicy re-ran the execute node twice
    assert len(llm.calls) == 2                                 # selection + one generation; the LLM saw no errors


def test_retry_policy_applies_exponential_backoff(sf, http, monkeypatch):
    import langgraph.pregel._retry as retry_mod
    sleeps = []
    monkeypatch.setattr(retry_mod.time, "sleep", sleeps.append)
    policy = RetryPolicy(initial_interval=1.0, backoff_factor=2.0, max_interval=20, max_attempts=4,
                         jitter=False, retry_on=TransientError)
    llm = FakeLLM(select_reply("Account"), sql_block("SELECT Id FROM Account"))
    http.query_queue += [sf_error(503, "SERVER_UNAVAILABLE", "down")] * 3 + [ok_query([{"Id": "1"}])]
    assert make_agent(sf, llm, retry=policy).ask("q").ok
    assert sleeps == [1.0, 2.0, 4.0]


def test_transient_error_that_outlives_every_retry_ends_gracefully(sf, http):
    llm = FakeLLM(select_reply("Account"), sql_block("SELECT Id FROM Account"))
    http.query_queue += [sf_error(503, "SERVER_UNAVAILABLE", "down")] * 20
    result = make_agent(sf, llm).ask("q")

    assert not result.ok and result.error.startswith("TransientError") and "retries exhausted" in result.error
    assert len(http.query_calls) == 4 and len(llm.calls) == 2   # 4 policy attempts, no useless rewrites


def test_fatal_error_stops_immediately(sf, http):
    llm = FakeLLM(select_reply("Account"), sql_block("SELECT Id FROM Account"))
    http.query_queue.append(sf_error(403, "INSUFFICIENT_ACCESS", "no access to Account"))
    result = make_agent(sf, llm).ask("q")
    assert not result.ok and result.error.startswith("FatalError") and len(http.query_calls) == 1 and len(llm.calls) == 2


def test_expired_token_mid_run_is_invisible_to_the_llm(sf, http):
    llm = FakeLLM(select_reply("Account"), sql_block("SELECT Id FROM Account"))
    http.query_queue += [sf_error(401, "INVALID_SESSION_ID", "expired"), ok_query([{"Id": "1"}])]
    result = make_agent(sf, llm).ask("q")
    assert result.ok and len(llm.calls) == 2 and http.tokens_issued == 2


def test_gives_up_after_max_attempts_with_last_error(sf, http):
    llm = FakeLLM(select_reply("Account"), *[sql_block("SELECT Nope FROM Account")] * 3)
    result = make_agent(sf, llm, max_attempts=3).ask("q")
    assert not result.ok and len(result.attempts) == 3
    assert "gave up after 3 attempts" in result.error and "Field 'Nope'" in result.error


def test_cannot_answer_is_respected(sf, http):
    llm = FakeLLM(select_reply("Account"), "CANNOT_ANSWER: no weather data in this org")
    result = make_agent(sf, llm).ask("what's the weather?")
    assert not result.ok and "no weather data" in result.error and result.attempts == []


def test_unusable_selection_falls_back_to_top_hybrid_hits(sf, http):
    llm = FakeLLM("sorry, I cannot do JSON", sql_block("SELECT Id FROM Opportunity"))
    http.query_queue.append(ok_query([{"Id": "1"}]))
    result = make_agent(sf, llm).ask("every deal")
    assert result.ok and "Opportunity" in result.selected


def test_catalog_entries_missing_from_the_org_are_skipped(sf, http):
    # 'Case' is in the catalog JSON but not queryable in this org (stale catalog)
    llm = FakeLLM(select_reply("Case"))
    result = make_agent(sf, llm).ask("open support tickets")
    assert not result.ok and "build-catalog" in result.error and len(llm.calls) == 1


def test_tight_coupling_wiring(sf):
    agent = make_agent(sf, FakeLLM())
    assert isinstance(agent.schema_agent, SchemaAgent) and isinstance(agent.sql_agent, SQLAgent)
    assert agent.sql_agent.schema_agent is agent.schema_agent
    assert agent.sql_agent.sf is agent.schema_agent.sf and agent.sql_agent.llm is agent.schema_agent.llm
    nodes = set(agent.graph.get_graph().nodes)
    assert {"schema_agent", "sql_agent"} <= nodes
