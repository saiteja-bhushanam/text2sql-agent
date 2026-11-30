# text2sql-agent (Salesforce, LangChain + LangGraph)

Ask Salesforce questions in plain English. Two LangGraph agents, tightly coupled:

1. **Schema agent** finds the right objects with hybrid search (BM25 + cosine similarity) over a separate
   catalog JSON, lets Claude pick from the shortlist, then pulls live field names, data types, picklist values and
   relationships from Salesforce.
2. **SQL agent** writes the query, checks it with **sqlglot** (SELECT-only), runs it, and when something fails it
   decides what to do **based on the type of error**.

> **Salesforce speaks SOQL, not SQL.** There is no `SELECT *` and no `JOIN`; you walk relationships
> (`Contact: Account.Name`) and use child subqueries. The agent generates SOQL, and sqlglot parses it
> through a small SOQL dialect.

```
question
   │
   ▼
┌─ schema_agent (LangGraph subgraph) ───────────────────────────┐
│ retrieve ─► select ─► describe                                │
│ BM25 +      Claude     Salesforce describe: fields, types,    │
│ cosine →    picks from picklists, lookups, child relationships│
│ shortlist   shortlist                                         │
└──────────────────────────────┬────────────────────────────────┘
                               │  shared AgentState (schema_text, selected, ...)
┌─ sql_agent (LangGraph subgraph) ──────────────────────────────┐
│ generate ─► validate ─► execute ─► rows                       │
│    ▲        sqlglot +    Salesforce REST                      │
│    │        metadata          │                               │
│    └──── error text fed back ◄┘ (validation / QueryError)     │
└───────────────────────────────────────────────────────────────┘
```

## Error handling: the error type picks the strategy

| Error | Where | What happens |
|---|---|---|
| Invalid SOQL (unknown field, JOIN, `SELECT *`, DML, syntax) | sqlglot validator | message + valid alternatives go back to Claude, which rewrites (counts toward `max_attempts`) |
| Salesforce rejects the query (`MALFORMED_QUERY`, `INVALID_FIELD`, `QUERY_TIMEOUT`) | `QueryError` | Salesforce's message + field hints go back to Claude (counts toward `max_attempts`) |
| Network error, 429/5xx, concurrent-request limit | `TransientError` | LangGraph `RetryPolicy`: **exponential backoff + jitter** (0.5s, 1s, 2s, ... 4 tries). Claude is not involved. |
| Expired/revoked access token (401) | `SalesforceClient` | a **new OAuth token is generated** and the request replayed once. Tokens are also refreshed proactively after 25 min. |
| Permissions, API disabled, daily API limit, bad credentials | `FatalError` / `CredentialsError` | stop immediately; a different query cannot fix these |

The LLM call itself uses `ChatAnthropic(max_retries=5)`, which backs off on 429/5xx.

## Safety: three layers

1. **sqlglot gate** on every query: exactly one statement, root must be `SELECT`, any INSERT/UPDATE/DELETE/MERGE/DROP/CREATE/ALTER/... node
   anywhere in the tree is rejected, as are JOIN, `SELECT *`, CTEs, UNION and window functions.
2. **Metadata check**: every object, relationship path and field is verified against Salesforce `describe`.
3. **Row cap**: `LIMIT` is appended when missing; results are capped at `row_limit`.

Also give the integration user **read-only permissions** in Salesforce. That is the real security boundary.

## Setup

```bash
pip install -e ".[dev]"
cp .env.example .env     # fill in ANTHROPIC_API_KEY, OPENAI_API_KEY and the SF_* values, then `set -a; source .env; set +a`
```

Salesforce: create an External Client App (or Connected App) with the OAuth **client credentials** flow enabled and a run-as
user, and use your My Domain URL as `SF_LOGIN_URL`. (Refresh-token flow is also supported: set `SF_REFRESH_TOKEN`.)

### 1. Build the catalog (once, then curate)

```bash
text2sql build-catalog --objects Account Contact Opportunity Lead Case User
```

This writes `catalog.json` (see [examples/catalog.json](examples/catalog.json)). Re-running it refreshes labels and field names but **never overwrites** the
`description` and `keywords` you wrote. Those are what make retrieval good: put your business language there
("client" → Account, "deal" → Opportunity). Without `--objects` it describes every queryable object, which is one API call each.

### 2. Ask

```bash
text2sql ask "Top 5 customers by closed-won revenue this year" --show-schema
```

```python
from text2sql import TextToSQLAgent

agent = TextToSQLAgent("catalog.json")      # reads SF_* and ANTHROPIC_API_KEY from the environment
result = agent.ask("How many open opportunities per stage?")
print(result.soql, result.rows)
print(result.candidates, result.selected)   # what hybrid search found, what the schema agent picked
print(result.attempts)                      # every try, with the error that triggered each retry
```

## Hybrid object search

`catalog.json` → one document per object (name, label, description, keywords, field labels) → two rankers fused with
LangChain's `EnsembleRetriever` (weighted reciprocal-rank fusion):

* `BM25Retriever`: exact words (`Invoice__c`, "pipeline"). Camel case, `__c` and plurals are normalised.
* `InMemoryVectorStore` + `OpenAIEmbeddings` (`text-embedding-3-small`): cosine similarity, finds "clients" → `Account`. Needs `OPENAI_API_KEY`.

Only the top-k shortlist is shown to Claude, so large orgs do not blow up the prompt. OpenAI receives only the catalog text and the question, never Salesforce records.

Prefer a local, key-free model? `pip install -e ".[local-embeddings]"` and pass `TextToSQLAgent("catalog.json", embeddings=FastEmbedEmbeddings())`.

## Layout

```
text2sql/
  catalog.py       catalog JSON load/save + build from Salesforce
  retrieval.py     BM25 + cosine hybrid search
  schema_agent.py  agent 1 (LangGraph): retrieve → select → describe
  sql_agent.py     agent 2 (LangGraph): generate → validate → execute, with feedback loop
  soql_validator.py  sqlglot SOQL dialect + safety and metadata checks
  salesforce.py    OAuth token generation, REST client, error classification
  agent.py         parent graph wiring schema_agent → sql_agent
  state.py         shared AgentState + default RetryPolicy
```

## Tests

```bash
pytest        # 80 tests, no network, no credentials (fake Salesforce HTTP, scripted chat model, fake embeddings)
```

## Known limits

* sqlglot has no native SOQL dialect. Unsupported SOQL syntax (`WITH SECURITY_ENFORCED`, `INCLUDES`, `FOR VIEW`, bind variables) fails
  validation by design and the prompt tells Claude to avoid it.
* Sample rows (`sample_rows=N`) are off by default because they put real records into prompts.
* `langchain-community` (home of `BM25Retriever` and `FastEmbedEmbeddings`) is being sunset upstream; the dependency is isolated in `retrieval.py`.
