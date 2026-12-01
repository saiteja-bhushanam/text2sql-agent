# text2sql-agent (Salesforce, LangChain + LangGraph)

Ask Salesforce questions in plain English. Two LangGraph agents, tightly coupled:

1. **Schema agent** finds the right objects with hybrid search (BM25 + cosine similarity) over a separate
   catalog JSON, lets Claude pick from the shortlist, then pulls live field names, data types, picklist values and
   relationships from Salesforce.
2. **SQL agent** writes the query, checks it with **sqlglot** (SELECT-only), runs it, and when something fails it
   decides what to do **based on the type of error**.

It also ships with **Amazon Bedrock Guardrails** (content filters, prompt-injection detection, PII/PHI masking) on every Claude call, and deploys to
**Amazon Bedrock AgentCore Runtime** as code (see [Guardrails](#guardrails-amazon-bedrock-guardrails) and [Deploy on AWS](#deploy-on-aws-bedrock-agentcore-runtime)).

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

## Guardrails (Amazon Bedrock Guardrails)

Every Claude call runs through a Bedrock guardrail using Converse `guardrailConfig`. The user's question is sent in a
`guardContent` block, which is how Converse knows what is untrusted input.

| Protection | Input | Output | Notes |
|---|---|---|---|
| Content filters: hate, insults, sexual, violence, misconduct | HIGH | HIGH | |
| **Prompt-injection / jailbreak** (`PROMPT_ATTACK`) | HIGH | n/a | input only; only inspects the tagged question |
| **PII masking** (names, addresses, email, phone, SSN, cards, bank, IP, passwords, keys, ...) | mask | mask | `ANONYMIZE` -> `{NAME}`, or `BLOCK`; set with `--pii-action` |
| **PHI masking** | mask | mask | see below |

When a guardrail intervenes the run stops: nothing is described, queried or executed, and `AgentResult.blocked` is `True`.

**PHI.** Bedrock Guardrails has no dedicated PHI category. PHI is covered by the HIPAA-relevant identifier types (names, addresses, contact
details, SSN, health-plan/health-service numbers, account, licence and vehicle ids) plus custom regexes for MRN, NPI, DEA numbers, health-plan
member ids and Medicare MBIs. Dates (a HIPAA identifier) cannot be detected, and the regexes are heuristics. For clinical text consider
Amazon Comprehend Medical in addition.

**Masking has a cost for text-to-SOQL.** A masked question can no longer filter on the masked value ("deals for john@x.com" reaches Claude as
"deals for {EMAIL}"). Trim the entity list in `deploy/agentcore.yaml` if you need name or email lookups.

### What the guardrails do not cover

* **Salesforce result rows are not masked.** In Converse mode the guardrail sees only text that goes to or comes from the model. Rows are fetched
  after the model is done and never pass through it, so PHI stored in Salesforce is returned as is. Masking rows would need the standalone
  `ApplyGuardrail` API on the result, which this project does not do yet. Treat Salesforce permissions as the control for row-level data.
* The retrieval step embeds the raw question (with Titan, inside AWS) before the first guarded Claude call.
* Tool results and tool arguments are not evaluated by Converse guardrails (not used here: the model has no tools).

### PII logging compliance gap (HIPAA / GDPR)

Guardrail masking changes the **API response only**. The original, unmasked text can still be written to CloudWatch Logs: AgentCore Runtime logs
request and response payloads automatically, and Bedrock model-invocation logging (if you enabled it) records prompts. Therefore:

* encrypt the runtime's log group with a KMS key (`aws logs associate-kms-key --log-group-name /aws/bedrock-agentcore/runtimes/<runtime-id>-DEFAULT ...`), set a retention period, and restrict access with IAM;
* encrypt the guardrail with a customer-managed key (`--kms-key-arn`), and use Macie on any logs exported to S3;
* consider turning model-invocation logging off for this workload.

The stack also pins a **numbered** guardrail version (never `DRAFT`), keeps `trace` disabled (trace echoes the offending text), and, with
`EnforceGuardrailInIam=true` (default), only lets the runtime role call Claude when that exact guardrail version is attached.

## Deploy on AWS: Bedrock AgentCore Runtime

Direct code deployment (a zip on S3, no Docker): `main.py` is the entrypoint, `deploy/agentcore.yaml` creates the guardrail, its pinned version, the
least-privilege execution role and the runtime, and `deploy/deploy.py` builds and ships it. On AgentCore everything is Bedrock and IAM-authenticated
(`TEXT2SQL_LLM_PROVIDER=bedrock`, `TEXT2SQL_EMBEDDINGS_PROVIDER=bedrock`): Claude Opus 5.5 through the `us.` inference profile, Titan Text Embeddings V2,
no OpenAI or Anthropic keys. Locally the defaults are unchanged.

```bash
# 0. Bedrock model access for Claude Opus 5.5 and Titan Text Embeddings V2 in your region; an S3 bucket; `uv` installed.

# 1. Salesforce credentials in Secrets Manager (from a file, so they stay out of shell history)
aws secretsmanager create-secret --name text2sql/salesforce --secret-string file://sf-secret.json
#    sf-secret.json: {"SF_LOGIN_URL": "https://yourdomain.my.salesforce.com", "SF_CLIENT_ID": "...", "SF_CLIENT_SECRET": "..."}

# 2. build the ARM64 zip, upload it, deploy the stack
pip install -e ".[agentcore]"
python deploy/deploy.py --region us-east-1 --bucket my-code-bucket \
    --secret-arn arn:aws:secretsmanager:us-east-1:123456789012:secret:text2sql/salesforce-AbCdEf \
    --catalog catalog.json            # add --kms-key-arn ... for HIPAA/GDPR; --build-only to just build the zip

# 3. call it (IAM / SigV4)
python deploy/invoke.py --arn <RuntimeArn from the stack outputs> "How many open opportunities per stage?"
```

* **Network.** `PUBLIC` (default) reaches Salesforce directly and is meant for development. For production use `--network-mode VPC --subnets ... --security-groups ...`
  with an egress path (NAT) to Salesforce.
* **Auth.** The runtime uses the default IAM authorizer; grant `bedrock-agentcore:InvokeAgentRuntime` only to the identities that should call it.
* **Editing the guardrail.** Change a filter in the template, then pass a new `--guardrail-version-description` so CloudFormation publishes a new numbered version.
* **Try it locally as AgentCore would:** `python main.py`, then `curl -X POST localhost:8080/invocations -H 'Content-Type: application/json' -d '{"question": "..."}'`.

## Setup

```bash
pip install -e ".[dev]"
cp .env.example .env     # local run: fill in ANTHROPIC_API_KEY, OPENAI_API_KEY and the SF_* values, then `set -a; source .env; set +a`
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
main.py            AgentCore Runtime entrypoint (zip root)
deploy/
  agentcore.yaml   CloudFormation: guardrail + version, IAM role, AgentCore runtime
  deploy.py        build ARM64 zip -> S3 -> stack;   invoke.py  call the runtime
text2sql/
  guardrails.py    guardContent tagging, pinned guardrail config, intervention handling
  providers.py     anthropic|bedrock LLM, openai|bedrock embeddings
  secrets.py       Salesforce credentials from Secrets Manager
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

* **Not yet verified against live services:** nothing has been deployed or called against Bedrock, Guardrails, AgentCore or Salesforce. The template is `cfn-lint` clean
  and the zip builds (arm64, 67 MB), but the guardrail regex dialect, the `bedrock:GuardrailIdentifier` IAM condition and the Python 3.13 runtime's glibc level (`--platform`
  defaults to `aarch64-manylinux_2_28`) are confirmed only when you deploy.

* sqlglot has no native SOQL dialect. Unsupported SOQL syntax (`WITH SECURITY_ENFORCED`, `INCLUDES`, `FOR VIEW`, bind variables) fails
  validation by design and the prompt tells Claude to avoid it.
* Sample rows (`sample_rows=N`) are off by default because they put real records into prompts.
* `langchain-community` (home of `BM25Retriever` and `FastEmbedEmbeddings`) is being sunset upstream; the dependency is isolated in `retrieval.py`.
