"""Amazon Bedrock AgentCore Runtime entrypoint (HTTP protocol, direct code deployment).

    POST /invocations  {"question": "How many open opportunities per stage?"}

Must sit at the root of the deployment zip. Run locally with `python main.py`, then:
    curl -X POST localhost:8080/invocations -H 'Content-Type: application/json' -d '{"question": "..."}'

Privacy: this file never logs the question or the result rows. AgentCore itself writes request/response
payloads to CloudWatch, so encrypt that log group with KMS (see README).
"""

from __future__ import annotations

import logging
import os

from bedrock_agentcore.runtime import BedrockAgentCoreApp

logger = logging.getLogger("text2sql.agentcore")
app = BedrockAgentCoreApp()

MAX_QUESTION_CHARS = 2000
_agent = None


def get_agent():
    """Built once per runtime instance (cold start): loads Salesforce creds, embeds the catalog."""
    global _agent
    if _agent is None:
        from text2sql import SalesforceClient, TextToSQLAgent
        from text2sql.secrets import salesforce_credentials
        # TEXT2SQL_LLM_PROVIDER / TEXT2SQL_EMBEDDINGS_PROVIDER / BEDROCK_GUARDRAIL_* come from the runtime env
        _agent = TextToSQLAgent(os.environ.get("TEXT2SQL_CATALOG", "catalog.json"),
                                sf=SalesforceClient.from_mapping(salesforce_credentials()))
    return _agent


def result_to_dict(result) -> dict:
    return {
        "ok": result.ok,
        "soql": result.soql,
        "columns": result.columns,
        "rows": result.rows,
        "total_size": result.total_size,
        "truncated": result.truncated,
        "error": result.error,
        "blocked": result.blocked,               # True when a Bedrock guardrail stopped the request
        "objects": list(result.selected),
        "attempts": [{"stage": a["stage"], "error": a["error"]} for a in result.attempts],
    }


@app.entrypoint
def invoke(payload, context=None):
    # AgentCore hands the payload over unchanged, so validate it here.
    question = payload.get("question") if isinstance(payload, dict) else None
    if not isinstance(question, str) or not question.strip():
        return {"ok": False, "error": 'payload must be {"question": "<text>"}'}
    if len(question) > MAX_QUESTION_CHARS:
        return {"ok": False, "error": f"question is longer than {MAX_QUESTION_CHARS} characters"}
    try:
        return result_to_dict(get_agent().ask(question.strip()))
    except Exception as exc:  # noqa: BLE001 - never leak details or payloads to the caller or the logs
        logger.error("text2sql invocation failed: %s", type(exc).__name__)
        return {"ok": False, "error": f"internal error ({type(exc).__name__})"}


if __name__ == "__main__":
    app.run()
