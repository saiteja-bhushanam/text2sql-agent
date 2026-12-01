#!/usr/bin/env python3
"""Call the deployed AgentCore runtime (IAM / SigV4 auth through boto3).

    python deploy/invoke.py --arn <RuntimeArn from the stack outputs> "How many open opportunities per stage?"
"""

from __future__ import annotations

import argparse
import json
import uuid

import boto3


def invoke(arn: str, question: str, region: str | None = None, session_id: str | None = None) -> dict:
    client = boto3.client("bedrock-agentcore", region_name=region)
    response = client.invoke_agent_runtime(
        agentRuntimeArn=arn,
        runtimeSessionId=session_id or str(uuid.uuid4()),      # must be at least 33 characters
        contentType="application/json",
        accept="application/json",
        payload=json.dumps({"question": question}).encode(),
    )
    return json.loads(response["response"].read())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("--arn", required=True)
    p.add_argument("--region")
    args = p.parse_args()
    result = invoke(args.arn, args.question, args.region)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
