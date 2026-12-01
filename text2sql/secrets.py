"""Salesforce credentials from AWS Secrets Manager (used on AgentCore; env vars are the local fallback).

The secret is a JSON object with the same keys as the local env vars:
  {"SF_LOGIN_URL": "https://yourdomain.my.salesforce.com", "SF_CLIENT_ID": "...", "SF_CLIENT_SECRET": "..."}
It is never put in the runtime's environment variables (those are readable through get-agent-runtime);
the runtime reads it at start-up with its IAM role.
"""

from __future__ import annotations

import json
import os


def salesforce_credentials() -> dict:
    secret_id = os.environ.get("SALESFORCE_SECRET_ARN")
    if not secret_id:
        return dict(os.environ)
    import boto3
    region = os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")
    value = boto3.client("secretsmanager", region_name=region).get_secret_value(SecretId=secret_id)["SecretString"]
    return json.loads(value)
