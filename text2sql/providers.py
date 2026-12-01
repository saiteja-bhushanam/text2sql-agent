"""Model providers. Locally the defaults are Anthropic API + OpenAI embeddings; on AgentCore everything is
Bedrock (IAM auth, no external keys):

    TEXT2SQL_LLM_PROVIDER         anthropic (default) | bedrock
    TEXT2SQL_EMBEDDINGS_PROVIDER  openai    (default) | bedrock
"""

from __future__ import annotations

import os

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from .guardrails import guardrail_config_from_env

ANTHROPIC_MODEL = "claude-opus-5-5"
# Geo inference profile: requests stay inside the US geography (the `global.` profile may route anywhere,
# which matters for PHI-adjacent workloads). Override with TEXT2SQL_BEDROCK_MODEL.
BEDROCK_MODEL = "us.anthropic.claude-opus-5-5"
BEDROCK_EMBEDDING_MODEL = "amazon.titan-embed-text-v2:0"
MAX_TOKENS = 16000


def _region() -> str | None:
    return os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION")


def _boto_config():
    from botocore.config import Config
    return Config(retries={"max_attempts": 5, "mode": "adaptive"})   # exponential backoff on throttling/5xx


def build_llm(provider: str | None = None) -> BaseChatModel:
    provider = (provider or os.environ.get("TEXT2SQL_LLM_PROVIDER", "anthropic")).lower()
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=os.environ.get("TEXT2SQL_MODEL", ANTHROPIC_MODEL),
                             max_tokens=MAX_TOKENS, max_retries=5)       # the SDK backs off on 429/5xx
    if provider == "bedrock":
        from langchain_aws import ChatBedrockConverse
        return ChatBedrockConverse(
            model=os.environ.get("TEXT2SQL_BEDROCK_MODEL", BEDROCK_MODEL),
            region_name=_region(),
            max_tokens=MAX_TOKENS,                    # always explicit: unset reserves the model maximum of quota
            config=_boto_config(),
            guardrail_config=guardrail_config_from_env(),
        )
    raise ValueError(f"Unknown TEXT2SQL_LLM_PROVIDER {provider!r} (use 'anthropic' or 'bedrock')")


def build_embeddings(provider: str | None = None) -> Embeddings:
    provider = (provider or os.environ.get("TEXT2SQL_EMBEDDINGS_PROVIDER", "openai")).lower()
    if provider == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError(
                "OPENAI_API_KEY is not set (needed for text-embedding-3-small). Set it, pass your own "
                "`embeddings=`, or use TEXT2SQL_EMBEDDINGS_PROVIDER=bedrock.")
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(model=os.environ.get("TEXT2SQL_EMBEDDING_MODEL", "text-embedding-3-small"),
                                max_retries=5)
    if provider == "bedrock":
        from langchain_aws import BedrockEmbeddings
        return BedrockEmbeddings(model_id=os.environ.get("TEXT2SQL_BEDROCK_EMBEDDING_MODEL", BEDROCK_EMBEDDING_MODEL),
                                 region_name=_region(), config=_boto_config())
    raise ValueError(f"Unknown TEXT2SQL_EMBEDDINGS_PROVIDER {provider!r} (use 'openai' or 'bedrock')")
