"""Model providers: Anthropic API / OpenAI locally, Bedrock Claude + Titan on AgentCore."""

import pytest

from text2sql.providers import BEDROCK_EMBEDDING_MODEL, BEDROCK_MODEL, build_embeddings, build_llm


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in ("TEXT2SQL_LLM_PROVIDER", "TEXT2SQL_EMBEDDINGS_PROVIDER", "TEXT2SQL_BEDROCK_MODEL", "TEXT2SQL_MODEL",
              "BEDROCK_GUARDRAIL_ID", "BEDROCK_GUARDRAIL_VERSION", "AWS_REGION", "AWS_DEFAULT_REGION"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")          # clients are built lazily; no network is touched
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")


def test_default_llm_is_anthropic(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    llm = build_llm()
    assert type(llm).__name__ == "ChatAnthropic" and llm.model == "claude-opus-5-5" and llm.max_tokens == 16000


def test_bedrock_llm_uses_geo_profile_explicit_max_tokens_and_the_guardrail(monkeypatch):
    monkeypatch.setenv("TEXT2SQL_LLM_PROVIDER", "bedrock")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    monkeypatch.setenv("BEDROCK_GUARDRAIL_ID", "gr-abc123")
    monkeypatch.setenv("BEDROCK_GUARDRAIL_VERSION", "2")
    llm = build_llm()
    assert type(llm).__name__ == "ChatBedrockConverse"
    assert llm.model_id == BEDROCK_MODEL == "us.anthropic.claude-opus-5-5"     # geo profile, not global.
    assert llm.max_tokens == 16000                                               # never left to the model maximum
    assert llm.region_name == "us-east-1"
    assert llm.guardrail_config == {"guardrailIdentifier": "gr-abc123", "guardrailVersion": "2", "trace": "disabled"}


def test_bedrock_model_can_be_overridden_and_guardrail_is_optional(monkeypatch):
    monkeypatch.setenv("TEXT2SQL_LLM_PROVIDER", "bedrock")
    monkeypatch.setenv("AWS_REGION", "eu-west-2")
    monkeypatch.setenv("TEXT2SQL_BEDROCK_MODEL", "eu.anthropic.claude-opus-5-5")
    llm = build_llm()
    assert llm.model_id == "eu.anthropic.claude-opus-5-5" and not llm.guardrail_config


def test_bedrock_embeddings_default_to_titan_v2(monkeypatch):
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    emb = build_embeddings("bedrock")
    assert type(emb).__name__ == "BedrockEmbeddings" and emb.model_id == BEDROCK_EMBEDDING_MODEL == "amazon.titan-embed-text-v2:0"


def test_embeddings_provider_from_env(monkeypatch):
    monkeypatch.setenv("TEXT2SQL_EMBEDDINGS_PROVIDER", "bedrock")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    assert type(build_embeddings()).__name__ == "BedrockEmbeddings"


def test_unknown_providers_are_rejected():
    with pytest.raises(ValueError, match="TEXT2SQL_LLM_PROVIDER"):
        build_llm("openai")
    with pytest.raises(ValueError, match="TEXT2SQL_EMBEDDINGS_PROVIDER"):
        build_embeddings("cohere")
