"""Catalog JSON + hybrid BM25 / cosine search."""

import json

import pytest

from conftest import ConceptEmbeddings, make_catalog
from text2sql.catalog import Catalog, ObjectEntry, build_catalog
from text2sql.retrieval import HybridObjectSearch, ScoredBM25Retriever, default_embeddings, tokenize


def test_tokenizer_splits_camel_case_strips_suffixes_and_plurals():
    assert tokenize("OpportunityLineItem") == ["opportunity", "line", "item"]
    assert tokenize("Invoice__c") == ["invoice"]
    assert tokenize("How many opportunities per stage?") == ["opportunity", "stage"]
    assert tokenize("Customers' cases") == ["customer", "case"]


def test_catalog_json_roundtrip(tmp_path):
    path = tmp_path / "catalog.json"
    make_catalog().save(path)
    raw = json.loads(path.read_text())
    assert raw["version"] == 1 and {o["name"] for o in raw["objects"]} == {"Account", "Contact", "Opportunity", "User", "Case"}
    loaded = Catalog.load(path)
    assert loaded.entries["Opportunity"].keywords == ["deal", "revenue"]
    assert "Sales deals in the pipeline" in loaded.entries["Opportunity"].document()


def test_build_catalog_from_salesforce_keeps_hand_written_descriptions(sf, http):
    existing = Catalog({"Account": ObjectEntry("Account", description="My own words", keywords=["client"])})
    built = build_catalog(sf, existing)
    # queryable objects only, History/Share noise skipped
    assert set(built.entries) == {"Account", "Contact", "Opportunity", "User"}
    assert built.entries["Account"].description == "My own words" and built.entries["Account"].keywords == ["client"]
    assert built.entries["Account"].fields[:2] == ["Name", "Industry"]      # labels, Id skipped
    assert built.entries["Contact"].description == ""                       # new entry: left for a human

    only = build_catalog(sf, objects=["opportunity"])
    assert set(only.entries) == {"Opportunity"}


def test_bm25_returns_nothing_when_no_term_matches():
    from langchain_core.documents import Document
    docs = [Document(page_content="company customer industry", metadata={"name": "Account"})]
    r = ScoredBM25Retriever.from_documents(docs, preprocess_func=tokenize, k=3)
    assert r.invoke("zzz unrelated") == []
    assert [d.metadata["name"] for d in r.invoke("customer")] == ["Account"]


@pytest.fixture
def search():
    return HybridObjectSearch(make_catalog(), ConceptEmbeddings(), k=3)


def bm25_names(search, q):
    return [d.metadata["name"] for d in search.bm25.invoke(q)]


def vector_names(search, q):
    return [d.metadata["name"] for d in search.vector.invoke(q)]


def test_cosine_finds_synonyms_that_bm25_cannot(search):
    q = "which clients bought the most"
    assert "Account" not in bm25_names(search, q)             # no word overlap with the Account document
    assert vector_names(search, q)[0] == "Account"            # but its embedding is the closest
    assert search.search(q)[0] == "Account"                   # hybrid keeps it


def test_bm25_finds_exact_terms_the_embedding_would_miss():
    cat = make_catalog()
    cat.entries["Invoice__c"] = ObjectEntry("Invoice__c", "Invoice", "Billing documents", ["zebra"])
    s = HybridObjectSearch(cat, ConceptEmbeddings(), k=3)
    assert bm25_names(s, "zebra")[0] == "Invoice__c"
    assert s.search("zebra")[0] == "Invoice__c"


def test_objects_found_by_both_rankers_beat_objects_found_by_one(search):
    # "deal" matches Opportunity lexically (keyword) AND semantically (same concept)
    assert search.search("show me every deal")[0] == "Opportunity"


def test_hybrid_returns_at_most_k_unique_objects(search):
    names = search.search("customer deal contact support user")
    assert len(names) <= 3 and len(set(names)) == len(names)


def test_empty_catalog_is_rejected():
    with pytest.raises(ValueError, match="catalog is empty"):
        HybridObjectSearch(Catalog(), ConceptEmbeddings())


def test_default_embeddings_are_openai_text_embedding_3_small(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("TEXT2SQL_EMBEDDING_MODEL", raising=False)
    emb = default_embeddings()
    assert type(emb).__name__ == "OpenAIEmbeddings" and emb.model == "text-embedding-3-small"
    monkeypatch.setenv("TEXT2SQL_EMBEDDING_MODEL", "text-embedding-3-large")
    assert default_embeddings().model == "text-embedding-3-large"


def test_missing_openai_key_gives_an_actionable_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY.*embeddings="):
        HybridObjectSearch(make_catalog())
