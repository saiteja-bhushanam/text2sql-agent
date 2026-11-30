"""Hybrid object search: BM25 (lexical) + cosine similarity (semantic), fused with reciprocal rank fusion.

Built from LangChain parts:
    BM25Retriever          keyword match - exact names, rare words like "pipeline" or "Opportunity"
    InMemoryVectorStore    cosine similarity over embeddings - synonyms like "clients" ~ "Account"
    EnsembleRetriever      weighted reciprocal-rank fusion of the two rankings

Embeddings default to OpenAI's text-embedding-3-small (needs OPENAI_API_KEY). Only the catalog text
(object names/descriptions/keywords) and the user's question are sent, never Salesforce records.
Pass any LangChain `Embeddings` to override, e.g. FastEmbedEmbeddings for a local, key-free model.
"""

from __future__ import annotations

import os
import re

import numpy as np
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

from .catalog import Catalog

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"   # override with TEXT2SQL_EMBEDDING_MODEL
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_STOP = {"the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "is", "are", "was", "were", "by",
         "with", "from", "how", "many", "much", "what", "which", "who", "me", "my", "show", "list", "give",
         "get", "all", "per", "each", "that", "this", "do", "does", "we", "our", "have", "has", "than"}


def default_embeddings() -> Embeddings:
    """OpenAI text-embedding-3-small via langchain-openai."""
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is not set (needed for text-embedding-3-small). Set it, or pass your own "
            "`embeddings=` (e.g. langchain_community.embeddings.FastEmbedEmbeddings() for a local model).")
    from langchain_openai import OpenAIEmbeddings
    return OpenAIEmbeddings(model=os.environ.get("TEXT2SQL_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
                            max_retries=5)    # the OpenAI SDK backs off exponentially on 429/5xx


def tokenize(text: str) -> list[str]:
    """OpportunityLineItem -> opportunity line item; Account__c -> account; opportunities -> opportunity."""
    text = _CAMEL.sub(" ", text.replace("__c", " ").replace("_", " "))
    tokens = []
    for tok in re.findall(r"[a-z0-9]+", text.lower()):
        if tok in _STOP:
            continue
        if tok.endswith("ies") and len(tok) > 4:
            tok = tok[:-3] + "y"
        elif tok.endswith("s") and not tok.endswith("ss") and len(tok) > 3:
            tok = tok[:-1]
        tokens.append(tok)
    return tokens


class ScoredBM25Retriever(BM25Retriever):
    """BM25Retriever that returns only documents sharing at least one term with the query.

    The stock retriever always returns k documents, even when nothing matches, and those
    arbitrary documents would then earn rank-fusion points they did not deserve. (A match is
    "shares a term", not "score > 0": BM25's IDF goes negative for terms that appear in most
    documents of a small corpus, which would wrongly drop real matches.)
    """

    def _get_relevant_documents(self, query, *, run_manager=None):  # type: ignore[override]
        tokens = self.preprocess_func(query)
        scores = np.asarray(self.vectorizer.get_scores(tokens))
        wanted = set(tokens)
        order = np.argsort(scores)[::-1]
        hits = [i for i in order if wanted & self.vectorizer.doc_freqs[i].keys()]
        return [self.docs[i] for i in hits[: self.k]]


class HybridObjectSearch:
    def __init__(self, catalog: Catalog, embeddings: Embeddings | None = None, k: int = 8,
                 bm25_weight: float = 0.5):
        """bm25_weight: 0.5 = equal say; raise towards 1 for exact-name-heavy catalogs."""
        if not len(catalog):
            raise ValueError("The catalog is empty. Run `text2sql build-catalog` first.")
        self.k = k
        docs = [Document(page_content=e.document(), metadata={"name": e.name})
                for e in catalog.entries.values()]
        embeddings = embeddings or default_embeddings()

        self.bm25 = ScoredBM25Retriever.from_documents(docs, preprocess_func=tokenize, k=k)
        self.store = InMemoryVectorStore.from_documents(docs, embeddings)        # cosine similarity
        self.vector = self.store.as_retriever(search_kwargs={"k": k})
        self.ensemble = EnsembleRetriever(
            retrievers=[self.bm25, self.vector], weights=[bm25_weight, 1 - bm25_weight], id_key="name")

    def search(self, query: str) -> list[str]:
        """Object API names, best match first."""
        return [d.metadata["name"] for d in self.ensemble.invoke(query)[: self.k]]
