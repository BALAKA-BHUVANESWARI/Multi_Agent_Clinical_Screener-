"""Scenarios 1, 5-8 and 13: synthetic RAG, PubMed (mocked and live), failures, source separation."""

from datetime import date
from unittest.mock import MagicMock

import pytest
import requests

from app.agents import search_agent
from app.retrieval import pubmed, vector_store

QUESTION = "Which recent PubMed trials investigate metformin and cardiovascular outcomes in adults with type 2 diabetes?"

EFETCH_XML = """<?xml version="1.0"?>
<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>12345678</PMID><Article>
  <Journal><JournalIssue><PubDate><Year>2023</Year><Month>Mar</Month></PubDate></JournalIssue></Journal>
  <ArticleTitle>A trial of <i>metformin</i></ArticleTitle>
  <Abstract><AbstractText Label="METHODS">We enrolled 200 adults.</AbstractText>
            <AbstractText Label="RESULTS">Events were recorded.</AbstractText></Abstract>
  <PublicationTypeList><PublicationType>Randomized Controlled Trial</PublicationType></PublicationTypeList>
</Article></MedlineCitation></PubmedArticle>
<PubmedArticle><MedlineCitation><PMID>999</PMID><Article><ArticleTitle>No abstract here</ArticleTitle></Article>
</MedlineCitation></PubmedArticle></PubmedArticleSet>"""


def response(status=200, json_body=None, text=""):
    mock = MagicMock(status_code=status, text=text)
    mock.json.return_value = json_body
    return mock


def esearch(ids):
    return response(json_body={"esearchresult": {"idlist": ids}})


@pytest.fixture
def http(monkeypatch):
    mock = MagicMock()
    monkeypatch.setattr(pubmed.requests, "get", mock)
    return mock


# ------------------------------------------------------------------ synthetic RAG

def test_rag_indexes_all_eight_records():
    store = vector_store.get_store()
    assert store.index.ntotal == 8


def test_rag_returns_all_records_with_metadata_and_scores():
    result = search_agent.retrieve_synthetic("metformin cardiovascular outcomes type 2 diabetes")
    assert result.status == "ok"
    assert {r.record_id for r in result.records} == {f"SYN00{i}" for i in range(1, 9)}
    for record in result.records:
        assert record.source_type == "synthetic" and record.pmid is None
        assert record.title and record.publication_year and record.similarity is not None


def test_rag_ranking_is_semantic():
    top = vector_store.get_store().search("laboratory experiment in mice with induced diabetes", top_k=1)
    assert top[0].record_id == "SYN005"


def test_embedding_failure_is_reported_not_raised(monkeypatch):
    def broken():
        raise vector_store.RetrievalError("Embedding failed: model unavailable")
    monkeypatch.setattr(vector_store, "get_store", broken)
    result = search_agent.retrieve_synthetic("metformin and cardiovascular outcomes")
    assert result.status == "error" and "Embedding failed" in result.error and result.records == []


def test_faiss_failure_is_reported_not_raised(monkeypatch):
    store = MagicMock()
    store.search.side_effect = vector_store.RetrievalError("FAISS search failed")
    monkeypatch.setattr(vector_store, "get_store", lambda: store)
    result = search_agent.retrieve_synthetic("metformin and cardiovascular outcomes")
    assert result.status == "error" and "FAISS" in result.error


# ----------------------------------------------------------------- PubMed, mocked

def test_query_contains_concepts():
    query = pubmed.build_query(QUESTION)
    for part in ("metformin", "type 2 diabetes", "cardiovascular", "hasabstract"):
        assert part in query


def test_recent_is_defined():
    start, description = pubmed.date_window(QUESTION, date(2026, 12, 16))
    assert start == date(2021, 1, 1) and "recent" in description


def test_parsing_keeps_ids_urls_and_skips_records_without_abstract():
    records = pubmed.parse_efetch_xml(EFETCH_XML)
    assert len(records) == 1
    record = records[0]
    assert record.record_id == "PMID:12345678"
    assert record.url == "https://pubmed.ncbi.nlm.nih.gov/12345678/"
    assert record.title == "A trial of metformin"
    assert record.publication_year == 2023
    assert record.abstract == "METHODS: We enrolled 200 adults. RESULTS: Events were recorded."


def test_empty_results(http):
    http.return_value = esearch([])
    result = pubmed.search_pubmed(QUESTION)
    assert result.status == "empty" and result.records == [] and result.error == ""
    assert http.call_count == 1


def test_temporary_failure_is_retried_and_recovers(http):
    http.side_effect = [requests.Timeout(), response(503), esearch(["12345678"]), response(text=EFETCH_XML)]
    result = pubmed.search_pubmed(QUESTION)
    assert result.status == "ok" and len(result.records) == 1
    assert http.call_count == 4


def test_persistent_failure_stops_after_bounded_retries(http):
    http.side_effect = requests.ConnectionError()
    result = pubmed.search_pubmed(QUESTION)
    assert result.status == "error" and "bounded retries" in result.error
    assert result.records == []
    assert http.call_count == 3


def test_invalid_request_is_not_retried(http):
    http.return_value = response(400)
    result = pubmed.search_pubmed(QUESTION)
    assert result.status == "error" and "HTTP 400" in result.error
    assert http.call_count == 1


def test_every_request_has_a_timeout(http):
    http.return_value = esearch([])
    pubmed.search_pubmed(QUESTION)
    assert http.call_args.kwargs["timeout"] > 0


# ------------------------------------------- PubMed, real network (opt-in only)

@pytest.mark.integration
def test_live_pubmed_returns_real_records():
    result = pubmed.search_pubmed(QUESTION)
    assert result.status == "ok", result.error
    assert result.search_date
    for record in result.records:
        assert record.source_type == "pubmed" and record.pmid.isdigit()
        assert record.url == f"https://pubmed.ncbi.nlm.nih.gov/{record.pmid}/"
        assert record.abstract
