"""Live PubMed search through the NCBI E-utilities API (esearch + efetch)."""

import hashlib
import json
import re
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import List, Optional, Tuple

import requests
from defusedxml import ElementTree as ET

from app.config import get_settings
from app.schemas.research import RetrievalResult, StudyRecord
from app.services.observability import log_event, span
from app.services.retry import PermanentError, TransientError, with_retries

BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
TOOL_NAME = "clinical-trial-literature-screener"

# NCBI allows 3 requests per second without an API key and 10 with one. Leave a small margin.
SECONDS_BETWEEN_REQUESTS = 0.35
SECONDS_BETWEEN_REQUESTS_WITH_KEY = 0.11
_rate_lock = threading.Lock()
_next_request_at = 0.0
_monotonic = time.monotonic
_sleep = time.sleep

STOPWORDS = set("""
a about above an and any are as at be between by can clinical did do does effect effects eligible
evidence find for from has have how in investigate investigated investigates is it its latest
literature me new of on or outcome outcomes paper papers pubmed qualify recent report reported
reports research results rules say screening show studies study synthetic tell that the their
there these this to trial trials under was were what when which who with would adults adult
""".split())


def build_query(question: str) -> str:
    """Turn a natural-language question into a PubMed boolean query (deterministic)."""
    text = question.lower()
    clauses: List[str] = []

    # Known concepts get synonyms. They are removed from the text once matched.
    concepts = [
        (r"\bmetformin\b", "metformin[Title/Abstract]"),
        (r"\b(type\s*(2|ii)\s*diabetes( mellitus)?|t2dm?)\b",
         '("type 2 diabetes"[Title/Abstract] OR "Diabetes Mellitus, Type 2"[MeSH])'),
        (r"\b(cardiovascular|cardiac|heart)\b",
         '(cardiovascular[Title/Abstract] OR "Cardiovascular Diseases"[MeSH])'),
    ]
    for pattern, clause in concepts:
        if re.search(pattern, text):
            clauses.append(clause)
            text = re.sub(pattern, " ", text)

    leftovers = [w for w in re.findall(r"[a-z][a-z\-]{2,}", text) if w not in STOPWORDS]
    if not clauses:
        clauses = [f"{w}[Title/Abstract]" for w in dict.fromkeys(leftovers[:5])]
    if not clauses:
        # A question only about the synthetic corpus still gets the assignment's default scope.
        clauses = [clause for _, clause in concepts]

    clauses.append('("Clinical Trial"[Publication Type] OR "Randomized Controlled Trial"[Publication Type])')
    clauses.append("hasabstract")
    return " AND ".join(clauses)


def date_window(question: str, today: date) -> Tuple[date, str]:
    """'Recent' means the last RECENT_YEARS years; otherwise we search from 2015 (the screening rule)."""
    if re.search(r"\b(recent|latest|new)\b", question.lower()):
        years = get_settings().recent_years
        start = date(today.year - years, 1, 1)
        return start, f'{start.isoformat()} to {today.isoformat()} ("recent" = since 1 January {start.year}, about the last {years} years)'
    start = date(2015, 1, 1)
    return start, f"{start.isoformat()} to {today.isoformat()} (screening rule: 2015 onward)"


def _wait_for_slot() -> None:
    """Space requests out so that we stay under NCBI's rate limit, retries included."""
    global _next_request_at
    interval = SECONDS_BETWEEN_REQUESTS_WITH_KEY if get_settings().ncbi_api_key else SECONDS_BETWEEN_REQUESTS
    with _rate_lock:
        wait = _next_request_at - _monotonic()
        if wait > 0:
            _sleep(wait)
        _next_request_at = _monotonic() + interval


def _get(endpoint: str, params: dict) -> requests.Response:
    settings = get_settings()
    params = {**params, "tool": TOOL_NAME}
    if settings.ncbi_api_key:
        params["api_key"] = settings.ncbi_api_key

    def attempt() -> requests.Response:
        _wait_for_slot()
        try:
            response = requests.get(f"{BASE_URL}/{endpoint}", params=params,
                                    timeout=settings.pubmed_timeout_s)
        except (requests.Timeout, requests.ConnectionError) as exc:
            # Only the exception type: the message can contain the URL with the API key.
            raise TransientError(f"PubMed {endpoint}: {type(exc).__name__}") from None
        if response.status_code == 429 or response.status_code >= 500:
            raise TransientError(f"PubMed {endpoint}: HTTP {response.status_code}")
        if response.status_code >= 400:
            raise PermanentError(f"PubMed {endpoint}: HTTP {response.status_code} (invalid request)")
        return response

    with span("tool_call", f"pubmed.{endpoint}"):
        return with_retries(attempt, name=f"pubmed.{endpoint}", max_retries=settings.max_retries,
                            backoff_base_s=settings.backoff_base_s)


def search_pmids(query: str, start: date, end: date, max_results: int) -> List[str]:
    response = _get("esearch.fcgi", {
        "db": "pubmed", "term": query, "retmode": "json", "retmax": max_results,
        "sort": "relevance", "datetype": "pdat",
        "mindate": start.strftime("%Y/%m/%d"), "maxdate": end.strftime("%Y/%m/%d"),
    })
    try:
        result = response.json()["esearchresult"]
    except (ValueError, KeyError):
        raise PermanentError("PubMed esearch returned an unexpected response format") from None
    if "ERROR" in result:
        raise PermanentError(f"PubMed esearch error: {result['ERROR']}")
    return result.get("idlist", [])


def _text(element) -> str:
    return " ".join("".join(element.itertext()).split()) if element is not None else ""


def _publication_date(article) -> Tuple[str, Optional[int]]:
    for path in (".//Article/Journal/JournalIssue/PubDate", ".//Article/ArticleDate"):
        node = article.find(path)
        if node is None:
            continue
        parts = [_text(node.find(tag)) for tag in ("Year", "Month", "Day")]
        if parts[0].isdigit():
            return " ".join(p for p in parts if p), int(parts[0])
        medline = _text(node.find("MedlineDate"))
        match = re.search(r"(19|20)\d{2}", medline)
        if match:
            return medline, int(match.group())
    return "", None


def parse_efetch_xml(xml_text: str) -> List[StudyRecord]:
    records = []
    for article in ET.fromstring(xml_text).findall(".//PubmedArticle"):
        pmid = _text(article.find("./MedlineCitation/PMID"))
        if not pmid.isdigit():
            continue
        sections = []
        for node in article.findall(".//Article/Abstract/AbstractText"):
            body = _text(node)
            if body:
                label = node.get("Label")
                sections.append(f"{label}: {body}" if label else body)
        if not sections:
            continue  # nothing to screen without an abstract
        pub_date, year = _publication_date(article)
        records.append(StudyRecord(
            record_id=f"PMID:{pmid}", source_type="pubmed", pmid=pmid,
            title=_text(article.find(".//Article/ArticleTitle")) or "(no title)",
            publication_year=year, publication_date=pub_date,
            publication_types=[_text(t) for t in article.findall(".//Article/PublicationTypeList/PublicationType")],
            abstract=" ".join(sections),
            url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        ))
    return records


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _cache_file(query: str, start: date, max_results: int) -> Path:
    key = json.dumps([query, start.isoformat(), max_results])
    name = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
    return get_settings().runtime_dir / "pubmed_cache" / f"{name}.json"


def _load_saved(path: Path) -> Optional[RetrievalResult]:
    """The saved result of this exact search, if there is one and it is still fresh enough."""
    max_age = timedelta(hours=get_settings().pubmed_cache_hours)
    if max_age <= timedelta(0):
        return None
    try:
        saved = RetrievalResult.model_validate_json(path.read_text(encoding="utf-8"))
        age = _utcnow() - datetime.fromisoformat(saved.saved_at)
    except (OSError, ValueError, TypeError):
        return None  # missing or unreadable: search PubMed as usual
    usable = saved.source_type == "pubmed" and saved.status == "ok" and saved.records
    return saved if usable and age <= max_age else None


def _save(path: Path, result: RetrievalResult) -> None:
    if get_settings().pubmed_cache_hours <= 0:
        return
    saved = result.model_copy(update={"saved_at": _utcnow().isoformat(timespec="seconds")})
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(saved.model_dump_json(indent=2), encoding="utf-8")
        temporary.replace(path)
    except OSError as exc:  # not being able to save must never break a search
        log_event("pubmed_cache", status="not_saved", error=type(exc).__name__)


def search_pubmed(question: str, today: Optional[date] = None) -> RetrievalResult:
    """Search PubMed. Never raises for API problems: the outcome is described in the result.

    A successful search is saved and reused for PUBMED_CACHE_HOURS. A reused result has `saved_at` set.
    """
    today = today or date.today()
    query = build_query(question)
    start, date_range = date_window(question, today)
    base = dict(source_type="pubmed", query=query, search_date=today.isoformat(), date_range=date_range)

    max_results = get_settings().pubmed_max_results
    cache_file = _cache_file(query, start, max_results)
    saved = _load_saved(cache_file)
    if saved is not None:
        log_event("pubmed_cache", status="reused", saved_at=saved.saved_at)
        return saved

    try:
        pmids = search_pmids(query, start, today, max_results)
        if not pmids:
            return RetrievalResult(status="empty", **base)
        response = _get("efetch.fcgi", {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"})
        records = parse_efetch_xml(response.text)
    except TransientError as exc:
        return RetrievalResult(status="error", error=f"{exc} (still failing after bounded retries)", **base)
    except PermanentError as exc:
        return RetrievalResult(status="error", error=str(exc), **base)
    except Exception as exc:
        return RetrievalResult(status="error", error=f"Could not process the PubMed response: {type(exc).__name__}", **base)
    result = RetrievalResult(status="ok" if records else "empty", records=records, **base)
    if result.status == "ok":
        _save(cache_file, result)
    return result
