"""Scenario 2 and 4: the eight expected screening decisions, and missing sample sizes."""

import pytest

from app.agents import eligibility_agent
from app.schemas.evidence import ScopeAssessment, ScopeAssessmentBatch
from app.schemas.research import StudyRecord
from app.services import llm

EXPECTED = {
    "SYN001": "INCLUDE", "SYN002": "INCLUDE", "SYN003": "NEEDS_REVIEW", "SYN004": "EXCLUDE",
    "SYN005": "EXCLUDE", "SYN006": "EXCLUDE", "SYN007": "EXCLUDE", "SYN008": "INCLUDE",
}


@pytest.fixture(autouse=True)
def no_llm_allowed(monkeypatch):
    """The synthetic decisions must be reached by the Python rules alone."""
    def fail(*args, **kwargs):
        raise AssertionError("The LLM must not be called for these records")
    monkeypatch.setattr(llm, "generate_structured", fail)


@pytest.mark.parametrize("record_id,expected", EXPECTED.items())
def test_expected_decision(synthetic_records, record_id, expected):
    decisions, errors = eligibility_agent.screen(synthetic_records)
    assert errors == []
    assert {d.record_id: d.decision for d in decisions}[record_id] == expected


def test_totals(synthetic_records):
    decisions, _ = eligibility_agent.screen(synthetic_records)
    values = [d.decision for d in decisions]
    assert (values.count("INCLUDE"), values.count("EXCLUDE"), values.count("NEEDS_REVIEW")) == (3, 4, 1)


@pytest.mark.parametrize("record_id,size", [
    ("SYN001", 240), ("SYN002", 320), ("SYN003", None), ("SYN006", 50), ("SYN007", 600), ("SYN008", 160),
])
def test_sample_size_extraction(by_id, record_id, size):
    assert eligibility_agent.read_facts(by_id[record_id]).sample_size == size


@pytest.mark.parametrize("record_id,rule", [
    ("SYN004", "2014"), ("SYN005", "Animal"), ("SYN006", "greater than 50"), ("SYN007", "Non-randomised"),
])
def test_failed_rule_is_stated(by_id, record_id, rule):
    decisions, _ = eligibility_agent.screen([by_id[record_id]])
    assert any(rule in failure for failure in decisions[0].failed_rules)


def test_missing_sample_size_is_shown_not_guessed(by_id):
    decision = eligibility_agent.screen([by_id["SYN003"]])[0][0]
    assert decision.sample_size is None
    assert "Total sample size" in decision.missing_information
    assert decision.failed_rules == []


def test_every_decision_has_reason_and_verbatim_support(synthetic_records, by_id):
    decisions, _ = eligibility_agent.screen(synthetic_records)
    for decision in decisions:
        assert decision.reason
        quotes = [q for q in decision.supporting_text if not q.startswith("Metadata:")]
        assert quotes, decision.record_id
        assert all(q in by_id[decision.record_id].abstract for q in quotes)


@pytest.mark.parametrize("size,expected", [(49, "EXCLUDE"), (50, "EXCLUDE"), (51, "INCLUDE")])
def test_sample_size_boundary(by_id, size, expected):
    record = by_id["SYN008"].model_copy(update={"abstract": by_id["SYN008"].abstract.replace("enrolled 160", f"enrolled {size}")})
    assert eligibility_agent.screen([record])[0][0].decision == expected


@pytest.mark.parametrize("year,expected", [(2014, "EXCLUDE"), (2015, "INCLUDE")])
def test_year_boundary(by_id, year, expected):
    record = by_id["SYN008"].model_copy(update={"publication_year": year})
    assert eligibility_agent.screen([record])[0][0].decision == expected


# ------------------------------------------------- live records: the LLM path, mocked

LIVE = StudyRecord(
    record_id="PMID:1", source_type="pubmed", pmid="1", title="Metformin and cardiovascular outcomes",
    publication_year=2023, publication_types=["Randomized Controlled Trial"],
    abstract="Adults with type 2 diabetes received metformin or placebo. The study population comprised 300 people in total. The outcome was myocardial infarction.",
)


def assessment(**overrides) -> ScopeAssessmentBatch:
    values = dict(record_id="PMID:1", randomized="yes", human="yes", population_match="yes",
                  treatment_match="yes", outcome_match="yes", total_sample_size=300,
                  sample_size_quote="The study population comprised 300 people in total.")
    values.update(overrides)
    return ScopeAssessmentBatch(assessments=[ScopeAssessment(**values)])


def screen_live(monkeypatch, response):
    monkeypatch.setattr(llm, "generate_structured", lambda *a: response)
    return eligibility_agent.screen([LIVE])[0][0]


def test_llm_sample_size_with_verbatim_quote_is_accepted(monkeypatch):
    decision = screen_live(monkeypatch, assessment())
    assert (decision.decision, decision.sample_size) == ("INCLUDE", 300)


def test_llm_sample_size_with_invented_quote_is_rejected(monkeypatch):
    decision = screen_live(monkeypatch, assessment(total_sample_size=900, sample_size_quote="We enrolled 900 patients."))
    assert (decision.decision, decision.sample_size) == ("NEEDS_REVIEW", None)


def test_llm_sample_size_not_present_in_its_own_quote_is_rejected(monkeypatch):
    decision = screen_live(monkeypatch, assessment(total_sample_size=900))
    assert (decision.decision, decision.sample_size) == ("NEEDS_REVIEW", None)


def test_llm_out_of_scope_answer_excludes(monkeypatch):
    decision = screen_live(monkeypatch, assessment(treatment_match="no"))
    assert decision.decision == "EXCLUDE"


def test_llm_unclear_answer_needs_review(monkeypatch):
    decision = screen_live(monkeypatch, assessment(outcome_match="unclear"))
    assert decision.decision == "NEEDS_REVIEW"


def test_llm_failure_never_includes(monkeypatch):
    def broken(*args):
        raise llm.LLMError("quota exhausted")
    monkeypatch.setattr(llm, "generate_structured", broken)
    decisions, errors = eligibility_agent.screen([LIVE])
    assert decisions[0].decision == "NEEDS_REVIEW"
    assert "quota exhausted" in errors[0]


def test_llm_cannot_override_publication_year(monkeypatch):
    called = []
    monkeypatch.setattr(llm, "generate_structured", lambda *a: called.append(1))
    old = LIVE.model_copy(update={"publication_year": 2010})
    assert eligibility_agent.screen([old])[0][0].decision == "EXCLUDE"
    assert called == []
