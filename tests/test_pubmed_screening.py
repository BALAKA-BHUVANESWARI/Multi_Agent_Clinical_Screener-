"""Regression tests for two bugs found by running the app against live PubMed.

1. Trials of other drugs were sometimes INCLUDED because the patients were also taking metformin.
2. Decimals printed with a raised dot (The Lancet: 0·5) were not read as numbers, so correct values
   were flagged as invented.

The sentences below are taken from the abstracts that exposed the bugs.
"""

import pytest

from app.agents import critic_agent, eligibility_agent
from app.schemas.research import StudyRecord
from app.services import llm


def pubmed_record(title, abstract):
    return StudyRecord(record_id="PMID:1", source_type="pubmed", pmid="1", title=title, publication_year=2021,
                       publication_types=["Randomized Controlled Trial"], abstract=abstract)


BACKGROUND_ONLY = [
    ("Tirzepatide versus insulin glargine in type 2 diabetes and increased cardiovascular risk",
     "Eligible participants had type 2 diabetes treated with any combination of metformin, sulfonylurea, or an SGLT2 inhibitor."),
    ("Once-weekly semaglutide versus once-daily insulin glargine as add-on to metformin (with or without sulfonylureas)",
     "Patients were inadequately controlled with metformin. They had insufficient glycaemic control with metformin. "
     "Previous background metformin and sulfonylurea treatment was continued. Cardiovascular deaths were recorded."),
    ("Glycemia Reduction in Type 2 Diabetes - Microvascular and Cardiovascular Outcomes",
     "We assessed four glucose-lowering medications, added to metformin, in participants with type 2 diabetes."),
    ("Effects of once-weekly semaglutide vs once-daily canagliflozin on body composition",
     "Adults with type 2 diabetes on a stable daily dose of metformin were randomised. Cardiovascular disease risk "
     "was noted in individuals on stable-dose metformin therapy."),
    ("Vitamin B12 Supplementation in Diabetic Neuropathy",
     "90 patients with type 2 diabetes on metformin for at least four years underwent cardiovascular autonomic reflex tests."),
]


@pytest.mark.parametrize("title,abstract", BACKGROUND_ONLY)
def test_trial_of_another_drug_is_excluded_without_asking_the_llm(title, abstract, monkeypatch):
    def must_not_be_called(*args, **kwargs):
        raise AssertionError("the LLM should not decide this")

    monkeypatch.setattr(llm, "llm_enabled", lambda: True)
    monkeypatch.setattr(llm, "generate_structured", must_not_be_called)
    [decision], errors = eligibility_agent.screen([pubmed_record(title, abstract)])
    assert decision.decision == "EXCLUDE" and not errors
    assert "background medication" in decision.reason


@pytest.mark.parametrize("title,abstract", [
    ("Metformin and cardiovascular events in type 2 diabetes", "Adults were randomised to metformin or placebo."),
    ("Atorvastatin in type 2 diabetes", "Patients inadequately controlled on metformin were randomised to a higher dose "
     "of metformin or to placebo. Cardiovascular events were recorded."),
    ("Early treatment of type 2 diabetes", "Adults were randomly assigned to metformin versus glipizide. "
     "The primary outcome was cardiovascular events."),
    ("Metformin added to insulin in type 2 diabetes", "The primary outcome was a composite of cardiovascular events."),
])
def test_a_trial_that_may_be_testing_metformin_is_not_excluded_by_this_rule(title, abstract):
    facts = eligibility_agent.read_facts(pubmed_record(title, abstract))
    assert not any("background" in reason for reason in facts.failed)


@pytest.mark.parametrize("text,expected", [("0·5 mg", 0.5), ("p<0·0001", 0.0001), ("hazard ratio 0⋅74", 0.74), ("0.5 mg", 0.5)])
def test_raised_dot_decimals_are_read_as_decimals(text, expected):
    assert critic_agent.numbers_in(text) == {expected}


def test_raised_dot_percentages():
    assert critic_agent.percentages_in("reduced by 1·21%") == {1.21}


def test_abstract_text_is_normalised_when_a_record_is_built():
    record = pubmed_record("Dose 0·5 mg", "Both p<0·0001.")
    assert record.title == "Dose 0.5 mg" and record.abstract == "Both p<0.0001."


def test_a_p_value_printed_with_a_raised_dot_is_not_called_invented():
    record = pubmed_record("Metformin trial", "Events were lower with metformin (p=0·0021).")
    row = {"record_id": "PMID:1", "source_type": "pubmed", "sample_size": "Not reported in the abstract.",
           "event_counts": "Not reported in the abstract.", "follow_up": "Not reported in the abstract.",
           "p_values": "p=0.0021", "confidence_intervals": "Not reported in the abstract."}
    issues = critic_agent.deterministic_checks("pubmed", [record], [{"record_id": "PMID:1", "decision": "NEEDS_REVIEW"}],
                                               [row], "", ["Small."])
    assert not [i for i in issues if i.check == "missing_info_as_fact"]
