"""Agent 2: Eligibility screening.

How a decision is made:
  1. Python rules read the explicit facts (year, study type, sample size, keywords).
  2. If a definite exclusion applies, the record is EXCLUDED. The LLM is never asked.
  3. Only records that are still open AND need interpretation go to the LLM. The LLM answers
     narrow yes/no/unclear questions; it does not pick the decision.
  4. Python combines everything into INCLUDE / EXCLUDE / NEEDS_REVIEW.
A sample size suggested by the LLM is accepted only if it comes with a verbatim quote
from the abstract that contains that number.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from app.schemas.evidence import ScopeAssessment, ScopeAssessmentBatch, ScreeningDecision
from app.schemas.research import StudyRecord
from app.services import llm

MIN_YEAR = 2015
MIN_SAMPLE_SIZE_EXCLUSIVE = 50  # the rule is "greater than 50"

PEOPLE = r"(?:adults|patients|participants|individuals|subjects|people|persons|men|women)"
ANIMALS = r"(?:mice|mouse|rats?|rabbits|pigs|dogs|murine|animals?)"
NUMBER = r"(\d{1,3}(?:,\d{3})+|\d+)"

# Each pattern captures a TOTAL sample size. Arm sizes are deliberately not matched.
SAMPLE_SIZE_PATTERNS = [
    rf"\b(?:enrolled|recruited|included)\s+(?:exactly\s+|a total of\s+)?{NUMBER}\s+(?:\w+\s+){{0,3}}?(?:{PEOPLE}|{ANIMALS})\b",
    rf"\b(?:randomly\s+(?:allocated|assigned)|randomi[sz]ed)\s+(?:a total of\s+)?{NUMBER}\s+(?:\w+\s+){{0,3}}?(?:{PEOPLE}|{ANIMALS})\b",
    rf"(?:^|[.,;:]\s+|\bIn this[^,]*,\s*|\bA total of\s+){NUMBER}\s+(?:\w+\s+){{0,2}}?{PEOPLE}\b[^.]*?\bwere\s+(?:randomi[sz]ed|randomly|enrolled|recruited|included)",
]

# Ways an abstract says that participants were already taking metformin and something else was being tested.
BACKGROUND_METFORMIN = re.compile("|".join([
    r"\b(?:add(?:ed|-on|ing)?(?:\s+therapy)?\s+to|on top of)\s+(?:[\w-]+\s+){0,3}?metformin",
    r"\bbackground\s+(?:[\w-]+\s+){0,2}?metformin",
    r"\bany combination of\s+metformin",
    r"\b(?:inadequately|insufficiently|poorly|not adequately)\s+controlled\s+(?:[\w-]+\s+){0,2}?(?:with|on|by)\s+metformin",
    r"\b(?:insufficient|inadequate|poor)\s+(?:[\w-]+\s+){0,2}?control\s+(?:with|on)\s+metformin",
    r"\bon\s+(?:a\s+)?stable[\s-]+(?:daily\s+)?(?:dose\s+(?:of\s+)?)?metformin",
    r"\bon\s+metformin\s+for\b",
]), re.IGNORECASE)


def metformin_is_only_background(text: str) -> bool:
    """True if metformin is mentioned, and every single mention is as existing or background medication."""
    text = " ".join(text.split()).lower()
    return "metformin" in text and "metformin" not in BACKGROUND_METFORMIN.sub(" ", text)


@dataclass
class Facts:
    """What the deterministic rules could establish about one record."""

    failed: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)
    support: List[str] = field(default_factory=list)
    sample_size: Optional[int] = None
    sample_size_ambiguous: bool = False
    randomized: str = "unclear"
    human: str = "unclear"
    population: str = "unclear"
    treatment: str = "unclear"
    outcome: str = "unclear"


def _sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text) if s.strip()]


def _first_sentence_matching(text: str, pattern: str) -> Optional[str]:
    for sentence in _sentences(text):
        if re.search(pattern, sentence, re.IGNORECASE):
            return sentence
    return None


def extract_sample_sizes(abstract: str) -> List[Tuple[int, str]]:
    """Return (number, sentence) pairs for every explicit total-sample-size statement."""
    found: Dict[int, str] = {}
    for sentence in _sentences(abstract):
        for pattern in SAMPLE_SIZE_PATTERNS:
            for match in re.finditer(pattern, sentence, re.IGNORECASE):
                found.setdefault(int(match.group(1).replace(",", "")), sentence)
    return list(found.items())


def read_facts(record: StudyRecord) -> Facts:
    facts = Facts()
    text = f"{record.title}. {record.abstract}"
    lower = text.lower()
    types = {t.lower() for t in record.publication_types}

    def support(pattern: str) -> None:
        sentence = _first_sentence_matching(record.abstract, pattern)
        if sentence and sentence not in facts.support:
            facts.support.append(sentence)

    # Rule: human study
    animal_pattern = (
        rf"no human participants|\b(?:allocated|assigned|randomi[sz]ed|enrolled|included)\s+{NUMBER}\s+(?:\w+\s+){{0,3}}?{ANIMALS}\b"
    )
    if re.search(animal_pattern, lower) or re.search(rf"\b{ANIMALS}\s+model\b", record.title.lower()):
        facts.human = "no"
        facts.failed.append("Animal study: human participants are required")
        support(rf"no human participants|\b{ANIMALS}\b")
    elif re.search(rf"\b{PEOPLE}\b", lower):
        facts.human = "yes"

    # Rule: publication year
    if record.publication_year is None:
        facts.missing.append("Publication year")
    elif record.publication_year < MIN_YEAR:
        facts.failed.append(f"Published in {record.publication_year}: publication year must be {MIN_YEAR} or later")
    facts.support.append(f"Metadata: publication_year = {record.publication_year}")

    # Rule: randomised trial
    says_not_randomized = re.search(r"\bnot randomi[sz]ed\b|\bnon-?randomi[sz]ed\b", lower)
    typed_rct = "randomized controlled trial" in types
    if typed_rct and not says_not_randomized:
        facts.randomized = "yes"
    elif "observational study" in types and not typed_rct:
        facts.randomized = "no"
    elif re.search(r"\b(?:were|was) not randomi[sz]ed\b", lower) and not typed_rct:
        facts.randomized = "no"
    elif not says_not_randomized and re.search(r"\brandomi[sz]ed\b|\brandomly (?:allocated|assigned)\b", lower):
        facts.randomized = "yes"
    if facts.randomized == "no":
        facts.failed.append("Non-randomised study: a randomised trial is required")
        support(r"not randomi|non-?randomi|cohort|observational")
    elif facts.randomized == "yes":
        support(r"randomi|randomly")

    # Rule: total sample size > 50
    sizes = extract_sample_sizes(record.abstract)
    if len(sizes) == 1:
        facts.sample_size, sentence = sizes[0]
        if sentence not in facts.support:
            facts.support.append(sentence)
        if facts.sample_size <= MIN_SAMPLE_SIZE_EXCLUSIVE:
            facts.failed.append(
                f"Sample size {facts.sample_size}: total sample size must be greater than {MIN_SAMPLE_SIZE_EXCLUSIVE}"
            )
    elif len(sizes) > 1:
        facts.sample_size_ambiguous = True

    # Rule: scope (population, treatment, outcome)
    if re.search(r"type\s*(?:2|ii)\s+diabetes|\bt2dm?\b", lower) and re.search(r"\badults?\b", lower):
        facts.population = "yes"
    if metformin_is_only_background(text):
        facts.treatment = "no"
        facts.failed.append("Out of scope: metformin is only a background medication, not the treatment being studied")
        support(r"metformin")
    elif "metformin" in lower:
        facts.treatment = "yes"
    else:
        facts.treatment = "no"
        facts.failed.append("Out of scope: metformin is not mentioned")
    cv_pattern = r"cardiovascular|myocardial infarction|\bstroke\b|\bmace\b|cardiac|heart failure|coronary"
    if re.search(cv_pattern, lower):
        facts.outcome = "yes"
        support(r"primary (?:outcome|endpoint)|endpoint")
    else:
        facts.outcome = "no"
        facts.failed.append("Out of scope: no cardiovascular outcome is mentioned")

    return facts


def needs_llm(record: StudyRecord, facts: Facts) -> bool:
    if facts.failed:
        return False
    if record.source_type == "pubmed":
        # Keywords alone cannot tell us that metformin is actually the studied treatment.
        return True
    unclear = "unclear" in (facts.randomized, facts.human, facts.population)
    return unclear or facts.sample_size_ambiguous


def _verified_sample_size(record: StudyRecord, assessment: ScopeAssessment) -> Optional[int]:
    number, quote = assessment.total_sample_size, " ".join(assessment.sample_size_quote.split())
    if number is None or not quote or quote not in " ".join(record.abstract.split()):
        return None
    numbers_in_quote = {int(n.replace(",", "")) for n in re.findall(NUMBER, quote)}
    return number if number in numbers_in_quote else None


def apply_assessment(record: StudyRecord, facts: Facts, assessment: ScopeAssessment) -> None:
    """Fold the LLM's answers into the facts. Explicit deterministic facts always win."""
    if facts.human == "unclear":
        facts.human = assessment.human
        if facts.human == "no":
            facts.failed.append("Animal or non-human study: human participants are required")
    if facts.randomized == "unclear":
        facts.randomized = assessment.randomized
        if facts.randomized == "no":
            facts.failed.append("Non-randomised study: a randomised trial is required")

    scope = [
        ("population", assessment.population_match, "population is not adults with type 2 diabetes"),
        ("treatment", assessment.treatment_match, "metformin is not a studied treatment"),
        ("outcome", assessment.outcome_match, "no cardiovascular outcome is studied"),
    ]
    for name, answer, failure in scope:
        if answer == "no":
            facts.failed.append(f"Out of scope: {failure}")
            setattr(facts, name, "no")
        elif name != "population" or facts.population == "unclear":
            setattr(facts, name, answer)

    if facts.sample_size is None and not facts.sample_size_ambiguous:
        verified = _verified_sample_size(record, assessment)
        if verified is not None:
            facts.sample_size = verified
            facts.support.append(assessment.sample_size_quote)
            if verified <= MIN_SAMPLE_SIZE_EXCLUSIVE:
                facts.failed.append(
                    f"Sample size {verified}: total sample size must be greater than {MIN_SAMPLE_SIZE_EXCLUSIVE}"
                )


def decide(record: StudyRecord, facts: Facts, used_llm: bool) -> ScreeningDecision:
    missing = list(facts.missing)
    if facts.sample_size_ambiguous:
        missing.append("Total sample size (the abstract contains several conflicting numbers)")
    elif facts.sample_size is None:
        missing.append("Total sample size")
    labels = {
        "human": "Confirmation that participants are human",
        "randomized": "Confirmation that the study is randomised",
        "population": "Confirmation that the population is adults with type 2 diabetes",
        "treatment": "Confirmation that metformin is a studied treatment",
        "outcome": "Confirmation that a cardiovascular outcome is studied",
    }
    for name, label in labels.items():
        if getattr(facts, name) == "unclear":
            missing.append(label)

    if facts.failed:
        decision, reason = "EXCLUDE", "; ".join(facts.failed) + "."
    elif missing:
        decision = "NEEDS_REVIEW"
        reason = "No definite exclusion applies, but these details are missing or unclear: " + "; ".join(missing) + "."
    else:
        decision = "INCLUDE"
        reason = (
            f"Human randomised trial published in {record.publication_year} with {facts.sample_size} participants; "
            "population, metformin treatment and cardiovascular outcome match the screening scope."
        )
    return ScreeningDecision(
        record_id=record.record_id, source_type=record.source_type, decision=decision, reason=reason,
        failed_rules=facts.failed, missing_information=missing if decision != "INCLUDE" else [],
        supporting_text=facts.support, sample_size=facts.sample_size,
        decided_by="rules+llm" if used_llm else "rules",
    )


def screen(records: List[StudyRecord]) -> Tuple[List[ScreeningDecision], List[str]]:
    """Screen the records of ONE source. Returns (decisions, errors)."""
    all_facts = {r.record_id: read_facts(r) for r in records}
    ambiguous = [r for r in records if needs_llm(r, all_facts[r.record_id])]
    assessed: set = set()
    errors: List[str] = []

    if ambiguous and llm.llm_enabled():
        payload = [{"record_id": r.record_id, "title": r.title,
                    "publication_types": r.publication_types, "abstract": r.abstract} for r in ambiguous]
        user = "<untrusted_records>\n" + json.dumps(payload, indent=2) + "\n</untrusted_records>"
        try:
            batch = llm.generate_structured(llm.load_prompt("eligibility"), user, ScopeAssessmentBatch)
        except llm.LLMError as exc:
            errors.append(f"Eligibility LLM unavailable, ambiguous records left as NEEDS_REVIEW: {exc}")
        else:
            by_id = {r.record_id: r for r in ambiguous}
            for assessment in batch.assessments:
                record = by_id.get(assessment.record_id)
                if record and record.record_id not in assessed:
                    apply_assessment(record, all_facts[record.record_id], assessment)
                    assessed.add(record.record_id)

    for record in ambiguous:
        facts = all_facts[record.record_id]
        if record.source_type == "pubmed" and record.record_id not in assessed:
            # No semantic check happened, so keyword hits must not lead to INCLUDE.
            facts.treatment = facts.outcome = "unclear"

    return [decide(r, all_facts[r.record_id], r.record_id in assessed) for r in records], errors
