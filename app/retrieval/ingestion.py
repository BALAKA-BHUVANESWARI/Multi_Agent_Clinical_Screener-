"""Load and validate the synthetic dataset."""

import json
from pathlib import Path
from typing import List

from app.schemas.research import StudyRecord


def load_synthetic_records(path: Path) -> List[StudyRecord]:
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)

    records = [StudyRecord(**item) for item in payload["records"]]

    if not records:
        raise ValueError(f"No records found in {path}")
    ids = [r.record_id for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate record_id values in {path}")
    for record in records:
        if record.source_type != "synthetic":
            raise ValueError(f"{record.record_id} is not labelled source_type='synthetic'")
        if record.pmid is not None:
            raise ValueError(f"{record.record_id} is synthetic but has a PMID")
    return records
