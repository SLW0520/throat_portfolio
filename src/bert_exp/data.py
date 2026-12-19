from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


ACTIVE_CLASS_IDS = (1, 2, 3, 4)
ALL_CLASS_IDS = (1, 2, 3, 4, 5)
ID_TO_LABEL = {
    1: "1咽部良性肿瘤",
    2: "2咽部恶性肿瘤",
    3: "3喉良性肿瘤",
    4: "4喉恶性肿瘤",
    5: "5声带息肉",
}
PAIR_GROUPS = ((1, 2), (3, 4))


def read_csv_rows(path: Path, split: str | None = None) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if split is not None:
        rows = [row for row in rows if row["split"] == split]
    return rows


def read_teacher_records(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            sample_id = str(record["sample_id"])
            if sample_id in records:
                raise ValueError(f"Duplicate teacher sample_id at {path}:{line_number}: {sample_id}")
            records[sample_id] = record
    return records


def read_pairs(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))
