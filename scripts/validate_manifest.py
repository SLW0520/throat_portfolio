#!/usr/bin/env python3
"""Validate the public four-class manifest before expensive model runs."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import _bootstrap  # noqa: F401


REQUIRED = {
    "sample_id", "label_id", "label_name", "location", "image_path",
    "image_description", "split",
}
SPLITS = {"train", "val", "test"}
LABELS = {"1", "2", "3", "4"}


def validate(path: Path) -> dict[str, object]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        missing = REQUIRED - fields
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError("Manifest is empty")
    ids = [row["sample_id"].strip() for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("sample_id values must be unique")
    bad_split = sorted({row["split"].strip() for row in rows} - SPLITS)
    bad_label = sorted({row["label_id"].strip() for row in rows} - LABELS)
    if bad_split:
        raise ValueError(f"Unknown split values: {bad_split}")
    if bad_label:
        raise ValueError(f"Unknown label_id values: {bad_label}")
    empty = [row["sample_id"] for row in rows if not row["location"].strip() or not row["image_description"].strip()]
    if empty:
        raise ValueError(f"Empty text fields for {len(empty)} samples, e.g. {empty[:3]}")
    counts = Counter((row["split"].strip(), row["label_id"].strip()) for row in rows)
    return {
        "rows": len(rows),
        "splits": {split: sum(1 for row in rows if row["split"].strip() == split) for split in sorted(SPLITS)},
        "class_counts": {f"{split}/{label}": counts[(split, label)] for split in sorted(SPLITS) for label in sorted(LABELS)},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path, default=Path("data/splits_4class.csv"), nargs="?")
    args = parser.parse_args()
    print(validate(args.manifest))


if __name__ == "__main__":
    main()

