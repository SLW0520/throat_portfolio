"""Dataset validation and deterministic stratified splitting."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Iterable

from .config import PROJECT_ROOT
from .labels import ID_TO_LABEL, normalize_label


REQUIRED_COLUMNS = ("类别", "位置描述", "图片", "AI_图片描述")


def _sample_id(image_value: str) -> str:
    return Path(str(image_value).replace("\\", "/")).stem


def read_source_rows(csv_path: Path, image_root: Path) -> list[dict[str, str]]:
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing_columns = [name for name in REQUIRED_COLUMNS if name not in (reader.fieldnames or [])]
        if missing_columns:
            raise ValueError(f"CSV is missing columns: {missing_columns}")
        rows = []
        seen_ids: set[str] = set()
        for source_index, row in enumerate(reader, start=1):
            sample_id = _sample_id(row["图片"])
            if sample_id in seen_ids:
                raise ValueError(f"Duplicate sample_id derived from image path: {sample_id}")
            seen_ids.add(sample_id)
            image_path = image_root / Path(row["图片"]).name
            if not image_path.is_file():
                raise FileNotFoundError(f"Missing image for sample {sample_id}: {image_path}")
            label_id = normalize_label(row["类别"])
            rows.append(
                {
                    "sample_id": sample_id,
                    "source_index": str(source_index),
                    "label_id": str(label_id),
                    "label_name": ID_TO_LABEL[label_id],
                    "location": row["位置描述"].strip(),
                    "image_path": str(Path(row["图片"].replace("\\", "/"))),
                    "image_description": row["AI_图片描述"].strip(),
                }
            )
    if not rows:
        raise ValueError(f"No usable samples found in {csv_path}")
    return rows


def _split_indices(labels: list[int], seed: int) -> tuple[list[int], list[int], list[int]]:
    from sklearn.model_selection import train_test_split

    indices = list(range(len(labels)))
    train_indices, temporary_indices = train_test_split(
        indices,
        test_size=0.30,
        random_state=seed,
        stratify=labels,
    )
    temporary_labels = [labels[index] for index in temporary_indices]
    val_indices, test_indices = train_test_split(
        temporary_indices,
        test_size=0.50,
        random_state=seed,
        stratify=temporary_labels,
    )
    return sorted(train_indices), sorted(val_indices), sorted(test_indices)


def create_split_manifest(
    csv_path: Path,
    image_root: Path,
    output_path: Path,
    seed: int = 42,
    overwrite: bool = False,
) -> dict[str, Counter[int]]:
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Split manifest already exists: {output_path}. Use --overwrite to replace it."
        )
    rows = read_source_rows(csv_path, image_root)
    labels = [int(row["label_id"]) for row in rows]
    train_indices, val_indices, test_indices = _split_indices(labels, seed)
    split_by_index = {
        **{index: "train" for index in train_indices},
        **{index: "val" for index in val_indices},
        **{index: "test" for index in test_indices},
    }
    for index, row in enumerate(rows):
        row["split"] = split_by_index[index]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with output_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return split_statistics(rows)


def read_manifest(path: Path, split: str | None = None) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        image_path = Path(row["image_path"])
        if not image_path.is_absolute():
            row["image_path"] = str((PROJECT_ROOT / image_path).resolve())
    if split is not None:
        rows = [row for row in rows if row["split"] == split]
    return rows


def split_statistics(rows: Iterable[dict[str, str]]) -> dict[str, Counter[int]]:
    statistics: dict[str, Counter[int]] = {}
    for row in rows:
        statistics.setdefault(row["split"], Counter())[int(row["label_id"])] += 1
    return statistics
