"""Append-only experiment result registry."""

from __future__ import annotations

import csv
import fcntl
import json
from datetime import datetime
from pathlib import Path
from typing import Any


CSV_FIELDS = (
    "timestamp",
    "run_id",
    "experiment",
    "modality",
    "method",
    "seed",
    "best_epoch",
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
    "macro_auc_ovr",
    "train_seconds",
    "peak_gpu_memory_gib",
    "output_dir",
)


def _locked_append(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.write(text)
        handle.flush()
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def append_result(
    record: dict[str, Any],
    jsonl_path: Path,
    text_path: Path,
    csv_path: Path,
) -> None:
    record = dict(record)
    record.setdefault("timestamp", datetime.now().astimezone().isoformat(timespec="seconds"))
    _locked_append(jsonl_path, json.dumps(record, ensure_ascii=False) + "\n")

    metrics = record.get("metrics", {})
    lines = [
        "=" * 80,
        f"timestamp: {record['timestamp']}",
        f"run_id: {record.get('run_id')}",
        f"experiment: {record.get('experiment')}",
        f"modality/method: {record.get('modality')} / {record.get('method')}",
        f"seed: {record.get('seed')}",
        f"best_epoch: {record.get('best_epoch')}",
    ]
    for key in (
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_precision",
        "weighted_recall",
        "weighted_f1",
        "macro_auc_ovr",
    ):
        lines.append(f"{key}: {metrics.get(key)}")
    lines.extend(
        [
            f"train_seconds: {record.get('train_seconds')}",
            f"peak_gpu_memory_gib: {record.get('peak_gpu_memory_gib')}",
            f"output_dir: {record.get('output_dir')}",
            "",
        ]
    )
    _locked_append(text_path, "\n".join(lines))

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("a+", encoding="utf-8-sig", newline="") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.seek(0, 2)
        is_empty = handle.tell() == 0
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if is_empty:
            writer.writeheader()
        row = {
            "timestamp": record["timestamp"],
            "run_id": record.get("run_id"),
            "experiment": record.get("experiment"),
            "modality": record.get("modality"),
            "method": record.get("method"),
            "seed": record.get("seed"),
            "best_epoch": record.get("best_epoch"),
            "train_seconds": record.get("train_seconds"),
            "peak_gpu_memory_gib": record.get("peak_gpu_memory_gib"),
            "output_dir": record.get("output_dir"),
        }
        for metric_name in (
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_f1",
            "macro_auc_ovr",
        ):
            row[metric_name] = metrics.get(metric_name)
        writer.writerow(row)
        handle.flush()
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
