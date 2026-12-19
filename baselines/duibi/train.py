from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from .common import (
    CLASS_IDS,
    DATA_PATH,
    DEFAULT_OUTPUT_ROOT,
    ImageTextClassificationDataset,
    ImageTextCollator,
    TextClassificationDataset,
    TextCollator,
    build_metrics,
    build_prediction_rows,
    build_text_records,
    load_rows,
    save_csv,
    save_json,
    set_seed,
    split_rows,
)
from .models import ImageTextClassifier, TextClassifier


@dataclass(frozen=True)
class ExperimentSpec:
    name: str
    kind: str
    text_model_name: str
    vision_model_name: str | None = None
    include_image_description: bool = True
    image_size: int = 224
    max_length: int = 512
    batch_size: int = 8
    epochs: int = 20
    patience: int = 3
    seed: int = 42
    lr_text: float = 2e-5
    lr_head: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    grad_accum_steps: int = 1
    freeze_image_backbone: bool = True
    output_root: Path = DEFAULT_OUTPUT_ROOT
    num_workers: int = 0


def _make_run_dir(spec: ExperimentSpec) -> Path:
    run_id = f"{spec.name}_seed{spec.seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir = spec.output_root / spec.name / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    return output_dir


def _get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _linear_schedule_with_warmup(optimizer: AdamW, warmup_steps: int, total_steps: int) -> LambdaLR:
    warmup_steps = max(1, warmup_steps)
    total_steps = max(total_steps, warmup_steps + 1)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps + 1) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 1.0 - progress)

    return LambdaLR(optimizer, lr_lambda)


def _move_text_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        "input_ids": batch["input_ids"].to(device),
        "attention_mask": batch["attention_mask"].to(device),
        "labels": batch["labels"].to(device),
    }


def _move_mm_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        "input_ids": batch["input_ids"].to(device),
        "attention_mask": batch["attention_mask"].to(device),
        "pixel_values": batch["pixel_values"].to(device),
        "labels": batch["labels"].to(device),
    }


def _train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: AdamW,
    scheduler: LambdaLR,
    device: torch.device,
    kind: str,
    grad_accum_steps: int,
) -> float:
    model.train()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    step_count = 0
    optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(loader):
        batch_records = batch.pop("records")
        _ = batch_records
        if kind == "text":
            inputs = _move_text_batch(batch, device)
            logits = model(inputs["input_ids"], inputs["attention_mask"])
        else:
            inputs = _move_mm_batch(batch, device)
            logits = model(inputs["input_ids"], inputs["attention_mask"], inputs["pixel_values"])
        loss = criterion(logits, inputs["labels"]) / grad_accum_steps
        loss.backward()
        total_loss += float(loss.item()) * grad_accum_steps
        if (step + 1) % grad_accum_steps == 0 or step + 1 == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step_count += 1
    return total_loss / max(1, len(loader))


@torch.no_grad()
def _evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    kind: str,
) -> tuple[float, dict[str, Any], list[dict[str, Any]], np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    all_true: list[int] = []
    all_pred: list[int] = []
    all_prob: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    total_loss = 0.0
    for batch in loader:
        records = batch.pop("records")
        if kind == "text":
            inputs = _move_text_batch(batch, device)
            logits = model(inputs["input_ids"], inputs["attention_mask"])
        else:
            inputs = _move_mm_batch(batch, device)
            logits = model(inputs["input_ids"], inputs["attention_mask"], inputs["pixel_values"])
        loss = criterion(logits, inputs["labels"])
        total_loss += float(loss.item())
        prob = torch.softmax(logits, dim=-1)
        pred = torch.argmax(prob, dim=-1)
        true = inputs["labels"]
        all_true.extend(true.cpu().tolist())
        all_pred.extend(pred.cpu().tolist())
        all_prob.extend(prob.cpu().numpy())
        rows.extend(records)
    y_true = np.asarray([label + 1 for label in all_true], dtype=int)
    y_pred = np.asarray([label + 1 for label in all_pred], dtype=int)
    y_prob = np.asarray(all_prob, dtype=np.float32)
    metrics = build_metrics(y_true, y_pred, y_prob=y_prob, class_ids=CLASS_IDS)
    return total_loss / max(1, len(loader)), metrics, rows, y_true, y_pred, y_prob


def _save_history(path: Path, history: list[dict[str, Any]]) -> None:
    if not history:
        return
    save_csv(path, history)


def _prepare_loaders(
    spec: ExperimentSpec,
    tokenizer: Any,
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
):
    if spec.kind == "text":
        train_dataset = TextClassificationDataset(train_records)
        val_dataset = TextClassificationDataset(val_records)
        test_dataset = TextClassificationDataset(test_records)
        train_collator = TextCollator(tokenizer, spec.max_length)
        eval_collator = TextCollator(tokenizer, spec.max_length)
    else:
        train_dataset = ImageTextClassificationDataset(train_records)
        val_dataset = ImageTextClassificationDataset(val_records)
        test_dataset = ImageTextClassificationDataset(test_records)
        train_collator = ImageTextCollator(tokenizer, spec.max_length, spec.image_size, train=True)
        eval_collator = ImageTextCollator(tokenizer, spec.max_length, spec.image_size, train=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=spec.batch_size,
        shuffle=True,
        num_workers=spec.num_workers,
        collate_fn=train_collator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=spec.batch_size,
        shuffle=False,
        num_workers=spec.num_workers,
        collate_fn=eval_collator,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=spec.batch_size,
        shuffle=False,
        num_workers=spec.num_workers,
        collate_fn=eval_collator,
    )
    return train_loader, val_loader, test_loader


def run_experiment(spec: ExperimentSpec) -> dict[str, Any]:
    set_seed(spec.seed)
    device = _get_device()
    output_dir = _make_run_dir(spec)
    rows = load_rows(DATA_PATH)
    row_splits = split_rows(rows)
    train_records = build_text_records(
        row_splits["train"],
        include_image_description=spec.include_image_description,
    )
    val_records = build_text_records(
        row_splits["val"],
        include_image_description=spec.include_image_description,
    )
    test_records = build_text_records(
        row_splits["test"],
        include_image_description=spec.include_image_description,
    )
    serializable_spec = {
        key: (str(value) if isinstance(value, Path) else value)
        for key, value in spec.__dict__.items()
    }
    save_json(
        output_dir / "run_config.json",
        {
            "spec": serializable_spec,
            "device": str(device),
            "data_path": str(DATA_PATH),
        },
    )

    tokenizer = AutoTokenizer.from_pretrained(spec.text_model_name, use_fast=True)
    train_loader, val_loader, test_loader = _prepare_loaders(
        spec,
        tokenizer,
        train_records,
        val_records,
        test_records,
    )

    if spec.kind == "text":
        model = TextClassifier(spec.text_model_name, num_labels=len(CLASS_IDS)).to(device)
        optimizer = AdamW(model.optim_groups(spec.lr_text, spec.weight_decay))
    else:
        assert spec.vision_model_name is not None
        model = ImageTextClassifier(
            text_model_name=spec.text_model_name,
            vision_model_name=spec.vision_model_name,
            num_labels=len(CLASS_IDS),
            freeze_image_backbone=spec.freeze_image_backbone,
        ).to(device)
        optimizer = AdamW(model.optim_groups(spec.lr_text, spec.lr_head, spec.weight_decay))

    total_steps = math.ceil(len(train_loader) / max(1, spec.grad_accum_steps)) * spec.epochs
    warmup_steps = max(1, int(total_steps * spec.warmup_ratio))
    scheduler = _linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    history: list[dict[str, Any]] = []
    best_score = -1.0
    best_state = None
    best_epoch = 0
    stale_epochs = 0
    start_time = time.perf_counter()
    for epoch in range(1, spec.epochs + 1):
        train_loss = _train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            device,
            spec.kind,
            spec.grad_accum_steps,
        )
        val_loss, val_metrics, _, _, _, _ = _evaluate(model, val_loader, device, spec.kind)
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "accuracy": val_metrics["accuracy"],
            "macro_f1": val_metrics["macro_f1"],
            "weighted_f1": val_metrics["weighted_f1"],
            "macro_precision": val_metrics["macro_precision"],
            "macro_recall": val_metrics["macro_recall"],
        }
        history.append(record)
        if val_metrics["macro_f1"] > best_score:
            best_score = float(val_metrics["macro_f1"])
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            torch.save(best_state, output_dir / "best_model.pt")
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= spec.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    test_loss, test_metrics, test_records, y_true, y_pred, y_prob = _evaluate(
        model, test_loader, device, spec.kind
    )
    prediction_rows = build_prediction_rows(test_records, y_true, y_pred, y_prob, class_ids=CLASS_IDS)
    save_csv(output_dir / "test_predictions.csv", prediction_rows)
    save_json(output_dir / "test_metrics.json", test_metrics)
    save_json(
        output_dir / "summary.json",
        {
            "spec": serializable_spec,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_score,
            "test_loss": test_loss,
            "test_metrics": test_metrics,
            "elapsed_seconds": time.perf_counter() - start_time,
        },
    )
    _save_history(output_dir / "history.csv", history)
    return {
        "output_dir": str(output_dir),
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_score,
        "test_metrics": test_metrics,
    }


def build_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr-text", type=float, default=2e-5)
    parser.add_argument("--lr-head", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.set_defaults(freeze_image_backbone=True)
    parser.add_argument("--unfreeze-image-backbone", action="store_false", dest="freeze_image_backbone")
    return parser
