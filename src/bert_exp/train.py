from __future__ import annotations

import csv
import json
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sklearn.metrics import confusion_matrix
from torch.utils.data import ConcatDataset

from throat_exp.modeling import build_training_arguments, load_model_and_processors
from throat_exp.results import append_result

from .config import BERT_ROOT, bert_path, throat_path
from .data import ACTIVE_CLASS_IDS, ID_TO_LABEL, PAIR_GROUPS, read_csv_rows, read_pairs, read_teacher_records
from .metrics import classification_metrics, softmax
from .modeling import (
    PairedRationaleCollator,
    PairedClassificationDataset,
    PairedRationaleDataset,
    SingleCaseDataset,
    SingleRationaleDataset,
    class_token_ids,
    label_rows_to_ids,
    make_preprocess_logits,
)


def _resolved_config(config: dict[str, Any], method: str) -> dict[str, Any]:
    resolved = dict(config)
    resolved["name"] = config["experiment"]["name"]
    resolved["method"] = method
    resolved["modality"] = "language"
    resolved["model_path"] = str(throat_path(config["model"]["path"]))
    resolved["data"] = {}
    for key, value in config["data"].items():
        if key in {"class_ids", "pair_groups"}:
            resolved["data"][key] = value
        elif isinstance(value, (str, Path)):
            resolved["data"][key] = str(bert_path(value))
        else:
            resolved["data"][key] = value
    resolved["prompts"] = {
        key: str(bert_path(value)) for key, value in config["prompts"].items()
    }
    resolved["training"] = dict(config["training"])
    resolved["training"]["output_root"] = str(
        bert_path(config["training"]["output_root"])
    )
    resolved["results"] = {
        key: str(bert_path(value)) for key, value in config["results"].items()
    }
    resolved["distillation"] = dict(config.get("distillation", {}))
    return resolved


def _class_ids(config: dict[str, Any]) -> tuple[int, ...]:
    raw = config["data"].get("class_ids", ACTIVE_CLASS_IDS)
    return tuple(int(value) for value in raw)


def _method_suffix(class_ids: tuple[int, ...]) -> str:
    return f"{len(class_ids)}class"


def _pair_groups(config: dict[str, Any]) -> tuple[tuple[int, int], ...]:
    raw = config["data"].get("pair_groups", PAIR_GROUPS)
    return tuple((int(first), int(second)) for first, second in raw)


def _expected_pair_count(train_rows: list[dict[str, str]], pair_groups: tuple[tuple[int, int], ...]) -> int:
    return sum(
        max(
            sum(1 for row in train_rows if int(row["label_id"]) == first_class),
            sum(1 for row in train_rows if int(row["label_id"]) == second_class),
        )
        for first_class, second_class in pair_groups
    )


def _prepare_language_run(
    config: dict[str, Any],
    method: str,
    required_data_keys: tuple[str, ...],
) -> tuple[
    dict[str, Any],
    int,
    str,
    dict[str, list[dict[str, str]]],
    Path,
    dict[str, Path],
    Any,
    Any,
    list[int],
    tuple[int, ...],
    list[dict[str, str]],
]:
    config = _resolved_config(config, method)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Qwen3-8B QLoRA training")
    for name in required_data_keys:
        path = Path(config["data"][name])
        if not path.is_file():
            raise FileNotFoundError(f"Missing data.{name}: {path}")

    seed = int(config["training"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    all_rows = read_csv_rows(Path(config["data"]["manifest"]))
    rows_by_split = {
        split: [row for row in all_rows if row["split"] == split]
        for split in ("train", "val", "test")
    }
    pairs: list[dict[str, str]] = []
    pairs_path = config["data"].get("pairs")
    if pairs_path is not None:
        pairs = read_pairs(Path(pairs_path))
        expected_pairs = _expected_pair_count(rows_by_split["train"], _pair_groups(config))
        if len(pairs) != expected_pairs:
            raise ValueError(f"Expected {expected_pairs} training pairs, found {len(pairs)}")

    timestamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    run_id = f"{config['name']}_seed{seed}_{timestamp}"
    output_dir = Path(config["training"]["output_root"]) / config["name"] / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "resolved_config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, allow_unicode=True, sort_keys=False)

    torch.cuda.reset_peak_memory_stats()
    model, tokenizer, _ = load_model_and_processors(config)
    class_ids = _class_ids(config)
    token_ids = class_token_ids(tokenizer, class_ids)
    prompt = {key: Path(value) for key, value in config["prompts"].items()}
    return (
        config,
        seed,
        run_id,
        rows_by_split,
        output_dir,
        prompt,
        model,
        tokenizer,
        token_ids,
        class_ids,
        pairs,
    )


def _compute_metrics(token_ids: list[int], class_ids: tuple[int, ...]):
    def compute(eval_prediction: Any) -> dict[str, Any]:
        y_true = label_rows_to_ids(eval_prediction.label_ids, token_ids, class_ids)
        return classification_metrics(y_true, np.asarray(eval_prediction.predictions), class_ids)

    return compute


def _single_system_prompt(prompt: dict[str, Path]) -> Path:
    if "classification_system_single" in prompt:
        return prompt["classification_system_single"]
    return prompt["classification_system"]


def _pair_system_prompt(prompt: dict[str, Path]) -> Path:
    if "classification_system_pair" in prompt:
        return prompt["classification_system_pair"]
    if "classification_system" in prompt:
        return prompt["classification_system"]
    return _single_system_prompt(prompt)


def _single_rationale_system_prompt(prompt: dict[str, Path]) -> Path:
    if "rationale_single_system" in prompt:
        return prompt["rationale_single_system"]
    if "rationale_system" in prompt:
        return prompt["rationale_system"]
    return _single_system_prompt(prompt)


def _pair_rationale_system_prompt(prompt: dict[str, Path]) -> Path:
    if "rationale_pair_system" in prompt:
        return prompt["rationale_pair_system"]
    if "rationale_system" in prompt:
        return prompt["rationale_system"]
    return _pair_system_prompt(prompt)


def _save_predictions(
    path: Path,
    rows: list[dict[str, str]],
    y_true: np.ndarray,
    scores: np.ndarray,
    class_ids: tuple[int, ...],
) -> None:
    probabilities = softmax(scores)
    predictions = np.asarray(class_ids, dtype=int)[np.argmax(probabilities, axis=1)]
    fields = [
        "sample_id",
        "true_label_id",
        "true_label_name",
        "predicted_label_id",
        "predicted_label_name",
        *[f"probability_{class_id}" for class_id in class_ids],
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, row in enumerate(rows):
            predicted = int(predictions[index])
            record: dict[str, Any] = {
                "sample_id": row["sample_id"],
                "true_label_id": int(y_true[index]),
                "true_label_name": ID_TO_LABEL[int(y_true[index])],
                "predicted_label_id": predicted,
                "predicted_label_name": ID_TO_LABEL[predicted],
            }
            record.update(
                {
                    f"probability_{class_id}": float(probabilities[index, class_id - 1])
                    for class_id in class_ids
                }
            )
            writer.writerow(record)


def _extract_best_epoch(trainer: Any) -> float | None:
    best_epoch: float | None = None
    if trainer.state.best_model_checkpoint:
        checkpoint_name = Path(trainer.state.best_model_checkpoint).name
        try:
            best_step = int(checkpoint_name.rsplit("-", 1)[1])
        except (IndexError, ValueError):
            best_step = -1
        for history_item in trainer.state.log_history:
            if history_item.get("step") == best_step and "epoch" in history_item:
                best_epoch = float(history_item["epoch"])
                break
    return best_epoch


def _run_and_record(
    *,
    config: dict[str, Any],
    rows_by_split: dict[str, list[dict[str, str]]],
    output_dir: Path,
    model: Any,
    tokenizer: Any,
    token_ids: list[int],
    class_ids: tuple[int, ...],
    train_dataset: Any,
    val_dataset: Any,
    test_dataset: Any,
    collator: Any,
    method_name: str,
    seed: int,
    run_id: str,
    distillation_weight: float | None = None,
) -> Path:
    from transformers import EarlyStoppingCallback, Trainer

    training_args = build_training_arguments(config, output_dir / "checkpoints")

    trainer_cls = Trainer
    if distillation_weight is not None:

        class RationaleTrainer(Trainer):
            def compute_loss(
                self,
                model: Any,
                inputs: dict[str, torch.Tensor],
                return_outputs: bool = False,
                num_items_in_batch: torch.Tensor | None = None,
            ) -> Any:
                rationale_inputs = {
                    key.removeprefix("rationale_"): inputs.pop(key)
                    for key in list(inputs)
                    if key.startswith("rationale_")
                }
                classification_outputs = model(**inputs)
                loss = classification_outputs.loss
                if rationale_inputs:
                    rationale_outputs = model(**rationale_inputs)
                    loss = loss + distillation_weight * rationale_outputs.loss
                return (loss, classification_outputs) if return_outputs else loss

        trainer_cls = RationaleTrainer

    trainer = trainer_cls(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collator,
        compute_metrics=_compute_metrics(token_ids, class_ids),
        preprocess_logits_for_metrics=make_preprocess_logits(token_ids),
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=int(config["training"]["early_stopping_patience"])
            )
        ],
        processing_class=tokenizer,
    )
    started = time.monotonic()
    train_result = trainer.train()
    train_seconds = time.monotonic() - started

    adapter_dir = output_dir / "best_adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    prediction = trainer.predict(test_dataset, metric_key_prefix="test")
    y_true = label_rows_to_ids(prediction.label_ids, token_ids, class_ids)
    scores = np.asarray(prediction.predictions)
    metrics = classification_metrics(y_true, scores, class_ids)
    _save_predictions(
        output_dir / "predictions.csv",
        rows_by_split["test"],
        y_true,
        scores,
        class_ids,
    )
    predicted_ids = np.asarray(class_ids, dtype=int)[np.argmax(scores, axis=1)]
    matrix = confusion_matrix(y_true, predicted_ids, labels=list(class_ids))
    np.savetxt(output_dir / "confusion_matrix.csv", matrix, fmt="%d", delimiter=",")
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    record = {
        "run_id": run_id,
        "experiment": config["name"],
        "modality": "language",
        "method": method_name,
        "seed": seed,
        "best_epoch": _extract_best_epoch(trainer),
        "metrics": metrics,
        "train_seconds": train_seconds,
        "trainer_train_metrics": train_result.metrics,
        "peak_gpu_memory_gib": torch.cuda.max_memory_allocated() / (1024**3),
        "output_dir": str(output_dir),
    }
    append_result(
        record,
        Path(config["results"]["jsonl"]),
        Path(config["results"]["text"]),
        Path(config["results"]["csv"]),
    )
    return output_dir


def run_pair_distillation(config: dict[str, Any]) -> Path:
    (
        config,
        seed,
        run_id,
        rows_by_split,
        output_dir,
        prompt,
        model,
        tokenizer,
        token_ids,
        class_ids,
        pairs,
    ) = _prepare_language_run(
        config,
        "rationale_distill",
        ("manifest", "pairs", "teacher"),
    )
    teachers = read_teacher_records(Path(config["data"]["teacher"]))
    max_length = int(config["training"]["max_length"])
    train_dataset = PairedRationaleDataset(
        pairs,
        rows_by_split["train"],
        teachers,
        tokenizer,
        _pair_system_prompt(prompt),
        prompt["pair_user"],
        _pair_rationale_system_prompt(prompt),
        prompt["rationale_pair_user"],
        max_length,
    )
    val_dataset = SingleCaseDataset(
        rows_by_split["val"],
        tokenizer,
        _single_system_prompt(prompt),
        prompt["single_user"],
        max_length,
    )
    test_dataset = SingleCaseDataset(
        rows_by_split["test"],
        tokenizer,
        _single_system_prompt(prompt),
        prompt["single_user"],
        max_length,
    )
    collator = PairedRationaleCollator(tokenizer.pad_token_id)
    result = _run_and_record(
        config=config,
        rows_by_split=rows_by_split,
        output_dir=output_dir,
        model=model,
        tokenizer=tokenizer,
        token_ids=token_ids,
        class_ids=class_ids,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        collator=collator,
        method_name=f"bert_pair_rationale_distill_{_method_suffix(class_ids)}",
        seed=seed,
        run_id=run_id,
        distillation_weight=float(config["distillation"]["rationale_weight"]),
    )
    return result


def run_pair_finetuning(config: dict[str, Any]) -> Path:
    (
        config,
        seed,
        run_id,
        rows_by_split,
        output_dir,
        prompt,
        model,
        tokenizer,
        token_ids,
        class_ids,
        pairs,
    ) = _prepare_language_run(
        config,
        "finetune",
        ("manifest", "pairs"),
    )
    max_length = int(config["training"]["max_length"])
    train_dataset = PairedClassificationDataset(
        pairs,
        rows_by_split["train"],
        tokenizer,
        _pair_system_prompt(prompt),
        prompt["pair_user"],
        max_length,
    )
    val_dataset = SingleCaseDataset(
        rows_by_split["val"],
        tokenizer,
        _single_system_prompt(prompt),
        prompt["single_user"],
        max_length,
    )
    test_dataset = SingleCaseDataset(
        rows_by_split["test"],
        tokenizer,
        _single_system_prompt(prompt),
        prompt["single_user"],
        max_length,
    )
    collator = PairedRationaleCollator(tokenizer.pad_token_id)
    return _run_and_record(
        config=config,
        rows_by_split=rows_by_split,
        output_dir=output_dir,
        model=model,
        tokenizer=tokenizer,
        token_ids=token_ids,
        class_ids=class_ids,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        collator=collator,
        method_name=f"bert_pair_finetune_{_method_suffix(class_ids)}",
        seed=seed,
        run_id=run_id,
    )


def run_single_finetuning(config: dict[str, Any]) -> Path:
    (
        config,
        seed,
        run_id,
        rows_by_split,
        output_dir,
        prompt,
        model,
        tokenizer,
        token_ids,
        class_ids,
        _pairs,
    ) = _prepare_language_run(
        config,
        "finetune",
        ("manifest",),
    )
    max_length = int(config["training"]["max_length"])
    train_dataset = SingleCaseDataset(
        rows_by_split["train"],
        tokenizer,
        _single_system_prompt(prompt),
        prompt["single_user"],
        max_length,
    )
    val_dataset = SingleCaseDataset(
        rows_by_split["val"],
        tokenizer,
        _single_system_prompt(prompt),
        prompt["single_user"],
        max_length,
    )
    test_dataset = SingleCaseDataset(
        rows_by_split["test"],
        tokenizer,
        _single_system_prompt(prompt),
        prompt["single_user"],
        max_length,
    )
    collator = PairedRationaleCollator(tokenizer.pad_token_id)
    return _run_and_record(
        config=config,
        rows_by_split=rows_by_split,
        output_dir=output_dir,
        model=model,
        tokenizer=tokenizer,
        token_ids=token_ids,
        class_ids=class_ids,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        collator=collator,
        method_name=f"bert_single_finetune_{_method_suffix(class_ids)}",
        seed=seed,
        run_id=run_id,
    )


def run_single_distillation(config: dict[str, Any]) -> Path:
    (
        config,
        seed,
        run_id,
        rows_by_split,
        output_dir,
        prompt,
        model,
        tokenizer,
        token_ids,
        class_ids,
        _pairs,
    ) = _prepare_language_run(
        config,
        "rationale_distill",
        ("manifest", "teacher"),
    )
    teachers = read_teacher_records(Path(config["data"]["teacher"]))
    max_length = int(config["training"]["max_length"])
    train_dataset = SingleRationaleDataset(
        rows_by_split["train"],
        teachers,
        tokenizer,
        _single_system_prompt(prompt),
        prompt["single_user"],
        _single_rationale_system_prompt(prompt),
        prompt["rationale_single_user"],
        max_length,
    )
    val_dataset = SingleCaseDataset(
        rows_by_split["val"],
        tokenizer,
        _single_system_prompt(prompt),
        prompt["single_user"],
        max_length,
    )
    test_dataset = SingleCaseDataset(
        rows_by_split["test"],
        tokenizer,
        _single_system_prompt(prompt),
        prompt["single_user"],
        max_length,
    )
    collator = PairedRationaleCollator(tokenizer.pad_token_id)
    return _run_and_record(
        config=config,
        rows_by_split=rows_by_split,
        output_dir=output_dir,
        model=model,
        tokenizer=tokenizer,
        token_ids=token_ids,
        class_ids=class_ids,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        collator=collator,
        method_name=f"bert_single_rationale_distill_{_method_suffix(class_ids)}",
        seed=seed,
        run_id=run_id,
        distillation_weight=float(config["distillation"]["rationale_weight"]),
    )


def run_pair_plus_single_finetuning(config: dict[str, Any]) -> Path:
    (
        config,
        seed,
        run_id,
        rows_by_split,
        output_dir,
        prompt,
        model,
        tokenizer,
        token_ids,
        class_ids,
        pairs,
    ) = _prepare_language_run(
        config,
        "finetune",
        ("manifest", "pairs"),
    )
    max_length = int(config["training"]["max_length"])
    train_dataset = ConcatDataset(
        [
            SingleCaseDataset(
                rows_by_split["train"],
                tokenizer,
                _single_system_prompt(prompt),
                prompt["single_user"],
                max_length,
            ),
            PairedClassificationDataset(
                pairs,
                rows_by_split["train"],
                tokenizer,
                _pair_system_prompt(prompt),
                prompt["pair_user"],
                max_length,
            ),
        ]
    )
    val_dataset = SingleCaseDataset(
        rows_by_split["val"],
        tokenizer,
        _single_system_prompt(prompt),
        prompt["single_user"],
        max_length,
    )
    test_dataset = SingleCaseDataset(
        rows_by_split["test"],
        tokenizer,
        _single_system_prompt(prompt),
        prompt["single_user"],
        max_length,
    )
    collator = PairedRationaleCollator(tokenizer.pad_token_id)
    return _run_and_record(
        config=config,
        rows_by_split=rows_by_split,
        output_dir=output_dir,
        model=model,
        tokenizer=tokenizer,
        token_ids=token_ids,
        class_ids=class_ids,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        collator=collator,
        method_name=f"bert_pair_plus_single_finetune_{_method_suffix(class_ids)}",
        seed=seed,
        run_id=run_id,
    )
    return result


def run_pair_plus_single_distillation(config: dict[str, Any]) -> Path:
    (
        config,
        seed,
        run_id,
        rows_by_split,
        output_dir,
        prompt,
        model,
        tokenizer,
        token_ids,
        class_ids,
        pairs,
    ) = _prepare_language_run(
        config,
        "rationale_distill",
        ("manifest", "pairs", "teacher"),
    )
    teachers = read_teacher_records(Path(config["data"]["teacher"]))
    max_length = int(config["training"]["max_length"])
    train_dataset = ConcatDataset(
        [
            SingleRationaleDataset(
                rows_by_split["train"],
                teachers,
                tokenizer,
                _single_system_prompt(prompt),
                prompt["single_user"],
                _single_rationale_system_prompt(prompt),
                prompt["rationale_single_user"],
                max_length,
            ),
            PairedRationaleDataset(
                pairs,
                rows_by_split["train"],
                teachers,
                tokenizer,
                _pair_system_prompt(prompt),
                prompt["pair_user"],
                _pair_rationale_system_prompt(prompt),
                prompt["rationale_pair_user"],
                max_length,
            ),
        ]
    )
    val_dataset = SingleCaseDataset(
        rows_by_split["val"],
        tokenizer,
        _single_system_prompt(prompt),
        prompt["single_user"],
        max_length,
    )
    test_dataset = SingleCaseDataset(
        rows_by_split["test"],
        tokenizer,
        _single_system_prompt(prompt),
        prompt["single_user"],
        max_length,
    )
    collator = PairedRationaleCollator(tokenizer.pad_token_id)
    result = _run_and_record(
        config=config,
        rows_by_split=rows_by_split,
        output_dir=output_dir,
        model=model,
        tokenizer=tokenizer,
        token_ids=token_ids,
        class_ids=class_ids,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        collator=collator,
        method_name=f"bert_pair_plus_single_rationale_distill_{_method_suffix(class_ids)}",
        seed=seed,
        run_id=run_id,
        distillation_weight=float(config["distillation"]["rationale_weight"]),
    )
    return result
