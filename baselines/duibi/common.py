from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import Dataset


PORTFOLIO_ROOT = Path(__file__).resolve().parents[2]
ROOT = PORTFOLIO_ROOT
DATA_PATH = ROOT / "data" / "splits_4class.csv"
DEFAULT_OUTPUT_ROOT = PORTFOLIO_ROOT / "outputs" / "baselines"
CLASS_ITEMS = (
    (1, "1咽部良性肿瘤"),
    (2, "2咽部恶性肿瘤"),
    (3, "3喉良性肿瘤"),
    (4, "4喉恶性肿瘤"),
)
CLASS_IDS = tuple(item[0] for item in CLASS_ITEMS)
LABEL_ID_TO_NAME = {label_id: label_name for label_id, label_name in CLASS_ITEMS}
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)


@dataclass(frozen=True)
class SampleRecord:
    sample_id: str
    source_index: str
    label_id: int
    label_name: str
    location: str
    image_path: Path
    image_description: str
    split: str


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_rows(csv_path: Path = DATA_PATH, split: str | None = None) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if split is not None:
        rows = [row for row in rows if row["split"].strip().lower() == split.strip().lower()]
    return rows


def resolve_image_path(image_path: str, image_root: Path = ROOT) -> Path:
    path = Path(image_path)
    if not path.is_absolute():
        path = (image_root / path).resolve()
    return path


def split_rows(rows: Iterable[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    result = {"train": [], "val": [], "test": []}
    for row in rows:
        split = row["split"].strip().lower()
        if split not in result:
            continue
        result[split].append(row)
    return result


def build_prompt_text(row: dict[str, str], include_image_description: bool) -> str:
    lines = [
        "你是一个医学分类器。请根据下列信息判断四分类疾病类别，只输出1-4中的一个数字。",
        f"位置描述：{row['location'].strip()}",
    ]
    if include_image_description:
        lines.append(f"图像描述：{row['image_description'].strip()}")
    lines.append("答案：")
    return "\n".join(lines)


def build_text_records(
    rows: list[dict[str, str]],
    image_root: Path = ROOT,
    include_image_description: bool = True,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in rows:
        label_id = int(row["label_id"])
        records.append(
            {
                "sample_id": row["sample_id"].strip(),
                "source_index": row.get("source_index", "").strip(),
                "label_id": label_id,
                "label_name": row["label_name"].strip(),
                "location": row["location"].strip(),
                "image_path": str(resolve_image_path(row["image_path"], image_root)),
                "image_description": row["image_description"].strip(),
                "split": row["split"].strip(),
                "text": build_prompt_text(row, include_image_description=include_image_description),
            }
        )
    return records


def build_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    class_ids: tuple[int, ...] = CLASS_IDS,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }
    for average in ("macro", "weighted"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=list(class_ids),
            average=average,
            zero_division=0,
        )
        metrics[f"{average}_precision"] = float(precision)
        metrics[f"{average}_recall"] = float(recall)
        metrics[f"{average}_f1"] = float(f1)
    per_class_precision, per_class_recall, per_class_f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(class_ids),
        average=None,
        zero_division=0,
    )
    metrics["per_class"] = {
        str(class_id): {
            "label": LABEL_ID_TO_NAME[class_id],
            "precision": float(per_class_precision[index]),
            "recall": float(per_class_recall[index]),
            "f1": float(per_class_f1[index]),
            "support": int(support[index]),
        }
        for index, class_id in enumerate(class_ids)
    }
    metrics["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=list(class_ids)).tolist()
    if y_prob is not None:
        try:
            metrics["macro_auc_ovr"] = float(
                roc_auc_score(
                    y_true,
                    y_prob,
                    labels=list(class_ids),
                    multi_class="ovr",
                    average="macro",
                )
            )
        except ValueError:
            metrics["macro_auc_ovr"] = None
    return metrics


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_prediction_rows(
    records: list[dict[str, Any]],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_ids: tuple[int, ...] = CLASS_IDS,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        predicted_label_id = int(y_pred[index])
        true_label_id = int(y_true[index])
        row = {
            "sample_id": record["sample_id"],
            "source_index": record.get("source_index", ""),
            "true_label_id": true_label_id,
            "true_label_name": LABEL_ID_TO_NAME[true_label_id],
            "predicted_label_id": predicted_label_id,
            "predicted_label_name": LABEL_ID_TO_NAME[predicted_label_id],
            "location": record.get("location", ""),
            "image_path": record.get("image_path", ""),
            "image_description": record.get("image_description", ""),
            "split": record.get("split", ""),
        }
        for offset, class_id in enumerate(class_ids):
            row[f"probability_{class_id}"] = float(y_prob[index, offset])
        rows.append(row)
    return rows


class TextClassificationDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.records[index]


class ImageTextClassificationDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.records[index]


def _to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    return (tensor - IMAGENET_MEAN) / IMAGENET_STD


def _resize_short_side(image: Image.Image, target: int) -> Image.Image:
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError("Invalid image size")
    scale = target / min(width, height)
    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return image.resize(new_size, Image.BICUBIC)


def _center_crop(image: Image.Image, size: int) -> Image.Image:
    width, height = image.size
    left = max(0, (width - size) // 2)
    top = max(0, (height - size) // 2)
    right = left + size
    bottom = top + size
    return image.crop((left, top, right, bottom))


def _random_resized_crop(image: Image.Image, size: int, scale: tuple[float, float] = (0.8, 1.0)) -> Image.Image:
    width, height = image.size
    area = width * height
    log_ratio = (math.log(3.0 / 4.0), math.log(4.0 / 3.0))
    for _ in range(10):
        target_area = random.uniform(*scale) * area
        aspect_ratio = math.exp(random.uniform(*log_ratio))
        crop_w = int(round(math.sqrt(target_area * aspect_ratio)))
        crop_h = int(round(math.sqrt(target_area / aspect_ratio)))
        if 0 < crop_w <= width and 0 < crop_h <= height:
            left = random.randint(0, width - crop_w)
            top = random.randint(0, height - crop_h)
            image = image.crop((left, top, left + crop_w, top + crop_h))
            return image.resize((size, size), Image.BICUBIC)
    resized = _resize_short_side(image, size)
    return _center_crop(resized, size)


def build_image_transform(train: bool, image_size: int = 224):
    def transform(image: Image.Image) -> torch.Tensor:
        if train:
            image = _random_resized_crop(image, image_size)
            if random.random() < 0.5:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
        else:
            image = _resize_short_side(image, 256)
            image = _center_crop(image, image_size)
        return _to_tensor(image)

    return transform


class TextCollator:
    def __init__(self, tokenizer: Any, max_length: int) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        texts = [item["text"] for item in batch]
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        labels = torch.tensor([int(item["label_id"]) - 1 for item in batch], dtype=torch.long)
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": labels,
            "records": batch,
        }


class ImageTextCollator:
    def __init__(self, tokenizer: Any, max_length: int, image_size: int, train: bool) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.image_size = image_size
        self.transform = build_image_transform(train=train, image_size=image_size)

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        texts = [item["text"] for item in batch]
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        pixel_values = []
        for item in batch:
            image_path = Path(item["image_path"])
            with Image.open(image_path) as image:
                pixel_values.append(self.transform(image.convert("RGB")))
        labels = torch.tensor([int(item["label_id"]) - 1 for item in batch], dtype=torch.long)
        return {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "pixel_values": torch.stack(pixel_values, dim=0),
            "labels": labels,
            "records": batch,
        }
