from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .data import ACTIVE_CLASS_IDS, ID_TO_LABEL


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def _render(path: Path, **values: str) -> str:
    return _read(path).format(**values)


def _chat_text(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def class_token_ids(tokenizer: Any, class_ids: tuple[int, ...] = ACTIVE_CLASS_IDS) -> list[int]:
    token_ids: list[int] = []
    for class_id in class_ids:
        encoded = tokenizer.encode(str(class_id), add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(f"Class {class_id} must encode to one token, got {encoded}")
        token_ids.append(int(encoded[0]))
    return token_ids


class TextEncodingMixin:
    tokenizer: Any
    max_length: int

    def _encode(
        self,
        messages: list[dict[str, str]],
        target: str,
        add_eos: bool = False,
    ) -> dict[str, torch.Tensor]:
        prompt = _chat_text(self.tokenizer, messages)
        encoded = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        input_ids = encoded["input_ids"].squeeze(0)
        attention_mask = encoded["attention_mask"].squeeze(0)
        target_ids = self.tokenizer.encode(target, add_special_tokens=False)
        if add_eos and self.tokenizer.eos_token_id is not None:
            target_ids.append(self.tokenizer.eos_token_id)
        if not target_ids:
            raise ValueError("Target cannot be empty")
        target_tensor = torch.tensor(target_ids, dtype=input_ids.dtype)
        if input_ids.numel() + target_tensor.numel() > self.max_length:
            raise ValueError(
                f"Prompt ({input_ids.numel()}) and target ({target_tensor.numel()}) "
                f"exceed max_length={self.max_length}"
            )
        return {
            "input_ids": torch.cat([input_ids, target_tensor]),
            "attention_mask": torch.cat(
                [attention_mask, torch.ones_like(target_tensor, dtype=attention_mask.dtype)]
            ),
            "labels": torch.cat([torch.full_like(input_ids, -100), target_tensor]),
        }


class SingleCaseDataset(TextEncodingMixin, Dataset):
    def __init__(
        self,
        rows: list[dict[str, str]],
        tokenizer: Any,
        system_prompt: Path,
        user_prompt: Path,
        max_length: int,
    ) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.system_prompt = _read(system_prompt)
        self.user_prompt = user_prompt
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        user = _render(
            self.user_prompt,
            location=row["location"],
            image_description=row["image_description"],
        )
        return self._encode(
            [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user},
            ],
            row["label_id"],
        )


class SingleRationaleDataset(TextEncodingMixin, Dataset):
    def __init__(
        self,
        rows: list[dict[str, str]],
        teacher_records: dict[str, dict[str, Any]],
        tokenizer: Any,
        classification_system_prompt: Path,
        user_prompt: Path,
        rationale_system_prompt: Path,
        rationale_user_prompt: Path,
        max_length: int,
    ) -> None:
        self.rows = rows
        self.rows_by_id = {row["sample_id"]: row for row in rows}
        self.teacher_records = teacher_records
        self.tokenizer = tokenizer
        self.classification_system = _read(classification_system_prompt)
        self.user_prompt = user_prompt
        self.rationale_system = _read(rationale_system_prompt)
        self.rationale_user_prompt = rationale_user_prompt
        self.max_length = max_length
        missing_teacher = {
            row["sample_id"]
            for row in rows
            if row["sample_id"] not in teacher_records
        }
        if missing_teacher:
            raise ValueError(f"Incomplete single rationale inputs: missing teacher={sorted(missing_teacher)[:5]}")
        for row in rows:
            teacher = teacher_records[row["sample_id"]]
            if str(teacher.get("true_label")) != row["label_id"]:
                raise ValueError(f"Teacher label mismatch for sample {row['sample_id']}")

    def __len__(self) -> int:
        return len(self.rows)

    @staticmethod
    def _teacher_text(label: str, teacher: dict[str, Any]) -> str:
        evidence = "；".join(str(item).strip() for item in teacher["evidence"])
        confusable = teacher.get("confusable_label")
        distinction = str(teacher.get("distinction", "")).strip()
        extra = ""
        if confusable not in {None, ""} and distinction:
            confusable_id = int(confusable)
            extra = (
                f"\n易混淆类别：{confusable_id}（{ID_TO_LABEL[confusable_id][1:]}）"
                f"\n关键区别：{distinction}"
            )
        label_id = int(label)
        return (
            f"判断依据：{str(teacher['rationale']).strip()}\n"
            f"可观察证据：{evidence}{extra}\n"
            f"最终类别：{label_id}（{ID_TO_LABEL[label_id][1:]}）"
        )

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        user = _render(
            self.user_prompt,
            location=row["location"],
            image_description=row["image_description"],
        )
        classification = self._encode(
            [
                {"role": "system", "content": self.classification_system},
                {"role": "user", "content": user},
            ],
            row["label_id"],
        )
        rationale_user = _render(
            self.rationale_user_prompt,
            location=row["location"],
            image_description=row["image_description"],
        )
        teacher = self.teacher_records[row["sample_id"]]
        rationale = self._encode(
            [
                {"role": "system", "content": self.rationale_system},
                {"role": "user", "content": rationale_user},
            ],
            self._teacher_text(row["label_id"], teacher),
            add_eos=True,
        )
        classification.update({f"rationale_{key}": value for key, value in rationale.items()})
        return classification


class PairCaseDataset(TextEncodingMixin, Dataset):
    def __init__(
        self,
        pairs: list[dict[str, str]],
        rows: list[dict[str, str]],
        tokenizer: Any,
        classification_system_prompt: Path,
        pair_user_prompt: Path,
        max_length: int,
    ) -> None:
        self.pairs = pairs
        self.rows_by_id = {row["sample_id"]: row for row in rows}
        self.tokenizer = tokenizer
        self.classification_system = _read(classification_system_prompt)
        self.pair_user_prompt = pair_user_prompt
        self.max_length = max_length
        missing_rows = {
            sample_id
            for pair in pairs
            for sample_id in (pair["sample_a_id"], pair["sample_b_id"])
            if sample_id not in self.rows_by_id
        }
        if missing_rows:
            raise ValueError(f"Incomplete pair inputs: missing rows={sorted(missing_rows)[:5]}")

    def __len__(self) -> int:
        return len(self.pairs)

    def _pair_rows(self, index: int) -> tuple[dict[str, str], dict[str, str], str]:
        pair = self.pairs[index]
        row_a = self.rows_by_id[pair["sample_a_id"]]
        row_b = self.rows_by_id[pair["sample_b_id"]]
        values = {
            "location_a": row_a["location"],
            "image_description_a": row_a["image_description"],
            "location_b": row_b["location"],
            "image_description_b": row_b["image_description"],
        }
        return row_a, row_b, _render(self.pair_user_prompt, **values)

    def _encode_pair(self, row_a: dict[str, str], row_b: dict[str, str], pair_user: str) -> dict[str, torch.Tensor]:
        return self._encode(
            [
                {"role": "system", "content": self.classification_system},
                {"role": "user", "content": pair_user},
            ],
            f"{row_a['label_id']}\n{row_b['label_id']}",
        )

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row_a, row_b, pair_user = self._pair_rows(index)
        return self._encode_pair(row_a, row_b, pair_user)


class PairedClassificationDataset(PairCaseDataset):
    pass


class PairedRationaleDataset(PairCaseDataset):
    def __init__(
        self,
        pairs: list[dict[str, str]],
        rows: list[dict[str, str]],
        teacher_records: dict[str, dict[str, Any]],
        tokenizer: Any,
        classification_system_prompt: Path,
        pair_user_prompt: Path,
        rationale_system_prompt: Path,
        rationale_user_prompt: Path,
        max_length: int,
    ) -> None:
        super().__init__(
            pairs,
            rows,
            tokenizer,
            classification_system_prompt,
            pair_user_prompt,
            max_length,
        )
        self.teacher_records = teacher_records
        self.rationale_system = _read(rationale_system_prompt)
        self.rationale_user_prompt = rationale_user_prompt
        missing_teacher = {
            sample_id
            for pair in pairs
            for sample_id in (pair["sample_a_id"], pair["sample_b_id"])
            if sample_id not in teacher_records
        }
        if missing_teacher:
            raise ValueError(f"Incomplete pair inputs: missing teacher={sorted(missing_teacher)[:5]}")
        for sample_id in {
            value
            for pair in pairs
            for value in (pair["sample_a_id"], pair["sample_b_id"])
        }:
            if str(teacher_records[sample_id].get("true_label")) != self.rows_by_id[sample_id][
                "label_id"
            ]:
                raise ValueError(f"Teacher label mismatch for sample {sample_id}")

    def __len__(self) -> int:
        return super().__len__()

    @staticmethod
    def _teacher_text(label: str, teacher: dict[str, Any]) -> str:
        evidence = "；".join(str(item).strip() for item in teacher["evidence"])
        label_id = int(label)
        return (
            f"判断依据：{str(teacher['rationale']).strip()}\n"
            f"可观察证据：{evidence}\n"
            f"最终类别：{label_id}（{ID_TO_LABEL[label_id][1:]}）"
        )

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row_a, row_b, pair_user = self._pair_rows(index)
        classification = self._encode_pair(row_a, row_b, pair_user)
        values = {
            "location_a": row_a["location"],
            "image_description_a": row_a["image_description"],
            "location_b": row_b["location"],
            "image_description_b": row_b["image_description"],
        }
        rationale_user = _render(self.rationale_user_prompt, **values)
        teacher_a = self.teacher_records[row_a["sample_id"]]
        teacher_b = self.teacher_records[row_b["sample_id"]]
        rationale_target = (
            f"病例A\n{self._teacher_text(row_a['label_id'], teacher_a)}\n\n"
            f"病例B\n{self._teacher_text(row_b['label_id'], teacher_b)}\n\n"
            "关键对比："
            f"病例A的主要证据为{'、'.join(str(x) for x in teacher_a['evidence'])}；"
            f"病例B的主要证据为{'、'.join(str(x) for x in teacher_b['evidence'])}。"
        )
        rationale = self._encode(
            [
                {"role": "system", "content": self.rationale_system},
                {"role": "user", "content": rationale_user},
            ],
            rationale_target,
            add_eos=True,
        )
        classification.update({f"rationale_{key}": value for key, value in rationale.items()})
        return classification


class PairedRationaleCollator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def _collate(self, features: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        return {
            "input_ids": pad_sequence(
                [feature["input_ids"] for feature in features],
                batch_first=True,
                padding_value=self.pad_token_id,
            ),
            "attention_mask": pad_sequence(
                [feature["attention_mask"] for feature in features],
                batch_first=True,
                padding_value=0,
            ),
            "labels": pad_sequence(
                [feature["labels"] for feature in features],
                batch_first=True,
                padding_value=-100,
            ),
        }

    def __call__(self, features: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        base = [
            {key: value for key, value in feature.items() if not key.startswith("rationale_")}
            for feature in features
        ]
        batch = self._collate(base)
        rationale_features = [
            {
                key.removeprefix("rationale_"): value
                for key, value in feature.items()
                if key.startswith("rationale_")
            }
            for feature in features
            if any(key.startswith("rationale_") for key in feature)
        ]
        if rationale_features:
            rationale = [
                {key: value for key, value in feature.items()}
                for feature in rationale_features
            ]
            batch.update(
                {f"rationale_{key}": value for key, value in self._collate(rationale).items()}
            )
        return batch


def extract_single_case_logits(
    logits: torch.Tensor, labels: torch.Tensor, token_ids: list[int]
) -> torch.Tensor:
    supervised = labels.ne(-100)
    if not torch.all(supervised.sum(dim=1) == 1):
        raise ValueError("Evaluation examples must contain one supervised class token")
    target_positions = supervised.to(torch.int64).argmax(dim=1)
    batch_indices = torch.arange(logits.shape[0], device=logits.device)
    next_token_logits = logits[batch_indices, target_positions - 1]
    return next_token_logits.index_select(
        -1, torch.tensor(token_ids, device=logits.device, dtype=torch.long)
    )


def make_preprocess_logits(token_ids: list[int]) -> Callable[[Any, torch.Tensor], torch.Tensor]:
    def preprocess(logits: Any, labels: torch.Tensor) -> torch.Tensor:
        if isinstance(logits, tuple):
            logits = logits[0]
        return extract_single_case_logits(logits, labels, token_ids)

    return preprocess


def label_rows_to_ids(
    label_rows: np.ndarray,
    token_ids: list[int],
    class_ids: tuple[int, ...] = ACTIVE_CLASS_IDS,
) -> np.ndarray:
    mapping = {token_id: class_id for token_id, class_id in zip(token_ids, class_ids)}
    result: list[int] = []
    for row in np.asarray(label_rows):
        values = row[row != -100]
        if len(values) != 1:
            raise ValueError("Evaluation label row must contain one token")
        result.append(mapping[int(values[0])])
    return np.asarray(result, dtype=int)
