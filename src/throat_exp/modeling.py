"""Qwen text/VL encoding, QLoRA loading, and distillation trainer support."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .labels import CLASS_IDS, ID_TO_LABEL
from .metrics import classification_metrics
from .prompting import read_prompt, render_prompt


def _chat_text(processor: Any, messages: list[dict[str, Any]]) -> str:
    try:
        return processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def label_token_ids(tokenizer: Any, class_ids: tuple[int, ...] = CLASS_IDS) -> list[int]:
    token_ids = []
    for class_id in class_ids:
        encoded = tokenizer.encode(str(class_id), add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(f"Class id {class_id} is not a single token: {encoded}")
        token_ids.append(encoded[0])
    if len(set(token_ids)) != len(token_ids):
        raise ValueError(f"Class token IDs are not unique: {token_ids}")
    return token_ids


class ClassificationDataset(Dataset):
    def __init__(
        self,
        rows: list[dict[str, str]],
        modality: str,
        tokenizer: Any,
        processor: Any | None,
        prompts: dict[str, str],
        max_length: int,
        min_pixels: int,
        max_pixels: int,
        teacher_records: dict[str, dict[str, Any]] | None = None,
        class_ids: tuple[int, ...] = CLASS_IDS,
    ) -> None:
        self.rows = rows
        self.modality = modality
        self.class_ids = tuple(int(class_id) for class_id in class_ids)
        self.tokenizer = tokenizer
        self.processor = processor
        self.system_prompt = read_prompt(prompts["system"])
        self.user_prompt_path = prompts[f"{modality}_user"]
        self.max_length = max_length
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.teacher_records = teacher_records
        self.class_token_ids = label_token_ids(tokenizer, self.class_ids)

    def __len__(self) -> int:
        return len(self.rows)

    def _messages(self, row: dict[str, str]) -> list[dict[str, Any]]:
        if self.modality == "language":
            user_text = render_prompt(
                self.user_prompt_path,
                location=row["location"],
                image_description=row["image_description"],
            )
            user_content: Any = user_text
        else:
            user_text = render_prompt(self.user_prompt_path, location=row["location"])
            user_content = [
                {
                    "type": "image",
                    "image": row["image_path"],
                    "min_pixels": self.min_pixels,
                    "max_pixels": self.max_pixels,
                },
                {"type": "text", "text": user_text},
            ]
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
        ]

    def _encode_text(self, messages: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        prompt_text = _chat_text(self.tokenizer, messages)
        encoded = self.tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt")
        return {key: value.squeeze(0) for key, value in encoded.items()}

    def _encode_multimodal(self, messages: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        if self.processor is None:
            raise RuntimeError("Multimodal encoding requires AutoProcessor")
        try:
            from qwen_vl_utils import process_vision_info
        except ImportError as exc:
            raise RuntimeError("Install qwen-vl-utils for multimodal experiments") from exc
        prompt_text = _chat_text(self.processor, messages)
        image_inputs, video_inputs = process_vision_info(messages)
        encoded = self.processor(
            text=[prompt_text],
            images=image_inputs,
            videos=video_inputs,
            padding=False,
            return_tensors="pt",
        )
        result: dict[str, torch.Tensor] = {}
        for key, value in encoded.items():
            if key in {"input_ids", "attention_mask"}:
                result[key] = value.squeeze(0)
            else:
                result[key] = value
        return result

    def _encode_messages(self, messages: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        if self.modality == "language":
            return self._encode_text(messages)
        return self._encode_multimodal(messages)

    def _append_target(
        self,
        encoded: dict[str, torch.Tensor],
        target_text: str,
        add_eos: bool = False,
    ) -> dict[str, torch.Tensor]:
        input_ids = encoded["input_ids"]
        target_ids = self.tokenizer.encode(target_text, add_special_tokens=False)
        if add_eos and self.tokenizer.eos_token_id is not None:
            target_ids.append(self.tokenizer.eos_token_id)
        if not target_ids:
            raise ValueError("Training target cannot be empty")
        target_tensor = torch.tensor(target_ids, dtype=input_ids.dtype)
        if input_ids.numel() + target_tensor.numel() > self.max_length:
            raise ValueError(
                f"Encoded sample has {input_ids.numel()} prompt tokens and "
                f"{target_tensor.numel()} target tokens, exceeding max_length={self.max_length}"
            )
        encoded["input_ids"] = torch.cat([input_ids, target_tensor])
        attention_mask = encoded.get("attention_mask", torch.ones_like(input_ids))
        encoded["attention_mask"] = torch.cat(
            [attention_mask, torch.ones(target_tensor.numel(), dtype=attention_mask.dtype)]
        )
        encoded["labels"] = torch.cat([torch.full_like(input_ids, -100), target_tensor])
        return encoded

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        messages = self._messages(row)
        encoded = self._encode_messages(messages)
        label_id = int(row["label_id"])
        encoded = self._append_target(encoded, str(label_id))

        if self.teacher_records is not None:
            teacher = self.teacher_records.get(row["sample_id"])
            if teacher is None:
                raise KeyError(f"Missing teacher record for training sample {row['sample_id']}")
            encoded["teacher_probs"] = torch.tensor(
                [float(teacher["probabilities"][str(class_id)]) for class_id in self.class_ids],
                dtype=torch.float32,
            )
        return encoded


class RationaleDistillationDataset(ClassificationDataset):
    def __init__(
        self,
        *args: Any,
        rationale_prompts: dict[str, str],
        teacher_records: dict[str, dict[str, Any]],
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, teacher_records=None, **kwargs)
        self.rationale_system_prompt = read_prompt(rationale_prompts["system"])
        self.rationale_user_prompt_path = rationale_prompts[f"{self.modality}_user"]
        self.rationale_teacher_records = teacher_records

    def _rationale_messages(
        self,
        row: dict[str, str],
    ) -> list[dict[str, Any]]:
        values = {
            "location": row["location"],
            "image_description": row["image_description"],
        }
        user_text = render_prompt(self.rationale_user_prompt_path, **values)
        if self.modality == "language":
            user_content: Any = user_text
        else:
            user_content = [
                {
                    "type": "image",
                    "image": row["image_path"],
                    "min_pixels": self.min_pixels,
                    "max_pixels": self.max_pixels,
                },
                {"type": "text", "text": user_text},
            ]
        return [
            {"role": "system", "content": self.rationale_system_prompt},
            {"role": "user", "content": user_content},
        ]

    def _rationale_target(self, row: dict[str, str], teacher: dict[str, Any]) -> str:
        evidence = "；".join(str(item).strip() for item in teacher["evidence"])
        confusable = str(teacher.get("confusable_label", "")).strip()
        label_id = int(row["label_id"])
        extra = ""
        if confusable:
            confusable_id = int(confusable)
            distinction = str(teacher.get("distinction", "")).strip()
            extra = (
                f"\n易混淆类别：{confusable_id}（{ID_TO_LABEL[confusable_id][1:]}）"
                f"\n关键区别：{distinction}"
            )
        return (
            f"判断依据：{str(teacher['rationale']).strip()}\n"
            f"可观察证据：{evidence}{extra}\n"
            f"最终类别：{label_id}（{ID_TO_LABEL[label_id][1:]}）"
        )

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        classification = super().__getitem__(index)
        teacher = self.rationale_teacher_records.get(row["sample_id"])
        if teacher is None:
            raise KeyError(f"Missing rationale teacher record for sample {row['sample_id']}")
        rationale = self._encode_messages(self._rationale_messages(row))
        rationale = self._append_target(
            rationale,
            self._rationale_target(row, teacher),
            add_eos=True,
        )
        classification.update({f"rationale_{key}": value for key, value in rationale.items()})
        return classification


class PromptTuningDataset(ClassificationDataset):
    def __init__(
        self,
        *args: Any,
        prompt_template: str,
        num_virtual_tokens: int,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, teacher_records=None, **kwargs)
        self.prompt_template = prompt_template
        self.num_virtual_tokens = int(num_virtual_tokens)
        if self.num_virtual_tokens <= 0:
            raise ValueError("num_virtual_tokens must be positive")
        self.placeholder_token_id = int(self.tokenizer.pad_token_id)
        self.placeholder_token = self.tokenizer.convert_ids_to_tokens(self.placeholder_token_id)
        encoded_placeholder = self.tokenizer.encode(
            self.placeholder_token,
            add_special_tokens=False,
        )
        if encoded_placeholder != [self.placeholder_token_id]:
            raise ValueError(
                "Prompt placeholder must encode to exactly one token: "
                f"{self.placeholder_token!r} -> {encoded_placeholder}"
            )

    def _messages(self, row: dict[str, str]) -> list[dict[str, Any]]:
        soft_prompt = self.placeholder_token * self.num_virtual_tokens
        image_description = (
            row["image_description"]
            if self.modality == "language"
            else "见随消息提供的喉镜图片。"
        )
        user_text = render_prompt(
            self.prompt_template,
            soft_prompt=soft_prompt,
            location=row["location"],
            image_description=image_description,
        )
        if self.modality == "language":
            user_content: Any = user_text
        else:
            user_content = [
                {
                    "type": "image",
                    "image": row["image_path"],
                    "min_pixels": self.min_pixels,
                    "max_pixels": self.max_pixels,
                },
                {"type": "text", "text": user_text},
            ]
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
        ]

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        encoded = self._encode_messages(self._messages(row))
        soft_prompt_mask = encoded["input_ids"].eq(self.placeholder_token_id)
        if int(soft_prompt_mask.sum()) != self.num_virtual_tokens:
            raise ValueError(
                f"Sample {row['sample_id']} contains {int(soft_prompt_mask.sum())} prompt "
                f"placeholders; expected {self.num_virtual_tokens}"
            )
        original_length = encoded["input_ids"].numel()
        encoded = self._append_target(encoded, row["label_id"])
        encoded["soft_prompt_mask"] = torch.cat(
            [
                soft_prompt_mask,
                torch.zeros(
                    encoded["input_ids"].numel() - original_length,
                    dtype=torch.bool,
                ),
            ]
        )
        return encoded


class ClassificationCollator:
    def __init__(self, pad_token_id: int, modality: str) -> None:
        self.pad_token_id = pad_token_id
        self.modality = modality

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        batch = {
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
        if "teacher_probs" in features[0]:
            batch["teacher_probs"] = torch.stack(
                [feature["teacher_probs"] for feature in features]
            )
        if "soft_prompt_mask" in features[0]:
            batch["soft_prompt_mask"] = pad_sequence(
                [feature["soft_prompt_mask"] for feature in features],
                batch_first=True,
                padding_value=False,
            )
        if self.modality == "multimodal":
            batch["pixel_values"] = torch.cat(
                [feature["pixel_values"] for feature in features], dim=0
            )
            batch["image_grid_thw"] = torch.cat(
                [feature["image_grid_thw"] for feature in features], dim=0
            )
        return batch


class SoftPromptModel(torch.nn.Module):
    accepts_loss_kwargs = False

    def __init__(
        self,
        base_model: Any,
        num_virtual_tokens: int,
        init_text: str,
        tokenizer: Any,
        modality: str,
        upstream_adapter: str,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.config = base_model.config
        self.num_virtual_tokens = int(num_virtual_tokens)
        self.modality = modality
        self.upstream_adapter = upstream_adapter
        for parameter in self.base_model.parameters():
            parameter.requires_grad = False

        embedding_layer = self.base_model.get_input_embeddings()
        hidden_size = int(embedding_layer.weight.shape[1])
        init_ids = tokenizer.encode(init_text, add_special_tokens=False)
        if not init_ids:
            raise ValueError("prompt_tuning.init_text must encode to at least one token")
        repeated_ids = (init_ids * ((self.num_virtual_tokens + len(init_ids) - 1) // len(init_ids)))[
            : self.num_virtual_tokens
        ]
        init_tensor = torch.tensor(repeated_ids, device=embedding_layer.weight.device)
        with torch.no_grad():
            initial_prompt = embedding_layer(init_tensor).detach().float()
        self.soft_prompt = torch.nn.Parameter(initial_prompt)

    def train(self, mode: bool = True) -> "SoftPromptModel":
        super().train(mode)
        self.base_model.eval()
        return self

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs: dict | None = None) -> None:
        kwargs = gradient_checkpointing_kwargs or {}
        self.base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)

    def gradient_checkpointing_disable(self) -> None:
        self.base_model.gradient_checkpointing_disable()

    def _replace_prompt_embeddings(
        self,
        input_ids: torch.Tensor,
        soft_prompt_mask: torch.Tensor,
    ) -> torch.Tensor:
        counts = soft_prompt_mask.sum(dim=1)
        if not torch.all(counts == self.num_virtual_tokens):
            raise ValueError(
                "Each batch example must contain exactly "
                f"{self.num_virtual_tokens} soft prompt positions; got {counts.tolist()}"
            )
        inputs_embeds = self.base_model.get_input_embeddings()(input_ids)
        prompt_indices = soft_prompt_mask.long().cumsum(dim=1).sub(1).clamp_min(0)
        prompt_values = self.soft_prompt.to(inputs_embeds.dtype)[prompt_indices]
        return torch.where(soft_prompt_mask.unsqueeze(-1), prompt_values, inputs_embeds)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        soft_prompt_mask: torch.Tensor | None = None,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        if soft_prompt_mask is None:
            raise ValueError("soft_prompt_mask is required for Prompt Tuning")
        inputs_embeds = self._replace_prompt_embeddings(input_ids, soft_prompt_mask.bool())
        model_kwargs: dict[str, Any] = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "labels": labels,
            **kwargs,
        }
        if self.modality == "multimodal":
            qwen_vl = self.base_model.get_base_model()
            position_ids, rope_deltas = qwen_vl.model.get_rope_index(
                input_ids,
                image_grid_thw,
                None,
                attention_mask=attention_mask,
            )
            qwen_vl.model.rope_deltas = rope_deltas
            model_kwargs.update(
                {
                    "position_ids": position_ids,
                    "pixel_values": pixel_values,
                    "image_grid_thw": image_grid_thw,
                }
            )
        return self.base_model(**model_kwargs)

    def state_dict(self, *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        return {"soft_prompt": self.soft_prompt.detach()}

    def load_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        strict: bool = True,
        assign: bool = False,
    ) -> Any:
        if "soft_prompt" not in state_dict:
            raise KeyError("Prompt Tuning checkpoint is missing soft_prompt")
        with torch.no_grad():
            self.soft_prompt.copy_(state_dict["soft_prompt"].to(self.soft_prompt.device))
        return torch.nn.modules.module._IncompatibleKeys([], [])

    def save_prompt_metadata(self, output_dir: str | Path) -> None:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        metadata = {
            "method": "prompt_tuning",
            "num_virtual_tokens": self.num_virtual_tokens,
            "modality": self.modality,
            "upstream_adapter": self.upstream_adapter,
        }
        (path / "prompt_tuning_config.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


class RationaleDistillationCollator:
    def __init__(self, pad_token_id: int, modality: str) -> None:
        self.base_collator = ClassificationCollator(pad_token_id, modality)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        classification_features = [
            {key: value for key, value in feature.items() if not key.startswith("rationale_")}
            for feature in features
        ]
        rationale_features = [
            {
                key.removeprefix("rationale_"): value
                for key, value in feature.items()
                if key.startswith("rationale_")
            }
            for feature in features
        ]
        batch = self.base_collator(classification_features)
        # Validation and test datasets intentionally contain only the
        # classification fields; rationale supervision is training-only.
        if rationale_features and "input_ids" in rationale_features[0]:
            rationale_batch = self.base_collator(rationale_features)
            batch.update({f"rationale_{key}": value for key, value in rationale_batch.items()})
        return batch


def load_model_and_processors(config: dict[str, Any]) -> tuple[Any, Any, Any | None]:
    try:
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoProcessor,
            AutoTokenizer,
            BitsAndBytesConfig,
            Qwen3VLForConditionalGeneration,
        )
    except ImportError as exc:
        raise RuntimeError("Training dependencies are missing; install requirements.txt") from exc

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the configured 8B QLoRA experiments")
    model_path = str(config["model_path"])
    training = config["training"]
    use_bf16 = bool(training["bf16"] and torch.cuda.is_bf16_supported())
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    quantization_config = None
    if training["load_in_4bit"]:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    common_kwargs = {
        "trust_remote_code": True,
        "torch_dtype": compute_dtype,
        "device_map": "auto",
    }
    if quantization_config is not None:
        common_kwargs["quantization_config"] = quantization_config

    if config["modality"] == "multimodal":
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        tokenizer = processor.tokenizer
        model = Qwen3VLForConditionalGeneration.from_pretrained(model_path, **common_kwargs)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=True)
        processor = None
        model = AutoModelForCausalLM.from_pretrained(model_path, **common_kwargs)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model.config.use_cache = False
    if training["load_in_4bit"] and config["method"] != "prompt_tuning":
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=training["gradient_checkpointing"],
        )
    if config["method"] == "prompt_tuning":
        upstream_adapter = str(config["prompt_tuning"]["upstream_adapter"])
        model = PeftModel.from_pretrained(model, upstream_adapter, is_trainable=False)
        model = SoftPromptModel(
            model,
            num_virtual_tokens=int(config["prompt_tuning"]["num_virtual_tokens"]),
            init_text=str(config["prompt_tuning"]["init_text"]),
            tokenizer=tokenizer,
            modality=config["modality"],
            upstream_adapter=upstream_adapter,
        )
        trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        total = sum(parameter.numel() for parameter in model.parameters())
        print(
            f"Prompt Tuning trainable params: {trainable:,} / {total:,} "
            f"({100 * trainable / total:.6f}%)"
        )
        return model, tokenizer, processor
    lora_config = LoraConfig(
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        r=int(training["lora_rank"]),
        lora_alpha=int(training["lora_alpha"]),
        lora_dropout=float(training["lora_dropout"]),
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, tokenizer, processor


def extract_class_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    class_token_ids: list[int],
) -> torch.Tensor:
    target_mask = labels.ne(-100)
    if not torch.all(target_mask.sum(dim=1) == 1):
        raise ValueError("Each example must contain exactly one supervised class token")
    target_positions = target_mask.to(torch.int64).argmax(dim=1)
    prediction_positions = target_positions - 1
    if torch.any(prediction_positions < 0):
        raise ValueError("Class token cannot be the first token")
    batch_indices = torch.arange(logits.shape[0], device=logits.device)
    next_token_logits = logits[batch_indices, prediction_positions]
    token_index = torch.tensor(class_token_ids, device=logits.device)
    return next_token_logits.index_select(dim=-1, index=token_index)


def make_preprocess_logits(class_token_ids: list[int]) -> Callable[[Any, torch.Tensor], torch.Tensor]:
    def preprocess(logits: Any, labels: torch.Tensor) -> torch.Tensor:
        if isinstance(logits, tuple):
            logits = logits[0]
        return extract_class_logits(logits, labels, class_token_ids)

    return preprocess


def labels_to_class_ids(label_rows: np.ndarray, class_token_ids: list[int]) -> np.ndarray:
    token_to_class = {token_id: index + 1 for index, token_id in enumerate(class_token_ids)}
    class_ids = []
    for row in np.asarray(label_rows):
        supervised = row[row != -100]
        if len(supervised) != 1:
            raise ValueError("Each label row must contain exactly one supervised token")
        class_ids.append(token_to_class[int(supervised[0])])
    return np.asarray(class_ids, dtype=int)


def make_compute_metrics(
    class_token_ids: list[int],
    class_ids: tuple[int, ...],
) -> Callable[[Any], dict[str, Any]]:
    def compute_metrics(eval_prediction: Any) -> dict[str, Any]:
        y_true = labels_to_class_ids(eval_prediction.label_ids, class_token_ids)
        return classification_metrics(
            y_true,
            np.asarray(eval_prediction.predictions),
            class_ids=class_ids,
        )

    return compute_metrics


def build_training_arguments(config: dict[str, Any], output_dir: Path) -> Any:
    from transformers import TrainingArguments

    training = config["training"]
    signature = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in signature else "evaluation_strategy"
    use_bf16 = bool(training["bf16"] and torch.cuda.is_bf16_supported())
    kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": float(training["max_epochs"]),
        "per_device_train_batch_size": int(training["per_device_train_batch_size"]),
        "per_device_eval_batch_size": int(training["per_device_eval_batch_size"]),
        "gradient_accumulation_steps": int(training["gradient_accumulation_steps"]),
        "learning_rate": float(training["learning_rate"]),
        "weight_decay": float(training["weight_decay"]),
        "warmup_ratio": float(training["warmup_ratio"]),
        "lr_scheduler_type": "cosine",
        "save_strategy": "epoch",
        "logging_strategy": "steps",
        "logging_steps": 5,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_macro_f1",
        "greater_is_better": True,
        "save_total_limit": 2,
        "gradient_checkpointing": bool(training["gradient_checkpointing"]),
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "optim": "paged_adamw_8bit" if training["load_in_4bit"] else "adamw_torch",
        "report_to": [],
        "seed": int(training["seed"]),
        "data_seed": int(training["seed"]),
        "remove_unused_columns": False,
        "label_names": ["labels"],
        "dataloader_num_workers": 0,
    }
    kwargs[eval_key] = "epoch"
    return TrainingArguments(**kwargs)


def build_trainer(
    config: dict[str, Any],
    model: Any,
    training_args: Any,
    train_dataset: Dataset,
    val_dataset: Dataset,
    collator: ClassificationCollator,
    tokenizer: Any,
    class_token_ids: list[int],
    class_ids: tuple[int, ...],
) -> Any:
    from transformers import EarlyStoppingCallback, Trainer

    common = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": val_dataset,
        "data_collator": collator,
        "compute_metrics": make_compute_metrics(class_token_ids, class_ids),
        "preprocess_logits_for_metrics": make_preprocess_logits(class_token_ids),
        "callbacks": [
            EarlyStoppingCallback(
                early_stopping_patience=int(config["training"]["early_stopping_patience"])
            )
        ],
    }
    if "processing_class" in inspect.signature(Trainer.__init__).parameters:
        common["processing_class"] = tokenizer
    else:
        common["tokenizer"] = tokenizer

    if config["method"] in {"finetune", "prompt_tuning"}:
        return Trainer(**common)

    if config["method"] == "rationale_distill":
        rationale_weight = float(config["distillation"]["rationale_weight"])

        class RationaleDistillationTrainer(Trainer):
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
                    loss = loss + rationale_weight * rationale_outputs.loss
                return (loss, classification_outputs) if return_outputs else loss

        return RationaleDistillationTrainer(**common)

    if config["method"] != "soft_label_distill":
        raise ValueError(f"Unknown training method: {config['method']}")

    temperature = float(config["distillation"]["temperature"])
    hard_weight = float(config["distillation"]["hard_label_weight"])

    class DistillationTrainer(Trainer):
        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, torch.Tensor],
            return_outputs: bool = False,
            num_items_in_batch: torch.Tensor | None = None,
        ) -> Any:
            teacher_probs = inputs.pop("teacher_probs", None)
            labels = inputs["labels"]
            outputs = model(**inputs)
            loss = outputs.loss
            if teacher_probs is not None:
                student_logits = extract_class_logits(outputs.logits, labels, class_token_ids)
                teacher_probs = teacher_probs.to(student_logits.device, dtype=torch.float32)
                teacher_probs = teacher_probs / teacher_probs.sum(dim=-1, keepdim=True)
                soft_loss = F.kl_div(
                    F.log_softmax(student_logits.float() / temperature, dim=-1),
                    teacher_probs,
                    reduction="batchmean",
                ) * (temperature**2)
                loss = hard_weight * loss + (1.0 - hard_weight) * soft_loss
            return (loss, outputs) if return_outputs else loss

    return DistillationTrainer(**common)
