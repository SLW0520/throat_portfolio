from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from transformers import AutoModel


def _lazy_import_timm():
    try:
        import timm
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "The timm package is required for DenseNet-121 and Swin-Tiny baselines. "
            "Install it with: pip install -r compair/duibi/requirements.txt"
        ) from exc
    return timm


def mean_pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).type_as(hidden_states)
    summed = (hidden_states * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1.0)
    return summed / counts


def _parameter_groups(module: nn.Module, lr: float, weight_decay: float) -> list[dict[str, Any]]:
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, parameter in module.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim == 1 or name.endswith(".bias") or "norm" in name.lower():
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    groups: list[dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "lr": lr, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})
    return groups


class TextClassifier(nn.Module):
    def __init__(
        self,
        model_name: str,
        num_labels: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = int(self.encoder.config.hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        pooled = mean_pool(outputs.last_hidden_state, attention_mask)
        return self.classifier(self.dropout(pooled))

    def optim_groups(self, lr: float, weight_decay: float) -> list[dict[str, Any]]:
        return _parameter_groups(self, lr=lr, weight_decay=weight_decay)


class ImageTextClassifier(nn.Module):
    def __init__(
        self,
        text_model_name: str,
        vision_model_name: str,
        num_labels: int = 4,
        fusion_dim: int = 256,
        dropout: float = 0.1,
        freeze_image_backbone: bool = True,
    ) -> None:
        super().__init__()
        self.text_encoder = AutoModel.from_pretrained(text_model_name)
        self.image_encoder = self._build_vision_backbone(vision_model_name)
        text_hidden_size = int(self.text_encoder.config.hidden_size)
        image_hidden_size = int(getattr(self.image_encoder, "num_features", fusion_dim))
        self.text_proj = nn.Sequential(
            nn.Linear(text_hidden_size, fusion_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.image_proj = nn.Sequential(
            nn.Linear(image_hidden_size, fusion_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim, num_labels),
        )
        if freeze_image_backbone:
            for parameter in self.image_encoder.parameters():
                parameter.requires_grad = False

    @staticmethod
    def _build_vision_backbone(vision_model_name: str) -> nn.Module:
        timm = _lazy_import_timm()
        return timm.create_model(vision_model_name, pretrained=True, num_classes=0, global_pool="avg")

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
    ) -> torch.Tensor:
        text_outputs = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        text_feat = mean_pool(text_outputs.last_hidden_state, attention_mask)
        image_feat = self.image_encoder(pixel_values)
        if isinstance(image_feat, (tuple, list)):
            image_feat = image_feat[0]
        if image_feat.ndim > 2:
            image_feat = torch.flatten(image_feat, 1)
        fused = torch.cat([self.text_proj(text_feat), self.image_proj(image_feat)], dim=-1)
        return self.classifier(fused)

    def optim_groups(self, lr_text: float, lr_head: float, weight_decay: float) -> list[dict[str, Any]]:
        groups: list[dict[str, Any]] = []
        groups.extend(_parameter_groups(self.text_encoder, lr=lr_text, weight_decay=weight_decay))
        if any(parameter.requires_grad for parameter in self.image_encoder.parameters()):
            groups.extend(_parameter_groups(self.image_encoder, lr=lr_text, weight_decay=weight_decay))
        groups.extend(_parameter_groups(self.text_proj, lr=lr_head, weight_decay=weight_decay))
        groups.extend(_parameter_groups(self.image_proj, lr=lr_head, weight_decay=weight_decay))
        groups.extend(_parameter_groups(self.classifier, lr=lr_head, weight_decay=weight_decay))
        return groups
