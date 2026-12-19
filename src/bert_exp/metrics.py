from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

from .data import ACTIVE_CLASS_IDS, ID_TO_LABEL


def softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def classification_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    class_ids: tuple[int, ...] = ACTIVE_CLASS_IDS,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 2 or scores.shape[1] != len(class_ids):
        raise ValueError(f"Expected [N, {len(class_ids)}] class scores, got {scores.shape}")
    probabilities = softmax(scores)
    predictions = np.asarray(class_ids, dtype=int)[np.argmax(probabilities, axis=1)]
    result: dict[str, Any] = {"accuracy": float(accuracy_score(y_true, predictions))}
    for average in ("macro", "weighted"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true,
            predictions,
            labels=list(class_ids),
            average=average,
            zero_division=0,
        )
        result[f"{average}_precision"] = float(precision)
        result[f"{average}_recall"] = float(recall)
        result[f"{average}_f1"] = float(f1)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, predictions, labels=list(class_ids), average=None, zero_division=0
    )
    result["per_class"] = {
        str(class_id): {
            "label": ID_TO_LABEL[class_id],
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
        for index, class_id in enumerate(class_ids)
    }
    try:
        result["macro_auc_ovr"] = float(
            roc_auc_score(
                y_true,
                probabilities,
                labels=list(class_ids),
                multi_class="ovr",
                average="macro",
            )
        )
    except ValueError:
        result["macro_auc_ovr"] = None
    return result
