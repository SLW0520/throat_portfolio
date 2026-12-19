"""Metrics computed from normalized class scores."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

from .labels import CLASS_IDS, ID_TO_LABEL


def softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - np.max(values, axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=-1, keepdims=True)


def classification_metrics(
    y_true: np.ndarray,
    class_scores: np.ndarray,
    class_ids: tuple[int, ...] = CLASS_IDS,
) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=int)
    class_scores = np.asarray(class_scores, dtype=float)
    class_ids = tuple(int(class_id) for class_id in class_ids)
    if class_scores.ndim != 2 or class_scores.shape[1] != len(class_ids):
        raise ValueError(f"Expected scores shaped [N, {len(class_ids)}], got {class_scores.shape}")
    probabilities = softmax(class_scores)
    class_id_array = np.asarray(class_ids, dtype=int)
    predictions = class_id_array[np.argmax(probabilities, axis=1)]
    metrics: dict[str, Any] = {"accuracy": float(accuracy_score(y_true, predictions))}

    for average in ("macro", "weighted"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true,
            predictions,
            labels=list(class_ids),
            average=average,
            zero_division=0,
        )
        metrics[f"{average}_precision"] = float(precision)
        metrics[f"{average}_recall"] = float(recall)
        metrics[f"{average}_f1"] = float(f1)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        predictions,
        labels=list(class_ids),
        average=None,
        zero_division=0,
    )
    metrics["per_class"] = {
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
        metrics["macro_auc_ovr"] = float(
            roc_auc_score(
                y_true,
                probabilities,
                labels=list(class_ids),
                multi_class="ovr",
                average="macro",
            )
        )
    except ValueError:
        metrics["macro_auc_ovr"] = None
    return metrics
