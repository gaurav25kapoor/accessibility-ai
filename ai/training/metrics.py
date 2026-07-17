"""Metrics helpers for training and evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    top_k_accuracy_score,
)


def compute_classification_metrics(
    labels: np.ndarray,
    logits: np.ndarray,
    label_names: list[str],
) -> dict[str, Any]:
    """Compute scalar and structured classification metrics."""

    label_indices = list(range(len(label_names)))
    predictions = np.argmax(logits, axis=1)
    probabilities = softmax_numpy(logits)
    confidences = probabilities.max(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        labels=label_indices,
        average="weighted",
        zero_division=0,
    )
    _, _, macro_f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        labels=label_indices,
        average="macro",
        zero_division=0,
    )
    per_class_accuracy = {}
    matrix = confusion_matrix(labels, predictions, labels=label_indices)
    for index, label_name in enumerate(label_names):
        total = matrix[index].sum()
        per_class_accuracy[label_name] = (
            float(matrix[index, index] / total) if total else 0.0
        )

    report_text = classification_report(
        labels,
        predictions,
        labels=label_indices,
        target_names=label_names,
        zero_division=0,
    )
    report_data = classification_report(
        labels, predictions, labels=label_indices, target_names=label_names,
        zero_division=0, output_dict=True,
    )

    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(f1),
        "top_1_accuracy": float(
            top_k_accuracy_score(labels, probabilities, k=1, labels=label_indices)
        ),
        "top_5_accuracy": float(
            top_k_accuracy_score(
                labels,
                probabilities,
                k=min(5, probabilities.shape[1]),
                labels=label_indices,
            )
        ),
        "top_3_accuracy": float(
            top_k_accuracy_score(
                labels,
                probabilities,
                k=min(3, probabilities.shape[1]),
                labels=label_indices,
            )
        ),
        "confidence_histogram": {
            "counts": np.histogram(confidences, bins=10, range=(0.0, 1.0))[0].astype(int).tolist(),
            "bin_edges": np.histogram(confidences, bins=10, range=(0.0, 1.0))[1].tolist(),
        },
        "prediction_distribution": {
            label_names[index]: int((predictions == index).sum())
            for index in label_indices
        },
        "support_count": {
            label_names[index]: int((labels == index).sum())
            for index in label_indices
        },
        "confusion_matrix": matrix.tolist(),
        "per_class_accuracy": per_class_accuracy,
        "classification_report": report_text,
        "per_class_metrics": {
            name: report_data[name] for name in label_names
        },
    }


def softmax_numpy(logits: np.ndarray) -> np.ndarray:
    """Stable NumPy softmax."""

    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentiated = np.exp(shifted)
    return exponentiated / exponentiated.sum(axis=1, keepdims=True)
