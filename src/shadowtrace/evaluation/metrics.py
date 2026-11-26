"""Classification metrics, confusion matrix, and branch comparison."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from ..data.schema import CLASSES


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    labels = list(range(len(CLASSES)))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    precision = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    recall = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    support = matrix.sum(axis=1)

    per_class: dict[str, dict] = {}
    for index, name in enumerate(CLASSES):
        false_positive = int(matrix[:, index].sum() - matrix[index, index])
        false_negative = int(matrix[index, :].sum() - matrix[index, index])
        true_negative = int(matrix.sum() - matrix[index, :].sum() - matrix[:, index].sum() + matrix[index, index])
        per_class[name] = {
            "precision": round(float(precision[index]), 4),
            "recall": round(float(recall[index]), 4),
            "f1": round(float(f1[index]), 4),
            "fpr": round(false_positive / max(false_positive + true_negative, 1), 4),
            "support": int(support[index]),
        }
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)), 4),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
        "classes": CLASSES,
    }


def comparison_table(results: dict[str, dict]) -> pd.DataFrame:
    rows = [
        {
            "model": name,
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
        }
        for name, metrics in results.items()
    ]
    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)


def assert_reportable(is_real: bool) -> None:
    """Guard against accidentally presenting synthetic numbers as project results."""
    if not is_real:
        raise ValueError(
            "These metrics come from synthetic smoke-test data and must not be reported. "
            "Train on UNSW-NB15 or CICIDS2017 first."
        )
