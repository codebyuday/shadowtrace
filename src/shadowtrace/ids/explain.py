"""Model-agnostic explanations grounded in the trained model's own outputs."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..data.schema import FEATURES


def xgb_feature_importance(importances: list[dict], top_k: int = 10) -> list[dict]:
    ranked = sorted(importances, key=lambda item: item["gain"], reverse=True)
    total = sum(item["gain"] for item in ranked) or 1.0
    return [
        {"feature": item["feature"], "gain": round(item["gain"], 4), "share": round(item["gain"] / total, 4)}
        for item in ranked[:top_k]
    ]


def perturbation_importance(
    predict_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    sequence: np.ndarray,
    mask: np.ndarray,
    top_k: int = 10,
) -> list[dict]:
    """Drop in predicted-class confidence when one feature is zeroed across the window."""
    sequence = np.asarray(sequence, dtype=np.float32).copy()
    mask = np.asarray(mask, dtype=np.float32).copy()
    baseline = predict_fn(sequence[None, ...], mask[None, ...])[0]
    target = int(np.argmax(baseline))
    results: list[dict] = []
    for index, name in enumerate(FEATURES):
        altered = sequence.copy()
        altered[:, index] = 0.0
        score = float(predict_fn(altered[None, ...], mask[None, ...])[0][target])
        results.append({"feature": name, "confidence_drop": round(float(baseline[target]) - score, 4)})
    results.sort(key=lambda item: item["confidence_drop"], reverse=True)
    return results[:top_k]
