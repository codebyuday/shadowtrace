"""Combine XGBoost and LSTM probability estimates."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from ..config import IDSConfig
from ..data.schema import CLASSES


class HybridFusion:
    """Three supported fusion strategies.

    weighted  - fixed weighted average of the two probability vectors.
    two_stage - XGBoost verdict stands unless confidence is below threshold,
                in which case the LSTM verdict is used.
    stack     - logistic-regression meta-classifier trained on validation-time
                probabilities from both branches (never on test data).
    """

    MODES = ("weighted", "two_stage", "stack")

    def __init__(self, config: IDSConfig) -> None:
        self.config = config
        self.meta: LogisticRegression | None = None
        self._meta_classes: np.ndarray | None = None

    def fit_meta(self, probs_xgb: np.ndarray, probs_lstm: np.ndarray, y_val: np.ndarray) -> None:
        features = np.concatenate([probs_xgb, probs_lstm], axis=1)
        self.meta = LogisticRegression(max_iter=2000, class_weight="balanced")
        self.meta.fit(features, y_val)
        self._meta_classes = np.asarray(self.meta.classes_, dtype=int)

    def predict_proba(
        self, probs_xgb: np.ndarray, probs_lstm: np.ndarray, mode: str | None = None
    ) -> np.ndarray:
        mode = mode or self.config.fusion
        if mode not in self.MODES:
            raise ValueError(f"Unknown fusion mode '{mode}'")
        if mode == "weighted":
            weight = self.config.xgb_weight
            return weight * probs_xgb + (1 - weight) * probs_lstm
        if mode == "two_stage":
            confidence = probs_xgb.max(axis=1)
            use_lstm = confidence < self.config.two_stage_threshold
            result = probs_xgb.copy()
            result[use_lstm] = probs_lstm[use_lstm]
            return result
        if self.meta is None:
            raise RuntimeError("Stack fusion requires fit_meta() before prediction")
        features = np.concatenate([probs_xgb, probs_lstm], axis=1)
        partial = self.meta.predict_proba(features)
        aligned = np.zeros((features.shape[0], len(CLASSES)), dtype=np.float32)
        aligned[:, self._meta_classes] = partial
        return aligned


def verdict(proba: np.ndarray, classes: list[str]) -> tuple[str, float]:
    index = int(np.argmax(proba))
    return classes[index], float(proba[index])
