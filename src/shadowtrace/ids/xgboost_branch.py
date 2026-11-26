"""Tabular branch: XGBoost over per-flow statistical features."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from xgboost import XGBClassifier

from ..config import IDSConfig
from ..data.schema import CLASSES, FEATURES


def class_sample_weights(labels: np.ndarray) -> np.ndarray:
    counts = np.bincount(labels, minlength=len(CLASSES))
    total = len(labels)
    weights = np.zeros(len(CLASSES), dtype=np.float32)
    for index, count in enumerate(counts):
        if count > 0:
            weights[index] = total / (len(CLASSES) * count)
    return weights[labels]


class XGBBranch:
    def __init__(self, config: IDSConfig) -> None:
        self.config = config
        self.model = XGBClassifier(
            n_estimators=config.xgb_rounds,
            max_depth=config.xgb_depth,
            learning_rate=config.xgb_learning_rate,
            objective="multi:softprob",
            num_class=len(CLASSES),
            eval_metric="mlogloss",
            tree_method="hist",
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=config.seed,
            n_jobs=4,
        )

    def fit(self, x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray) -> "XGBBranch":
        weights = class_sample_weights(y_train)
        self.model.fit(
            x_train,
            y_train,
            sample_weight=weights,
            eval_set=[(x_val, y_val)],
            verbose=False,
        )
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        proba = self.model.predict_proba(features)
        if proba.shape[1] < len(CLASSES):
            padded = np.zeros((proba.shape[0], len(CLASSES)), dtype=np.float32)
            padded[:, : proba.shape[1]] = proba
            return padded
        return proba[:, : len(CLASSES)]

    def feature_importances(self) -> list[dict]:
        gains = self.model.get_booster().get_score(importance_type="gain")
        return [
            {"feature": feature, "gain": float(gains.get(f"f{index}", 0.0))}
            for index, feature in enumerate(FEATURES)
        ]

    def save(self, path: Path) -> None:
        self.model.save_model(str(path))

    def load(self, path: Path) -> None:
        self.model.load_model(str(path))
