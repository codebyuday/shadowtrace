"""End-to-end hybrid IDS training, evaluation, inference, and persistence."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..config import IDSConfig
from ..data.loaders import LoadedDataset
from ..data.preprocess import PreparedData, build_sequences, prepare_dataset
from ..data.schema import CLASSES, FEATURES
from ..evaluation.metrics import classification_metrics
from .explain import perturbation_importance, xgb_feature_importance
from .fusion import HybridFusion
from .lstm_branch import LSTMBranch
from .xgboost_branch import XGBBranch


@dataclass
class IDSResult:
    labels: list[str]
    confidences: list[float]
    distribution: dict[str, int]
    attack_ratio: float
    top_driving_features: list[dict] = field(default_factory=list)
    per_flow: list[dict] = field(default_factory=list)
    dataset: str = ""
    is_real: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "labels": self.labels,
            "confidences": [round(value, 4) for value in self.confidences],
            "distribution": self.distribution,
            "attack_ratio": round(self.attack_ratio, 4),
            "top_driving_features": self.top_driving_features,
            "per_flow": self.per_flow,
            "dataset": self.dataset,
            "is_real": self.is_real,
            "notes": self.notes,
        }


class HybridIDSPipeline:
    def __init__(self, config: IDSConfig | None = None) -> None:
        self.config = config or IDSConfig()
        self.xgb = XGBBranch(self.config)
        self.lstm = LSTMBranch(self.config, len(FEATURES))
        self.fusion = HybridFusion(self.config)
        self.prepared: PreparedData | None = None
        self.loaded: LoadedDataset | None = None
        self.evaluation: dict | None = None

    # ------------------------------------------------------------------ training
    def train(self, loaded: LoadedDataset) -> dict:
        self.loaded = loaded
        self.prepared = prepare_dataset(loaded, self.config)
        data = self.prepared
        self.xgb.fit(data.x_train, data.y_train, data.x_val, data.y_val)
        self.lstm.fit(data.seq_train, data.mask_train, data.y_train, data.seq_val, data.mask_val, data.y_val)
        probs_xgb_val = self.xgb.predict_proba(data.x_val)
        probs_lstm_val = self.lstm.predict_proba(data.seq_val, data.mask_val)
        self.fusion.fit_meta(probs_xgb_val, probs_lstm_val, data.y_val)
        self.evaluation = self.evaluate()
        return self.evaluation

    def evaluate(self) -> dict:
        if self.prepared is None:
            raise RuntimeError("Train or load a model before evaluating")
        data = self.prepared
        probs_xgb = self.xgb.predict_proba(data.x_test)
        probs_lstm = self.lstm.predict_proba(data.seq_test, data.mask_test)
        predictions: dict[str, np.ndarray] = {
            "xgboost": probs_xgb.argmax(axis=1),
            "lstm": probs_lstm.argmax(axis=1),
        }
        for mode in HybridFusion.MODES:
            predictions[mode] = self.fusion.predict_proba(probs_xgb, probs_lstm, mode).argmax(axis=1)
        metrics = {name: classification_metrics(data.y_test, prediction) for name, prediction in predictions.items()}
        return {
            "dataset": self.loaded.dataset if self.loaded else "unknown",
            "source": self.loaded.source if self.loaded else "",
            "is_real": bool(self.loaded.is_real) if self.loaded else False,
            "split_kind": data.split_kind,
            "n_train": len(data.y_train),
            "n_val": len(data.y_val),
            "n_test": len(data.y_test),
            "models": metrics,
            "xgb_feature_importance": xgb_feature_importance(self.xgb.feature_importances()),
        }

    # ---------------------------------------------------------------- inference
    def _probabilities(
        self, features: np.ndarray, sequences: np.ndarray, masks: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        probs_xgb = self.xgb.predict_proba(features)
        probs_lstm = self.lstm.predict_proba(sequences, masks)
        probs_fused = self.fusion.predict_proba(probs_xgb, probs_lstm)
        return probs_xgb, probs_lstm, probs_fused

    def _fused_predict_fn(self, sequences: np.ndarray, masks: np.ndarray) -> np.ndarray:
        """Used by perturbation importance: recover tabular rows from sequence windows."""
        lengths = np.clip(masks.sum(axis=1).astype(int) - 1, 0, sequences.shape[1] - 1)
        rows = sequences[np.arange(len(sequences)), lengths]
        return self.fusion.predict_proba(self.xgb.predict_proba(rows), self.lstm.predict_proba(sequences, masks))

    def predict_frame(self, frame: pd.DataFrame) -> IDSResult:
        if self.prepared is None:
            raise RuntimeError("Train or load a model before predicting")
        prepared_frame = frame.copy()
        prepared_frame.columns = [str(column).strip() for column in prepared_frame.columns]
        for feature in FEATURES:
            if feature not in prepared_frame.columns:
                prepared_frame[feature] = 0.0
        features = self.prepared.preprocessor.transform(prepared_frame)
        groups = prepared_frame["srcip"].fillna("unknown").astype(str).to_numpy() if "srcip" in prepared_frame else np.array(
            ["unknown"] * len(prepared_frame)
        )
        sequences, masks = build_sequences(features, groups, self.config.sequence_length)
        _, _, proba = self._probabilities(features, sequences, masks)
        indices = proba.argmax(axis=1)
        labels = [CLASSES[int(index)] for index in indices]
        confidences = [float(proba[row, index]) for row, index in enumerate(indices)]
        distribution = {name: int((indices == position).sum()) for position, name in enumerate(CLASSES)}
        attack_ratio = 1.0 - distribution.get("BENIGN", 0) / max(len(labels), 1)

        driving: list[dict] = []
        attack_rows = np.flatnonzero(indices != CLASSES.index("BENIGN"))
        if len(attack_rows):
            row = int(attack_rows[np.argmax(np.asarray(confidences)[attack_rows])])
            driving = perturbation_importance(self._fused_predict_fn, sequences[row], masks[row])

        per_flow = [
            {
                "row": row,
                "srcip": str(groups[row]),
                "label": labels[row],
                "confidence": round(confidences[row], 4),
            }
            for row in range(len(labels))
        ]
        notes = list(self.loaded.notes) if self.loaded else []
        if self.loaded and not self.loaded.is_real:
            notes.append("Model trained on synthetic data; verdicts are smoke-test only.")
        return IDSResult(
            labels=labels,
            confidences=confidences,
            distribution=distribution,
            attack_ratio=float(attack_ratio),
            top_driving_features=driving,
            per_flow=per_flow,
            dataset=self.loaded.dataset if self.loaded else "unknown",
            is_real=bool(self.loaded.is_real) if self.loaded else False,
            notes=notes,
        )

    # --------------------------------------------------------------- persistence
    def save(self, directory: Path | None = None) -> Path:
        target = Path(directory or self.config.artifact_dir)
        target.mkdir(parents=True, exist_ok=True)
        if self.prepared is None:
            raise RuntimeError("Nothing to save: train the pipeline first")
        joblib.dump(self.prepared.preprocessor, target / "preprocessor.joblib")
        joblib.dump(self.fusion.meta, target / "meta.joblib")
        self.xgb.save(target / "xgb.json")
        self.lstm.save(target)
        metadata = {
            "config": {
                "seed": self.config.seed,
                "sequence_length": self.config.sequence_length,
                "fusion": self.config.fusion,
                "xgb_weight": self.config.xgb_weight,
                "two_stage_threshold": self.config.two_stage_threshold,
            },
            "dataset": self.loaded.dataset if self.loaded else "unknown",
            "source": self.loaded.source if self.loaded else "",
            "is_real": bool(self.loaded.is_real) if self.loaded else False,
            "xgb_class_values": self.xgb.class_values_.tolist() if self.xgb.class_values_ is not None else [],
            "meta_classes": self.fusion._meta_classes.tolist() if self.fusion._meta_classes is not None else [],
            "evaluation": self.evaluation,
        }
        (target / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return target

    def load(self, directory: Path | None = None) -> "HybridIDSPipeline":
        target = Path(directory or self.config.artifact_dir)
        metadata = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
        config_values = metadata["config"]
        for key, value in config_values.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
        self.xgb = XGBBranch(self.config)
        self.xgb.load(target / "xgb.json")
        class_values = metadata.get("xgb_class_values") or metadata.get("meta_classes") or []
        if class_values:
            self.xgb.class_values_ = np.asarray(class_values, dtype=int)
        self.lstm = LSTMBranch(self.config, len(FEATURES))
        self.lstm.load(target)
        self.fusion = HybridFusion(self.config)
        self.fusion.meta = joblib.load(target / "meta.joblib")
        self.fusion._meta_classes = np.asarray(self.fusion.meta.classes_, dtype=int)
        preprocessor = joblib.load(target / "preprocessor.joblib")

        placeholder = pd.DataFrame(columns=FEATURES + ["label", "srcip"])
        self.prepared = PreparedData(
            x_train=np.zeros((0, len(FEATURES))),
            x_val=np.zeros((0, len(FEATURES))),
            x_test=np.zeros((0, len(FEATURES))),
            seq_train=np.zeros((0, 0, len(FEATURES))),
            seq_val=np.zeros((0, 0, len(FEATURES))),
            seq_test=np.zeros((0, 0, len(FEATURES))),
            mask_train=np.zeros((0, 0)),
            mask_val=np.zeros((0, 0)),
            mask_test=np.zeros((0, 0)),
            y_train=np.zeros(0, dtype=np.int64),
            y_val=np.zeros(0, dtype=np.int64),
            y_test=np.zeros(0, dtype=np.int64),
            preprocessor=preprocessor,
            frame=placeholder,
            split_kind="loaded",
        )
        self.loaded = LoadedDataset(
            placeholder,
            metadata["dataset"],
            metadata["source"],
            bool(metadata["is_real"]),
            ["Loaded from saved artifact"],
        )
        self.evaluation = metadata.get("evaluation")
        return self
