"""Cleaning, scaling, group-aware splitting, and sequence construction."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ..config import IDSConfig
from .loaders import LoadedDataset
from .schema import CLASSES, FEATURES


class FlowPreprocessor:
    """Median imputation, 1st/99th percentile clipping, and standard scaling."""

    def __init__(self) -> None:
        self.medians: np.ndarray | None = None
        self.lower: np.ndarray | None = None
        self.upper: np.ndarray | None = None
        self.scaler = StandardScaler()

    def fit(self, frame: pd.DataFrame) -> "FlowPreprocessor":
        values = frame[FEATURES].replace([np.inf, -np.inf], np.nan)
        self.medians = values.median().fillna(0.0).to_numpy()
        filled = values.fillna(pd.Series(self.medians, index=FEATURES))
        self.lower = filled.quantile(0.01).to_numpy()
        self.upper = filled.quantile(0.99).to_numpy()
        clipped = filled.clip(lower=self.lower, upper=self.upper, axis=1)
        self.scaler.fit(clipped.to_numpy(dtype=np.float32))
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        if self.medians is None:
            raise RuntimeError("FlowPreprocessor.fit must be called first")
        values = frame[FEATURES].replace([np.inf, -np.inf], np.nan)
        filled = values.fillna(pd.Series(self.medians, index=FEATURES))
        clipped = filled.clip(lower=self.lower, upper=self.upper, axis=1)
        return self.scaler.transform(clipped.to_numpy(dtype=np.float32)).astype(np.float32)


def _group_split(frame: pd.DataFrame, config: IDSConfig) -> pd.Series | None:
    """Assign each source host to exactly one split to reduce host-level leakage."""
    groups = frame["srcip"].fillna("unknown").astype(str)
    unique = np.asarray([str(value) for value in groups.unique()], dtype=object)
    if len(unique) < 12:
        return None
    rng = np.random.default_rng(config.seed)
    rng.shuffle(unique)
    assignment: dict[str, str] = {}
    n = len(unique)
    for index, group in enumerate(unique):
        draw = index / n
        if draw < config.test_size:
            assignment[group] = "test"
        elif draw < config.test_size + config.val_size:
            assignment[group] = "val"
        else:
            assignment[group] = "train"
    split = groups.map(assignment)
    # Fall back if any split is missing classes needed for evaluation.
    for name in ("train", "val", "test"):
        subset = frame.loc[split == name, "label"]
        if subset.empty or subset.nunique() < 2:
            return None
    return split


def _split_indices(frame: pd.DataFrame, config: IDSConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grouped = _group_split(frame, config)
    if grouped is not None:
        return (
            np.flatnonzero(grouped.to_numpy() == "train"),
            np.flatnonzero(grouped.to_numpy() == "val"),
            np.flatnonzero(grouped.to_numpy() == "test"),
        )
    indices = np.arange(len(frame))
    train_idx, remaining = train_test_split(
        indices,
        test_size=config.test_size + config.val_size,
        random_state=config.seed,
        stratify=frame["label"],
    )
    val_fraction = config.val_size / (config.val_size + config.test_size)
    val_idx, test_idx = train_test_split(
        remaining,
        test_size=1 - val_fraction,
        random_state=config.seed,
        stratify=frame.iloc[remaining]["label"],
    )
    return train_idx, val_idx, test_idx


def build_sequences(
    features: np.ndarray, groups: np.ndarray, sequence_length: int
) -> tuple[np.ndarray, np.ndarray]:
    """Left-padded windows of consecutive flows from the same source host."""
    n, width = features.shape
    sequences = np.zeros((n, sequence_length, width), dtype=np.float32)
    mask = np.zeros((n, sequence_length), dtype=np.float32)
    order_by_group: dict[str, list[int]] = {}
    for index, group in enumerate(groups):
        order_by_group.setdefault(str(group), []).append(index)
    for indices in order_by_group.values():
        for position, index in enumerate(indices):
            start = max(0, position - sequence_length + 1)
            window = indices[start : position + 1]
            offset = sequence_length - len(window)
            sequences[index, offset : offset + len(window)] = features[window]
            mask[index, offset : offset + len(window)] = 1.0
    return sequences, mask


@dataclass
class PreparedData:
    x_train: np.ndarray
    x_val: np.ndarray
    x_test: np.ndarray
    seq_train: np.ndarray
    seq_val: np.ndarray
    seq_test: np.ndarray
    mask_train: np.ndarray
    mask_val: np.ndarray
    mask_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    preprocessor: FlowPreprocessor
    frame: pd.DataFrame
    split_kind: str


def label_indices(frame: pd.DataFrame) -> np.ndarray:
    mapping = {name: index for index, name in enumerate(CLASSES)}
    return frame["label"].map(mapping).fillna(len(CLASSES) - 1).to_numpy(dtype=np.int64)


def prepare_dataset(loaded: LoadedDataset, config: IDSConfig) -> PreparedData:
    frame = loaded.frame.reset_index(drop=True)
    train_idx, val_idx, test_idx = _split_indices(frame, config)
    preprocessor = FlowPreprocessor().fit(frame.iloc[train_idx])

    x_train = preprocessor.transform(frame.iloc[train_idx])
    x_val = preprocessor.transform(frame.iloc[val_idx])
    x_test = preprocessor.transform(frame.iloc[test_idx])
    groups = frame["srcip"].fillna("unknown").astype(str).to_numpy()

    def make_sequences(features: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return build_sequences(features, groups[indices], config.sequence_length)

    seq_train, mask_train = make_sequences(x_train, train_idx)
    seq_val, mask_val = make_sequences(x_val, val_idx)
    seq_test, mask_test = make_sequences(x_test, test_idx)
    labels = label_indices(frame)

    return PreparedData(
        x_train=x_train,
        x_val=x_val,
        x_test=x_test,
        seq_train=seq_train,
        seq_val=seq_val,
        seq_test=seq_test,
        mask_train=mask_train,
        mask_val=mask_val,
        mask_test=mask_test,
        y_train=labels[train_idx],
        y_val=labels[val_idx],
        y_test=labels[test_idx],
        preprocessor=preprocessor,
        frame=frame,
        split_kind="group" if _group_split(frame, config) is not None else "stratified-row",
    )
