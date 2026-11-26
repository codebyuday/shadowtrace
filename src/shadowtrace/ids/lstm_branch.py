"""Sequence branch: PyTorch LSTM over windows of consecutive flows per source host."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..config import IDSConfig
from ..data.schema import CLASSES


class FlowLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size, len(CLASSES))
        self.dropout = nn.Dropout(dropout)

    def forward(self, sequence: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(sequence)
        lengths = mask.sum(dim=1).clamp(min=1).long() - 1
        indices = lengths.view(-1, 1, 1).expand(-1, 1, output.size(-1))
        last = output.gather(dim=1, index=indices).squeeze(1)
        return self.head(self.dropout(last))


class LSTMBranch:
    def __init__(self, config: IDSConfig, input_size: int) -> None:
        self.config = config
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        torch.manual_seed(config.seed)
        self.model = FlowLSTM(input_size, config.lstm_hidden, config.lstm_layers, config.lstm_dropout)
        self.input_size = input_size

    def _tensors(self, sequences: np.ndarray, masks: np.ndarray, labels: np.ndarray | None = None):
        x = torch.as_tensor(sequences, dtype=torch.float32)
        m = torch.as_tensor(masks, dtype=torch.float32)
        if labels is None:
            return TensorDataset(x, m)
        return TensorDataset(x, m, torch.as_tensor(labels, dtype=torch.long))

    def fit(
        self,
        seq_train: np.ndarray,
        mask_train: np.ndarray,
        y_train: np.ndarray,
        seq_val: np.ndarray,
        mask_val: np.ndarray,
        y_val: np.ndarray,
    ) -> "LSTMBranch":
        counts = np.bincount(y_train, minlength=len(CLASSES))
        weights = np.array([len(y_train) / (len(CLASSES) * count) if count else 0.0 for count in counts])
        loss_fn = nn.CrossEntropyLoss(weight=torch.as_tensor(weights, dtype=torch.float32))
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
        loader = DataLoader(
            self._tensors(seq_train, mask_train, y_train),
            batch_size=self.config.lstm_batch_size,
            shuffle=True,
        )
        best_loss = float("inf")
        best_state: dict | None = None
        patience = 3
        stale = 0

        for _ in range(self.config.lstm_epochs):
            self.model.train()
            for batch_x, batch_m, batch_y in loader:
                optimizer.zero_grad()
                logits = self.model(batch_x, batch_m)
                loss = loss_fn(logits, batch_y)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

            val_loss = self._validation_loss(seq_val, mask_val, y_val, loss_fn)
            if val_loss < best_loss - 1e-4:
                best_loss = val_loss
                best_state = {key: value.detach().clone() for key, value in self.model.state_dict().items()}
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    def _validation_loss(
        self, sequences: np.ndarray, masks: np.ndarray, labels: np.ndarray, loss_fn: nn.Module
    ) -> float:
        if len(labels) == 0:
            return float("inf")
        self.model.eval()
        total = 0.0
        with torch.no_grad():
            for batch_x, batch_m, batch_y in DataLoader(
                self._tensors(sequences, masks, labels), batch_size=self.config.lstm_batch_size
            ):
                total += float(loss_fn(self.model(batch_x, batch_m), batch_y)) * len(batch_y)
        return total / len(labels)

    def predict_proba(self, sequences: np.ndarray, masks: np.ndarray) -> np.ndarray:
        self.model.eval()
        output: list[np.ndarray] = []
        with torch.no_grad():
            for batch_x, batch_m in DataLoader(
                self._tensors(sequences, masks), batch_size=self.config.lstm_batch_size
            ):
                logits = self.model(batch_x, batch_m)
                output.append(torch.softmax(logits, dim=1).numpy())
        if not output:
            return np.zeros((0, len(CLASSES)), dtype=np.float32)
        return np.concatenate(output).astype(np.float32)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), directory / "lstm_state.pt")

    def load(self, directory: Path) -> None:
        self.model.load_state_dict(torch.load(directory / "lstm_state.pt", map_location="cpu", weights_only=True))
