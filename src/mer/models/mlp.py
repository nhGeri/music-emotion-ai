"""Kis neurális háló a jellemzővektorokra, sklearn-kompatibilis felülettel.

A fő hiba a túltanulás, ezért a háló erősen regularizált: dropout és
súlybüntetés (weight decay). A költségfüggvény választható:

- `ce`: kereszt-entrópia klasszsúlyokkal és címkesimítással
- `focal`: saját költségfüggvény, ami a már jól eltalált dalok hibáját
  lecsökkenti, így a nehéz dalokra (pl. K1, K4) jut több figyelem
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.class_weight import compute_class_weight
from torch import nn


def focal_loss(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor, gamma: float) -> torch.Tensor:
    """FL = −w_y · (1 − p_y)^γ · log p_y. γ = 0 esetén súlyozott kereszt-entrópia."""
    log_p = torch.log_softmax(logits, dim=1).gather(1, target[:, None]).squeeze(1)
    return (-weight[target] * (1 - log_p.exp()) ** gamma * log_p).mean()


class MLPClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self, hidden: int = 128, dropout: float = 0.5, weight_decay: float = 1e-2,
        loss: str = "ce", gamma: float = 2.0, label_smoothing: float = 0.1,
        epochs: int = 150, lr: float = 1e-3, batch_size: int = 64, random_state: int = 42,
    ):
        self.hidden = hidden
        self.dropout = dropout
        self.weight_decay = weight_decay
        self.loss = loss
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.random_state = random_state

    def _network(self, n_features: int, n_classes: int) -> nn.Module:
        return nn.Sequential(
            nn.Dropout(self.dropout / 2),
            nn.Linear(n_features, self.hidden),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden, n_classes),
        )

    def _criterion(self, weight: torch.Tensor):
        if self.loss == "ce":
            ce = nn.CrossEntropyLoss(weight=weight, label_smoothing=self.label_smoothing)
            return lambda logits, target: ce(logits, target)
        if self.loss == "focal":
            return lambda logits, target: focal_loss(logits, target, weight, self.gamma)
        raise ValueError(f"Ismeretlen költségfüggvény: {self.loss}")

    def fit(self, x, y):
        torch.set_num_threads(1)  # a beállítás-keresés párhuzamosan futtat több tanítást
        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)
        self.classes_ = np.unique(y)
        target = np.searchsorted(self.classes_, y)
        x = torch.as_tensor(np.asarray(x, dtype=np.float32))
        target = torch.as_tensor(target)
        weight = torch.as_tensor(
            compute_class_weight("balanced", classes=np.arange(len(self.classes_)), y=target.numpy()),
            dtype=torch.float32,
        )
        self.network_ = self._network(x.shape[1], len(self.classes_))
        criterion = self._criterion(weight)
        optimizer = torch.optim.AdamW(self.network_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        self.network_.train()
        for _ in range(self.epochs):
            order = rng.permutation(len(x))
            for start in range(0, len(x), self.batch_size):
                batch = order[start:start + self.batch_size]
                optimizer.zero_grad()
                criterion(self.network_(x[batch]), target[batch]).backward()
                optimizer.step()
        return self

    def predict_proba(self, x) -> np.ndarray:
        self.network_.eval()
        with torch.no_grad():
            logits = self.network_(torch.as_tensor(np.asarray(x, dtype=np.float32)))
        return torch.softmax(logits, dim=1).numpy()

    def predict(self, x) -> np.ndarray:
        return self.classes_[self.predict_proba(x).argmax(axis=1)]
