from __future__ import annotations

from typing import Tuple
import numpy as np
from ..model.mlp import MLP


class Trainer:
    def __init__(self, model: MLP) -> None:
        self.model = model

    def train(self, X: np.ndarray, y: np.ndarray, *, epochs: int = 10, batch_size: int = 32, lr: float = 1e-3) -> list:
        n = X.shape[0]
        history = []
        for epoch in range(1, epochs + 1):
            perm = np.random.permutation(n)
            X_shuf = X[perm]
            y_shuf = y[perm]
            losses = []
            for i in range(0, n, batch_size):
                xb = X_shuf[i : i + batch_size]
                yb = y_shuf[i : i + batch_size]
                y_pred = self.model.forward(xb)
                loss = self.model.binary_cross_entropy(y_pred, yb)
                self.model.backward(y_pred, yb)
                self.model.step(lr=lr)
                losses.append(loss)
            avg = float(np.mean(losses)) if losses else 0.0
            history.append(avg)
            print(f"Epoch {epoch}/{epochs} - loss: {avg:.4f}")
        return history
