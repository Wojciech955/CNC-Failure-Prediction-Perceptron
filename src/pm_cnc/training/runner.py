from __future__ import annotations

from typing import Dict, Any, Tuple
import numpy as np
from ..model.mlp import MLP
from ..eval import metrics


class RunHistory:
    def __init__(self) -> None:
        self.history: Dict[str, list] = {"train_loss": [], "val_loss": []}


class Runner:
    def __init__(self, model: MLP) -> None:
        self.model = model

    def fit(self, Xy_train: Tuple[np.ndarray, np.ndarray], Xy_val: Tuple[np.ndarray, np.ndarray], *, epochs: int = 20, batch_size: int = 64, lr: float = 1e-3, save_path: str | None = None, patience: int = 0) -> RunHistory:
        X_train, y_train = Xy_train
        X_val, y_val = Xy_val
        n = X_train.shape[0]
        hist = RunHistory()
        best_val_loss = float("inf")
        no_improve = 0
        for epoch in range(1, epochs + 1):
            perm = np.random.permutation(n)
            X_shuf = X_train[perm]
            y_shuf = y_train[perm]
            losses = []
            for i in range(0, n, batch_size):
                xb = X_shuf[i : i + batch_size]
                yb = y_shuf[i : i + batch_size]
                y_pred = self.model.forward(xb)
                loss = self.model.binary_cross_entropy(y_pred, yb)
                self.model.backward(y_pred, yb)
                self.model.step(lr=lr)
                losses.append(loss)
            train_loss = float(np.mean(losses)) if losses else 0.0
            yv = self.model.predict_proba(X_val)
            val_loss = self.model.binary_cross_entropy(yv, y_val)
            hist.history["train_loss"].append(train_loss)
            hist.history["val_loss"].append(val_loss)
            print(f"Epoch {epoch}/{epochs} - train_loss: {train_loss:.4f} - val_loss: {val_loss:.4f}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                no_improve = 0
                if save_path is not None:
                    self.model.save(f"{save_path}_best.npz")
            else:
                no_improve += 1
            if patience > 0 and no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
                break
        return hist

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        y_prob = self.model.predict_proba(X).ravel()
        y_pred = (y_prob >= 0.5).astype(int)
        acc = metrics.accuracy(y, y_pred)
        prec, rec, f1 = metrics.precision_recall_f1(y, y_pred)
        auc = metrics.roc_auc(y, y_prob)
        return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "auc": auc}
