from __future__ import annotations

from typing import Tuple
import numpy as np
import pandas as pd


class DataLoader:
    """Simple CSV loader and splitter for the Kaggle predictive maintenance dataset.

    Responsibilities:
    - load CSV into DataFrame
    - basic cleaning (dropna)
    - extract numpy arrays X, y
    - train/val/test split
    """

    def __init__(self, path: str) -> None:
        self.path = path
        self.df: pd.DataFrame | None = None

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.path)
        self.df = df
        return df

    def to_numpy(self, label_col: str = "target") -> Tuple[np.ndarray, np.ndarray]:
        if self.df is None:
            raise RuntimeError("Data not loaded. Call load() first.")
        df = self.df.dropna().copy()
        if label_col not in df.columns:
            raise KeyError(f"Label column {label_col} not found")
        y = df[label_col].astype(int).to_numpy()
        feature_cols = [c for c in df.columns if c != label_col and np.issubdtype(df[c].dtype, np.number)]
        X = df[feature_cols].to_numpy(dtype=float)
        return X, y

    @staticmethod
    def split(X: np.ndarray, y: np.ndarray, *, train_frac: float = 0.7, val_frac: float = 0.15, seed: int = 42):
        rng = np.random.RandomState(seed)
        n = X.shape[0]
        idx = rng.permutation(n)
        n_train = int(n * train_frac)
        n_val = int(n * val_frac)
        train_idx = idx[:n_train]
        val_idx = idx[n_train : n_train + n_val]
        test_idx = idx[n_train + n_val :]
        return (X[train_idx], y[train_idx]), (X[val_idx], y[val_idx]), (X[test_idx], y[test_idx])
