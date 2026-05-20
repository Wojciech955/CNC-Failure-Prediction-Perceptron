from __future__ import annotations

from typing import Optional, Tuple
import numpy as np
import pandas as pd


class StandardScaler:
    """Simple standard scaler using numpy."""

    def __init__(self) -> None:
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "StandardScaler":
        self.mean_ = np.mean(X, axis=0)
        self.scale_ = np.std(X, axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Scaler not fitted")
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


def rolling_features(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    """Create simple rolling mean and std features for each numeric column."""
    num = df.select_dtypes(include=["number"]).copy()
    res = pd.DataFrame(index=num.index)
    for col in num.columns:
        res[f"{col}_roll_mean_{window}"] = num[col].rolling(window=window, min_periods=1).mean()
        res[f"{col}_roll_std_{window}"] = num[col].rolling(window=window, min_periods=1).std().fillna(0)
    return res


def df_to_xy(df: pd.DataFrame, label_col: str = "target") -> Tuple[np.ndarray, np.ndarray]:
    if label_col not in df.columns:
        raise KeyError(f"Label column {label_col} not found")
    y = df[label_col].astype(int).to_numpy()
    X = df.drop(columns=[label_col]).to_numpy(dtype=float)
    return X, y
