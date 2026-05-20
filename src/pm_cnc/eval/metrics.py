from __future__ import annotations

from typing import Tuple
import numpy as np


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true.ravel() == y_pred.ravel()).mean())


def precision_recall_f1(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    y_true = y_true.ravel()
    y_pred = y_pred.ravel()
    tp = float(((y_true == 1) & (y_pred == 1)).sum())
    fp = float(((y_true == 0) & (y_pred == 1)).sum())
    fn = float(((y_true == 1) & (y_pred == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    # simple AUC via trapezoidal rule
    y_true = y_true.ravel()
    y_score = y_score.ravel()
    # sort by score desc
    desc_idx = np.argsort(-y_score)
    y_true_sorted = y_true[desc_idx]
    # compute TPR/FPR at each threshold
    P = float((y_true == 1).sum())
    N = float((y_true == 0).sum())
    if P == 0 or N == 0:
        return 0.0
    tps = np.cumsum(y_true_sorted == 1)
    fps = np.cumsum(y_true_sorted == 0)
    tpr = tps / P
    fpr = fps / N
    # integrate fpr->tpr
    # add (0,0) point
    xs = np.concatenate([[0.0], fpr, [1.0]])
    ys = np.concatenate([[0.0], tpr, [1.0]])
    # compute trapezoidal integral manually to avoid np.trapz compatibility issues
    auc = 0.0
    for i in range(len(xs) - 1):
        dx = float(xs[i + 1] - xs[i])
        auc += dx * (float(ys[i]) + float(ys[i + 1])) / 2.0
    return float(auc)
