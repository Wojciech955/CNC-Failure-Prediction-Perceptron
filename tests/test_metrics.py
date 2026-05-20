import numpy as np

from pm_cnc.eval import metrics


def test_accuracy():
    y_true = np.array([0, 1, 1, 0])
    y_pred = np.array([0, 1, 0, 0])
    assert metrics.accuracy(y_true, y_pred) == 0.75


def test_precision_recall_f1():
    y_true = np.array([0, 1, 1, 0])
    y_pred = np.array([0, 1, 0, 1])
    prec, rec, f1 = metrics.precision_recall_f1(y_true, y_pred)
    assert round(prec, 3) == round(1.0 / 2.0, 3)
    assert round(rec, 3) == round(0.5, 3)


def test_roc_auc_perfect():
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.2, 0.9, 0.8])
    auc = metrics.roc_auc(y_true, y_score)
    assert auc > 0.99
