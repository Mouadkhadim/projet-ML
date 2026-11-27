"""Métriques adaptées au déséquilibre.

Métrique principale : PR-AUC (average precision), plus informative que la
ROC-AUC quand la classe positive est rare. Le seuil de décision est choisi
sur la VALIDATION (max F1) puis appliqué tel quel au test.
"""
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def best_threshold(y_val, p_val) -> float:
    prec, rec, thr = precision_recall_curve(y_val, p_val)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.argmax(f1[:-1])])


def compute_metrics(y_true, p, threshold: float) -> dict:
    pred = (p >= threshold).astype(int)
    return {
        "pr_auc": average_precision_score(y_true, p),
        "roc_auc": roc_auc_score(y_true, p),
        "f1": f1_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "brier": brier_score_loss(y_true, p),
        "threshold": threshold,
    }
