"""Evaluation metrics shared by every model based on CONTRACTS.md.

Scores are based on the model's output, which may be logits or probabilities. The metriccs are based on 
the ranking of scores, except where a threshold is applied, which uses the same scale as the scores passed in.

"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve

# 10 alerts per 10,000 transactions.
ALERT_BUDGET = 10 / 10_000


def pr_auc(y_true, scores) -> float:
    """PR-AUC as average precision (not trapezoidal integration)."""
    return float(average_precision_score(np.asarray(y_true), np.asarray(scores)))


def threshold_at_budget(scores, budget: float = ALERT_BUDGET) -> float:
    """Score threshold at which the share of flagged transactions equals ``budget``.

    Flags the top ``round(budget * n)`` scores, at least one. Transactions tied
    with the threshold are also flagged, so the realized rate can be slightly
    higher; ``at_threshold`` reports it.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if not len(scores):
        raise ValueError("no scores to set a threshold on")
    k = max(1, int(round(budget * len(scores))))
    return float(np.partition(scores, len(scores) - k)[len(scores) - k])


def at_threshold(y_true, scores, threshold: float) -> dict:
    """Alerts, alert rate, precision, and recall when flagging ``scores >= threshold``."""
    y = np.asarray(y_true).astype(bool)
    flagged = np.asarray(scores, dtype=np.float64) >= threshold
    alerts, hits, positives = int(flagged.sum()), int((flagged & y).sum()), int(y.sum())
    return {
        "alerts": alerts,
        "alert_rate": alerts / len(y) if len(y) else 0.0,
        "precision": hits / alerts if alerts else 0.0,
        "recall": hits / positives if positives else 0.0,
    }


def f1_optimal_threshold(y_true, scores) -> tuple[float, float]:
    """Threshold that maximizes F1, and that F1. Reported for context only."""
    precision, recall, thresholds = precision_recall_curve(np.asarray(y_true), np.asarray(scores))
    # The last precision/recall pair has no threshold.
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    best = int(np.argmax(f1))
    return float(thresholds[best]), float(f1[best])
