"""Evaluation metrics shared by every model based on CONTRACTS.md.

Scores are based on the model's output, which may be logits or probabilities. The metriccs are based on 
the ranking of scores, except where a threshold is applied, which uses the same scale as the scores passed in.

"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

# 10 alerts per 10,000 transactions.
ALERT_BUDGET = 10 / 10_000


def pr_auc(y_true, scores) -> float:
    """PR-AUC as average precision (not trapezoidal integration)."""
    return float(average_precision_score(np.asarray(y_true), np.asarray(scores)))


def budget_count(n: int, budget: float = ALERT_BUDGET) -> int:
    """Number of alerts the budget allows for ``n`` transactions (at least one)."""
    return max(1, int(np.floor(n * budget)))


def threshold_at_budget(scores, budget: float = ALERT_BUDGET) -> float:
    """Score threshold at which the share of flagged transactions equals ``budget``.

    Flags the top ``budget_count(n)`` scores. Transactions tied with the
    threshold are also flagged, so the realized rate can be slightly higher;
    ``at_threshold`` reports it.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if not len(scores):
        raise ValueError("no scores to set a threshold on")
    k = budget_count(len(scores), budget)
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


def sigmoid(logits) -> np.ndarray:
    """Probabilities from logits, in float64 and clipped for numerical stability."""
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(logits, dtype=np.float64), -80, 80)))


def f1_at_threshold(y_true, scores, threshold: float) -> float:
    """F1 at a fixed cutoff, without re-tuning it on these labels."""
    y = np.asarray(y_true).astype(bool)
    flagged = np.asarray(scores, dtype=np.float64) >= threshold
    tp, fp, fn = int((flagged & y).sum()), int((flagged & ~y).sum()), int((~flagged & y).sum())
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0


def report(y_true, probs, days, threshold: float, f1_cutoff: float | None = None) -> dict:
    """The section 5 report for one split, from probabilities and one fixed threshold.

    ``f1_cutoff`` is the validation F1-optimal cutoff; pass it for test so the
    F1 shown is not tuned on test labels. Field names match the static GNN
    reports, so every model's metrics.json can be read the same way.
    """
    y = np.asarray(y_true).astype(int)
    probs = np.asarray(probs, dtype=np.float64)
    days = np.asarray(days)
    flagged = probs >= threshold
    positives = int(y.sum())
    hits = int((flagged & (y == 1)).sum())
    if f1_cutoff is None:
        f1_cutoff, f1 = f1_optimal_threshold(y, probs)
    else:
        f1 = f1_at_threshold(y, probs, f1_cutoff)
    return {
        "pr_auc": pr_auc(y, probs),
        "roc_auc": float(roc_auc_score(y, probs)) if len(np.unique(y)) > 1 else None,
        "threshold": float(threshold),
        "alerts": int(flagged.sum()),
        "precision_at_budget": hits / int(flagged.sum()) if flagged.any() else 0.0,
        "recall_at_budget": hits / positives if positives else 0.0,
        # The recall a perfect ranking would reach with the budget's number of alerts.
        "best_possible_recall_at_budget": min(1.0, budget_count(len(y)) / positives) if positives else 0.0,
        "f1_optimal_threshold": float(f1_cutoff),
        "f1_optimal_f1": float(f1),
        "suspicious_rate": float(y.mean()) if len(y) else 0.0,
        "score_distribution": {
            "mean": float(probs.mean()), "std": float(probs.std()),
            "min": float(probs.min()), "max": float(probs.max()),
        },
        "daily_alert_counts": {str(int(d)): int((flagged & (days == d)).sum()) for d in np.unique(days)},
    }


def summarize(values) -> dict:
    """Mean and sample standard deviation across seeds."""
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0}
