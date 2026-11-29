"""Tests for evlaution metrics.py."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from ml.eval import metrics


def test_pr_auc_is_average_precision():
    rng = np.random.default_rng(0)
    y, s = rng.integers(0, 2, 200), rng.random(200)
    assert metrics.pr_auc(y, s) == pytest.approx(average_precision_score(y, s))


def test_threshold_flags_the_alert_budget():
    scores = np.arange(20_000, dtype=float)
    thr = metrics.threshold_at_budget(scores)
    flagged = metrics.at_threshold(np.zeros(len(scores)), scores, thr)
    assert flagged["alerts"] == 20 and flagged["alert_rate"] == pytest.approx(metrics.ALERT_BUDGET)


def test_threshold_flags_at_least_one():
    assert metrics.threshold_at_budget([0.1, 0.9, 0.5]) == 0.9


def test_precision_and_recall_at_threshold():
    y = np.array([1, 0, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.3, 0.2, 0.1])
    out = metrics.at_threshold(y, s, 0.8)
    assert out == {"alerts": 2, "alert_rate": 0.4, "precision": 0.5, "recall": 0.5}


def test_f1_optimal_threshold():
    y = np.array([1, 1, 0, 0])
    s = np.array([0.9, 0.8, 0.3, 0.1])
    thr, f1 = metrics.f1_optimal_threshold(y, s)
    assert thr == 0.8 and f1 == pytest.approx(1.0)
