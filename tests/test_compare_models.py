"""Tests for ml/eval/compare_models.py."""
from __future__ import annotations

from datetime import datetime

import duckdb
import numpy as np
import pandas as pd
import pytest

from ml.eval import compare_models as cm

PATTERNS = """BEGIN LAUNDERING ATTEMPT - CYCLE:  Max 2 hops
2022/09/01 00:06,001,A1,002,B1,100.00,US Dollar,100.00,US Dollar,ACH,1
2022/09/01 01:00,002,B1,001,A1,90.50,Euro,99.00,US Dollar,Wire,1
END LAUNDERING ATTEMPT - CYCLE

BEGIN LAUNDERING ATTEMPT - STACK
2022/09/02 00:00,001,A1,002,B1,5.00,US Dollar,5.00,US Dollar,ACH,1
END LAUNDERING ATTEMPT - STACK
"""


def test_parse_patterns():
    df = cm.parse_patterns(PATTERNS.splitlines())
    assert df["attempt"].tolist() == [0, 0, 1]
    assert df["pattern"].tolist() == ["cycle", "cycle", "stack"]
    assert df.loc[1, "amount_received"] == 90.5 and df.loc[1, "amount_paid"] == 99.0


def test_match_patterns(tmp_path):
    nodes = pd.DataFrame({"node_id": [0, 1], "Bank_ID": ["001", "002"], "Account_String": ["A1", "B1"]})
    edges = pd.DataFrame({
        "edge_id": [0, 1, 2, 3], "src_node_id": [0, 1, 0, 0], "dst_node_id": [1, 0, 1, 1],
        "Timestamp": [360, 3600, 86400, 360], "amount_paid": [100.0, 99.0, 5.0, 7.0],
        "amount_received": [100.0, 90.5, 5.0, 7.0], "payment_format": ["ACH", "Wire", "ACH", "ACH"],
        "y": [1, 1, 1, 0],
    })
    con = duckdb.connect()
    for name, df in (("nodes", nodes), ("edges", edges)):
        con.register(name, df)
        con.execute(f"COPY {name} TO '{tmp_path / name}.parquet' (FORMAT PARQUET)")
    matched, stats = cm.match_patterns(
        cm.parse_patterns(PATTERNS.splitlines()), tmp_path / "edges.parquet", tmp_path / "nodes.parquet",
        datetime(2022, 9, 1),
    )
    assert sorted(matched["edge_id"]) == [0, 1, 2]  # edge 3 differs only in amount
    assert stats == {"pattern_rows": 3, "rows_matched": 3, "matched_edges_not_laundering": 0}


@pytest.fixture
def scored():
    """1,000 transactions, laundering at IDs 0-3; A flags 0 and 1, B flags 1 and 2."""
    rng = np.random.default_rng(0)
    n = 1000
    df = pd.DataFrame({
        "edge_id": np.arange(n), "y": (np.arange(n) < 4).astype(int), "day": 7,
        "new_account": np.arange(n) == 0,
        # Laundering 0-3 all send from account 1; ID 2 is B's lead inside A's case on account 1.
        "src_node_id": np.where(np.arange(n) < 4, 1, 100 + np.arange(n)), "dst_node_id": 5000 + np.arange(n),
        "a": rng.random(n) * 0.01, "b": rng.random(n) * 0.01,
    })
    df.loc[[0, 1], "a"] = 0.99
    df.loc[[1, 2], "b"] = 0.99
    attempts = pd.DataFrame({"edge_id": [0, 3, 3, 2], "attempt": [0, 0, 1, 2],
                             "pattern": ["cycle", "cycle", "fan-in", "fan-in"]})
    return df, attempts


def test_evaluate_seed_sections(scored):
    df, attempts = scored
    out = cm.evaluate_seed(df, df, attempts, budgets=(0.002, 0.01))
    assert out["headline"]["a"] == pytest.approx({"alerts": 2, "recall": 0.5, "precision": 1.0, "pr_auc": out["headline"]["a"]["pr_auc"]})
    assert {k: out["overlap"][k] for k in ("both", "a_only", "b_only", "neither")} == {
        "both": 1, "a_only": 1, "b_only": 1, "neither": 1}
    assert out["overlap"]["union_recall"] == 0.75
    att = out["attempts"]
    assert att["attempts"] == 3
    assert att["detected"]["a"] == pytest.approx(1 / 3) and att["detected"]["b"] == pytest.approx(1 / 3)
    assert att["union_detected"] == pytest.approx(2 / 3)
    pats = out["patterns"]
    assert pats["cycle"]["recall"]["a"] == 0.5 and pats["cycle"]["recall"]["b"] == 0.0
    assert pats["fan-in"]["recall"]["b"] == 0.5 and pats["none"]["positives"] == 1
    assert set(out["budgets"]) == {"0.002", "0.01"}
    assert out["budgets"]["0.01"]["a"]["alerts"] == 10
    new = out["new_accounts"]["new"]
    assert new["positives"] == 1 and new["a"]["recall"] == 1.0 and new["b"]["recall"] == 0.0


def test_case_expansion(scored):
    df, attempts = scored
    ce = cm.evaluate_seed(df, df, attempts, budgets=(0.002,))["case_expansion"]
    assert ce["b_linked"] == {"leads": 1, "laundering": 1, "precision": 1.0}
    assert ce["b_unlinked"]["leads"] == 0 and ce["b_only_catches_linked"] == 1.0
    assert ce["all_linked"] == {"leads": 2, "laundering": 2, "precision": 1.0}  # IDs 2 and 3
    assert ce["a_ranked_linked"]["leads"] == 1 and ce["recall_added"] == 0.25


def _result(a_recall, stack_recall, a_attempts, stack_attempts):
    return {"headline": {"a": {"recall": a_recall}, "stack": {"recall": stack_recall}},
            "attempts": {"detected": {"a": a_attempts, "stack": stack_attempts}}}


def test_decide_needs_four_of_five_seeds():
    three = [_result(0.3, 0.31, 0.6, 0.6)] * 3 + [_result(0.3, 0.29, 0.6, 0.6)] * 2
    assert not cm.decide(three)["supported"]
    four = [_result(0.3, 0.3, 0.6, 0.64)] * 4 + [_result(0.3, 0.3, 0.6, 0.6)]
    assert cm.decide(four) == {"seeds_needed": 4, "seeds_stack_beats_a_recall": 0,
                               "seeds_stack_attempt_gain": 4, "supported": True}


def test_mean_over_seeds_keeps_structure():
    assert cm.mean_over_seeds([{"x": {"y": 1.0}}, {"x": {"y": 3.0}}]) == {"x": {"y": 2.0}}
