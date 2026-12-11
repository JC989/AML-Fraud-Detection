from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from backend import server

# Accounts: the center transaction 1 is A->B. Transactions 2-4 touch A or B (hop 1),
# 5-6 touch only hop-1 counterparties (hop 2), and 7 is unconnected.
DAY_EDGES = pd.DataFrame(
    {
        "edge_id": [1, 2, 3, 4, 5, 6, 7],
        "src_node_id": [10, 10, 30, 11, 30, 40, 90],
        "dst_node_id": [11, 30, 11, 40, 50, 60, 91],
    }
)
LEAD_SCORES = pd.Series({2: 0.2, 3: 0.9, 4: 0.5, 5: 0.1, 6: 0.8, 7: 0.99})


def test_related_edges_orders_by_hop_then_lead_score() -> None:
    related, candidates = server._related_edges(DAY_EDGES, 1, LEAD_SCORES, hops=2, limit=60)
    assert candidates == 5
    assert related["edge_id"].tolist() == [3, 4, 2, 6, 5]
    assert related["hop"].tolist() == [1, 1, 1, 2, 2]


def test_related_edges_one_hop_excludes_second_ring() -> None:
    related, candidates = server._related_edges(DAY_EDGES, 1, LEAD_SCORES, hops=1, limit=60)
    assert candidates == 3
    assert set(related["edge_id"]) == {2, 3, 4}


def test_related_edges_cap_keeps_nearest_hop_first() -> None:
    related, candidates = server._related_edges(DAY_EDGES, 1, LEAD_SCORES, hops=2, limit=4)
    assert candidates == 5
    assert related["edge_id"].tolist() == [3, 4, 2, 6]


def test_related_edges_puts_unscored_last_within_hop() -> None:
    scores = LEAD_SCORES.drop(3)
    related, _ = server._related_edges(DAY_EDGES, 1, scores, hops=1, limit=60)
    assert related["edge_id"].tolist() == [4, 2, 3]


def test_related_edges_rejects_unknown_center() -> None:
    with pytest.raises(ValueError):
        server._related_edges(DAY_EDGES, 99, LEAD_SCORES, hops=2, limit=60)


@pytest.mark.parametrize(
    ("requested", "expected"),
    [
        (None, server.RELATED_LEAD_MODEL),
        ("gat", "gat-seed-0"),
        ("GraphSAGE", "graphsage-seed-0"),
        ("temporal-gine", "temporal-gine-seed-0"),
        ("gat-seed-2", "gat-seed-2"),
    ],
)
def test_resolve_lead_model_accepts_gnns(requested: str | None, expected: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "DEFAULT_SEED", 0)
    assert server._resolve_lead_model(requested) == expected


@pytest.mark.parametrize("requested", ["gbt", "gbt-seed-0", "xgboost", "gat-seed-x"])
def test_resolve_lead_model_rejects_non_gnn(requested: str) -> None:
    with pytest.raises(server.HTTPException) as error:
        server._resolve_lead_model(requested)
    assert error.value.status_code == 400
