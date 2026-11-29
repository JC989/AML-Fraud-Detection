"""This file contains shared fixtures for running the pipeline stages on the synthetic dataset."""
from __future__ import annotations

import importlib
import math
import sys

import duckdb
import pandas as pd
import pytest
import torch

from ml.pipeline import features

build_graph = importlib.import_module("ml.pipeline.02_build_graph")
to_pyg = importlib.import_module("ml.pipeline.03_to_pyg")
to_temporal = importlib.import_module("ml.pipeline.03b_to_temporal")

# (from_bank, from_account, to_bank, to_account, timestamp, amount_paid, amount_received,
#  payment_currency, receiving_currency, payment_format, is_laundering)
# Several currencies and payment formats make every one-hot block wider than one column.
# Timestamps span days 0-5 with no events on day 3, so empty days are covered too.
TRANSACTIONS = [
    (1, "A", 1, "B", 0, 100.0, 100.0, "USD", "USD", "ACH", 0),
    (1, "A", 1, "B", 3600, 200.0, 200.0, "USD", "USD", "Wire", 0),
    (1, "A", 2, "C", 7200, 50.0, 45.0, "USD", "EUR", "ACH", 1),
    (2, "C", 1, "A", 10800, 300.0, 300.0, "EUR", "EUR", "Cheque", 0),
    (1, "B", 1, "B", 14400, 10.0, 10.0, "USD", "USD", "ACH", 0),
    (1, "A", 1, "B", 18000, 400.0, 400.0, "USD", "USD", "Wire", 0),
    (2, "C", 3, "D", 90000, 700.0, 650.0, "EUR", "GBP", "Wire", 1),
    (1, "A", 3, "D", 200000, 500.0, 500.0, "USD", "USD", "ACH", 0),
    (1, "B", 1, "A", 350000, 60.0, 60.0, "USD", "USD", "Cheque", 0),
    (1, "A", 4, "E", 400000, 70.0, 70.0, "USD", "USD", "ACH", 1),
    (2, "C", 4, "E", 500000, 80.0, 72.0, "EUR", "USD", "Wire", 0),
]


def _clean_frame() -> pd.DataFrame:
    """Build the columns that 01_ingest_clean.py writes and 02 reads."""
    rows = []
    for fb, fa, tb, ta, ts, paid, received, pay_cur, recv_cur, fmt, label in TRANSACTIONS:
        hour = (ts // 3600) % 24
        dow = (ts // 86400) % 7
        rows.append({
            "from_bank": fb, "from_account": fa, "to_bank": tb, "to_account": ta,
            "Timestamp": ts, "amount_paid": paid, "amount_received": received,
            "log_amount": math.log1p(paid), "log_amount_received": math.log1p(received),
            "hour_sin": math.sin(2 * math.pi * hour / 24), "hour_cos": math.cos(2 * math.pi * hour / 24),
            "dow_sin": math.sin(2 * math.pi * dow / 7), "dow_cos": math.cos(2 * math.pi * dow / 7),
            "is_cross_currency": int(pay_cur != recv_cur),
            "is_cross_bank": int(fb != tb),
            "is_self_loop": int(fb == tb and fa == ta),
            "payment_format": fmt,
            "payment_currency": pay_cur, "receiving_currency": recv_cur,
            "is_laundering": label,
        })
    return pd.DataFrame(rows)


@pytest.fixture
def pipeline_outputs(tmp_path, monkeypatch):
    """Run stages 02 and 03 on the fixture; return the Parquet paths and 03's graph."""
    clean_path = tmp_path / "clean_tx.parquet"
    con = duckdb.connect()
    con.register("clean_df", _clean_frame())
    con.execute(f"COPY clean_df TO '{clean_path}' (FORMAT PARQUET)")

    nodes_path = tmp_path / "nodes.parquet"
    edges_path = tmp_path / "edges.parquet"
    monkeypatch.setattr(build_graph, "PARQUET_DIR", tmp_path)
    monkeypatch.setattr(build_graph, "NODES_PATH", nodes_path)
    monkeypatch.setattr(build_graph, "EDGES_PATH", edges_path)
    monkeypatch.setattr(build_graph, "SPLIT_STATS_PATH", tmp_path / "split_stats.json")
    monkeypatch.setattr(sys, "argv", ["02_build_graph", "--clean", str(clean_path)])
    build_graph.main()

    graph_path = tmp_path / "graph_data.pt"
    monkeypatch.setattr(sys, "argv", [
        "03_to_pyg", "--nodes", str(nodes_path), "--edges", str(edges_path), "--output", str(graph_path),
    ])
    to_pyg.main()
    data = torch.load(graph_path, map_location="cpu", weights_only=False)
    return nodes_path, edges_path, data


@pytest.fixture
def temporal_outputs(pipeline_outputs, tmp_path, monkeypatch):
    """Run 03b on the fixture's Parquet files and load the saved event file."""
    nodes_path, edges_path, data = pipeline_outputs
    out_path = tmp_path / "temporal_events.pt"
    monkeypatch.setattr(sys, "argv", [
        "03b_to_temporal", "--nodes", str(nodes_path), "--edges", str(edges_path), "--output", str(out_path),
    ])
    to_temporal.main()
    saved = torch.load(out_path, map_location="cpu", weights_only=False)
    _, edges = features.load_tables(nodes_path, edges_path)
    return saved, edges, data
