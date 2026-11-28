"""Tests for ml/pipeline/03b_to_temporal.py.

The ``pipeline_outputs`` fixture (tests/conftest.py) runs the real 02 and 03
stages on a small synthetic dataset; these tests run 03b on the same files.
"""
from __future__ import annotations

import importlib
import sys
from collections import Counter

import numpy as np
import pytest
import torch

from ml.config import EDGE_CATEGORICAL_COLS, EDGE_CONTINUOUS_COLS
from ml.pipeline import features

to_temporal = importlib.import_module("ml.pipeline.03b_to_temporal")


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


def test_events_are_in_time_order(temporal_outputs):
    saved, _, _ = temporal_outputs
    ev = saved["events"]
    assert bool((ev.t[1:] >= ev.t[:-1]).all())
    # edge_id carries the deterministic tie-break, so it must be strictly increasing.
    assert bool((ev.edge_id[1:] > ev.edge_id[:-1]).all())


def test_day_ptr_matches_event_days(temporal_outputs):
    saved, _, _ = temporal_outputs
    ev, day_ptr = saved["events"], saved["day_ptr"]
    assert int(day_ptr[0]) == 0
    assert int(day_ptr[-1]) == ev.num_events
    assert torch.equal(ev.day, torch.div(ev.t, 86400, rounding_mode="floor"))
    for d in range(len(day_ptr) - 1):
        start, end = int(day_ptr[d]), int(day_ptr[d + 1])
        assert bool((ev.day[start:end] == d).all())
    # The fixture has no events on day 3, so its slice must be empty.
    assert int(day_ptr[3]) == int(day_ptr[4])


def test_features_match_03_in_event_order(temporal_outputs):
    saved, edges, data = temporal_outputs
    order = torch.tensor(np.argsort(edges["edge_id"], kind="stable"))
    assert torch.equal(saved["x"], data.x)
    assert saved["events"].msg.dtype == data.edge_attr.dtype
    assert torch.equal(saved["events"].msg, data.edge_attr[order])
    assert torch.equal(saved["events"].y, data.y[order])


def test_no_label_or_raw_timestamp_in_features(temporal_outputs):
    saved, _, _ = temporal_outputs
    ev = saved["events"]
    feature_cols = set(EDGE_CONTINUOUS_COLS) | set(EDGE_CATEGORICAL_COLS)
    assert not feature_cols & {"Timestamp", "y", "is_laundering"}
    t_std = (ev.t.float() - ev.t.float().mean()) / ev.t.float().std(unbiased=False)
    for j in range(ev.msg.shape[1]):
        col = ev.msg[:, j]
        assert not torch.equal(col, ev.y), f"msg column {j} equals the label"
        assert not torch.allclose(col, t_std, atol=1e-4), f"msg column {j} is the scaled timestamp"


def test_split_counts_match_edges_parquet(temporal_outputs):
    saved, edges, _ = temporal_outputs
    codes = saved["split_codes"]
    ev = saved["events"]
    expected = Counter(edges["split"].tolist())
    actual = {name: int((ev.split == code).sum()) for name, code in codes.items()}
    assert actual == {name: expected.get(name, 0) for name in codes}
