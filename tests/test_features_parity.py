"""Parity test: ml/pipeline/features.py must match ml/pipeline/03_to_pyg.py exactly.

The ``pipeline_outputs`` fixture (tests/conftest.py) runs the real 02 and 03
stages on a small synthetic dataset. These tests rebuild the features with
features.py from the same Parquet files. If either copy of the transforms
changes without the other, they fail.
"""
from __future__ import annotations

import torch

from ml.pipeline import features


def test_fixture_covers_every_split_and_category(pipeline_outputs):
    """Guard the fixture itself, so the parity checks below stay meaningful."""
    _, edges_path, _ = pipeline_outputs
    _, edges = features.load_tables(edges_path, edges_path)
    assert set(edges["split"]) == {"train", "val", "test"}
    for col in ("payment_format_id", "currency_id", "receiving_currency_id"):
        assert len(set(edges[col])) > 1


def test_node_features_match_03(pipeline_outputs):
    nodes_path, edges_path, data = pipeline_outputs
    nodes, _ = features.load_tables(nodes_path, edges_path)
    x = features.build_node_features(nodes)
    assert x.dtype == data.x.dtype
    assert x.shape == data.x.shape
    assert torch.equal(x, data.x)


def test_edge_features_match_03(pipeline_outputs):
    nodes_path, edges_path, data = pipeline_outputs
    _, edges = features.load_tables(nodes_path, edges_path)
    edge_attr = features.build_edge_features(edges)
    assert edge_attr.dtype == data.edge_attr.dtype
    assert edge_attr.shape == data.edge_attr.shape
    assert torch.equal(edge_attr, data.edge_attr)
