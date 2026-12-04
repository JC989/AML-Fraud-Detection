"""Shared feature transforms for every model exporter.

This logic is copied from ``03_to_pyg.py`` so other exporters (for example the
temporal exporter) can produce identical node and edge features.
``tests/test_features_parity.py`` checks that both stay identical, so change
the transforms only when both model families should see the change.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from ml.config import (
    EDGE_CATEGORICAL_COLS,
    EDGE_CONTINUOUS_COLS,
    NODE_FEATURE_COLS,
    NODE_LOG1P_COLS,
)


def load_tables(nodes_path: Path, edges_path: Path) -> tuple[dict, dict]:
    """Read the node and edge Parquet files as dicts of NumPy arrays."""
    con = duckdb.connect()

    def table(path: Path) -> dict:
        q = con.execute("SELECT * FROM read_parquet(?)", [str(path)])
        return {name: values for name, values in q.fetchnumpy().items()}

    return table(nodes_path), table(edges_path)


def build_node_features(nodes: dict) -> torch.Tensor:
    """Log-transform heavy-tailed columns, then scale on train-active nodes only."""
    x_raw = np.column_stack([nodes[col] for col in NODE_FEATURE_COLS]).astype(np.float32)
    # out_degree + in_degree (the first two columns) > 0 means the node has
    # training activity; cold-start nodes are excluded from the scaler fit.
    node_train = (x_raw[:, 0] + x_raw[:, 1]) > 0
    # log1p is monotonic, so ranking is unchanged and cold-start zeros stay zero.
    for i, col in enumerate(NODE_FEATURE_COLS):
        if col in NODE_LOG1P_COLS:
            x_raw[:, i] = np.log1p(x_raw[:, i])
    node_scaler = StandardScaler().fit(x_raw[node_train] if node_train.any() else x_raw)
    return torch.tensor(node_scaler.transform(x_raw), dtype=torch.float32)


def build_edge_features(edges: dict) -> torch.Tensor:
    """Scale continuous edge columns on training edges only, then append one-hot blocks."""
    e_raw = np.column_stack([edges[col] for col in EDGE_CONTINUOUS_COLS]).astype(np.float32)
    train_mask = edges["split"] == "train"
    # Never fit continuous edge scaling on validation or test rows.
    edge_scaler = StandardScaler().fit(e_raw[train_mask] if train_mask.any() else e_raw)
    continuous = edge_scaler.transform(e_raw)
    categorical = []
    for col in EDGE_CATEGORICAL_COLS:
        ids = edges[col].astype(np.int64)
        one_hot = np.zeros((len(ids), int(ids.max()) + 1 if len(ids) else 0), dtype=np.float32)
        if len(ids):
            one_hot[np.arange(len(ids)), ids] = 1.0
        categorical.append(one_hot)
    return torch.tensor(np.concatenate([continuous, *categorical], axis=1), dtype=torch.float32)
