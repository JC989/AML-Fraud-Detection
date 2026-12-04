"""Build static GraphSAGE/GAT training inputs without touching ml/pipeline.

The two static GNN families consume the same artifact format: node features,
message-passing edges, and per-day target transaction slices. Keeping message
and target boundaries explicit ensures target edges are never silently added to
causal validation/test message passing.

Artifacts use the compact ``static-gnn-causal-v2`` layout: each split file
stores the chronological edge pool visible up to that split once (rather than
duplicating multi-million-edge history across every day window) and stores
exact ``[0:message_end]`` and ``[target_start:target_end]`` bounds per day.

This module deliberately imports only feature definitions from ``ml.config``.
It does not edit the shared pipeline, its configuration, or its artifacts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

# When this file is launched directly (`python ml/static-pipeline/03_build_static.py`),
# Python starts with this directory on sys.path rather than the repository root.
# Add the root explicitly so the shared feature definitions remain reusable.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ml.config import (
    EDGE_CATEGORICAL_COLS, EDGE_CONTINUOUS_COLS, NODE_FEATURE_COLS,
    NODE_LOG1P_COLS,
)


DAY_SECONDS = 86_400
SPLIT_RANK = {"train": 0, "val": 1, "test": 2}
VISIBLE_SPLITS = {
    "train": ("train",),
    "val": ("train", "val"),
    "test": ("train", "val", "test"),
}


def load_parquet(path: Path) -> dict[str, np.ndarray]:
    """Load a compact column dictionary, avoiding a pandas dependency."""
    with duckdb.connect() as con:
        result = con.execute("SELECT * FROM read_parquet(?)", [str(path)]).fetchnumpy()
    return {name: np.asarray(values) for name, values in result.items()}


def add_event_days(edges: dict[str, np.ndarray]) -> None:
    """Derive day IDs locally when using edges from the untouched pipeline.

    Timestamp is relative to the canonical time origin, so integer division
    implements the contract's ``floor(Timestamp / 86400)`` day definition.
    """
    if "event_day" not in edges:
        edges["event_day"] = edges["Timestamp"].astype(np.int64) // DAY_SECONDS


def sort_edges_chronologically(edges: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Sort edges by ``(event_day, split_rank, edge_id)`` for contiguous slicing."""
    split_rank = np.array([SPLIT_RANK[str(s)] for s in edges["split"]], dtype=np.int8)
    order = np.lexsort((edges["edge_id"], split_rank, edges["event_day"]))
    if np.array_equal(order, np.arange(len(order))):
        return edges
    return {key: values[order] for key, values in edges.items()}


def build_node_features(nodes: dict[str, np.ndarray], edges: dict[str, np.ndarray]) -> tuple[torch.Tensor, StandardScaler]:
    """Create fixed node features and fit their scaler on train-active nodes."""
    raw = np.column_stack([nodes[column] for column in NODE_FEATURE_COLS]).astype(np.float32)
    for index, column in enumerate(NODE_FEATURE_COLS):
        if column in NODE_LOG1P_COLS:
            raw[:, index] = np.log1p(raw[:, index])
    train = edges["split"] == "train"
    active = np.zeros(len(raw), dtype=bool)
    active[edges["src_node_id"][train]] = True
    active[edges["dst_node_id"][train]] = True
    scaler = StandardScaler().fit(raw[active] if active.any() else raw)
    return torch.tensor(scaler.transform(raw), dtype=torch.float32), scaler


def build_edge_features(edges: dict[str, np.ndarray]) -> tuple[np.ndarray, StandardScaler]:
    """Scale continuous edge features using training rows only.

    Categorical IDs are one-hot encoded from the global vocabulary already
    created by the graph stage. This retains the project's transductive
    node/category-ID convention while preventing numeric scaling leakage.
    """
    raw = np.column_stack([edges[column] for column in EDGE_CONTINUOUS_COLS]).astype(np.float32)
    train = edges["split"] == "train"
    scaler = StandardScaler().fit(raw[train] if train.any() else raw)
    blocks = [scaler.transform(raw).astype(np.float32)]
    for column in EDGE_CATEGORICAL_COLS:
        ids = edges[column].astype(np.int64)
        width = int(ids.max()) + 1 if len(ids) else 0
        blocks.append(np.eye(width, dtype=np.float32)[ids] if width else np.empty((0, 0), dtype=np.float32))
    return np.concatenate(blocks, axis=1), scaler


def save_feature_scalers(path: Path, node_scaler: StandardScaler, edge_scaler: StandardScaler) -> None:
    """Persist train-fitted node and edge scalers for model packaging and scoring."""
    payload = {
        "format": "scalers-v1",
        "fit_split": "train",
        "node_feature_cols": list(NODE_FEATURE_COLS),
        "node_log1p_cols": list(NODE_LOG1P_COLS),
        "edge_continuous_cols": list(EDGE_CONTINUOUS_COLS),
        "node_mean": [float(v) for v in node_scaler.mean_],
        "node_scale": [float(v) for v in node_scaler.scale_],
        "edge_mean": [float(v) for v in edge_scaler.mean_],
        "edge_scale": [float(v) for v in edge_scaler.scale_],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def build_artifact(edges: dict[str, np.ndarray], attrs: np.ndarray,
                   x: torch.Tensor, split: str) -> dict:
    """Build compact chronological day windows for one of train/val/test."""
    visible = np.isin(edges["split"], VISIBLE_SPLITS[split])
    local_src = edges["src_node_id"][visible]
    local_dst = edges["dst_node_id"][visible]
    local_attrs = attrs[visible]
    local_id = edges["edge_id"][visible]
    local_day = edges["event_day"][visible].astype(np.int64)
    local_y = edges["y"][visible]
    local_split = edges["split"][visible]
    local_split_code = np.array([SPLIT_RANK[str(s)] for s in local_split], dtype=np.uint8)

    split_rows = local_split == split
    windows = []
    for day in np.unique(local_day[split_rows]):
        day_int = int(day)
        target_idx = np.flatnonzero(split_rows & (local_day == day_int))
        target_start = int(target_idx[0])
        target_end = int(target_idx[-1]) + 1
        if target_end - target_start != len(target_idx):
            raise AssertionError(f"non-contiguous target slice for {split} day {day_int}")

        if split == "train":
            # Contract exception: optimization uses the complete train graph.
            message_end = len(local_day)
            if not np.all(local_split[:message_end] == "train"):
                raise AssertionError("non-train edge found in train message graph")
        else:
            # Causal validation/test: strictly earlier days across all prior splits
            # (train for val; train + val for test) plus earlier days of current split.
            message_end = int(np.searchsorted(local_day, day_int, side="left"))
            if message_end > 0 and not np.all(local_day[:message_end] < day_int):
                raise AssertionError(f"causal boundary violation in {split} day {day_int}")
            if message_end < len(local_day) and not np.all(local_day[message_end:] >= day_int):
                raise AssertionError(f"missing earlier message edge in {split} day {day_int}")

        windows.append({
            "split": split,
            "day": day_int,
            "message_end": message_end,
            "target_start": target_start,
            "target_end": target_end,
        })

    edge_index = torch.tensor(np.vstack((local_src, local_dst)), dtype=torch.long)
    return {
        "format": "static-gnn-causal-v2",
        "family": ["GraphSAGE", "GAT"],
        "split": split,
        "x": x,
        "edge_index": edge_index,
        "edge_attr": torch.tensor(local_attrs, dtype=torch.float32),
        "edge_id": torch.tensor(local_id, dtype=torch.long),
        "edge_day": torch.tensor(local_day, dtype=torch.long),
        "split_code": torch.tensor(local_split_code, dtype=torch.uint8),
        "y": torch.tensor(local_y, dtype=torch.float32),
        "windows": windows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build independent static GNN artifacts")
    parser.add_argument("--nodes", type=Path, default=Path("data/parquet/nodes.parquet"))
    parser.add_argument("--edges", type=Path, default=Path("data/parquet/edges.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/static-pipeline"))
    parser.add_argument("--scalers-out", type=Path, default=None)
    args = parser.parse_args()
    nodes, edges = load_parquet(args.nodes), load_parquet(args.edges)
    add_event_days(edges)
    edges = sort_edges_chronologically(edges)
    x, node_scaler = build_node_features(nodes, edges)
    attrs, edge_scaler = build_edge_features(edges)
    scalers_path = args.scalers_out or (args.edges.parent / "feature_scalers.json")
    save_feature_scalers(scalers_path, node_scaler, edge_scaler)
    print(f"wrote {scalers_path}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        output = args.output_dir / f"{split}.pt"
        torch.save(build_artifact(edges, attrs, x, split), output)
        print(f"wrote {output}")


if __name__ == "__main__":
    main()
