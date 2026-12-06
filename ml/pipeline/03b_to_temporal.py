"""Export the ordered event sequence used by TemporalGINE.

Reads the same nodes/edges Parquet files as 03_to_pyg.py and builds features
with the shared transforms in features.py.

TemporalGINE sees exactly the same node and edge features as GraphSAGE and GAT. This file keeps each
event's time and order instead of building one static graph.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import TemporalData

from ml.config import (
    EDGE_CATEGORICAL_COLS,
    EDGE_CONTINUOUS_COLS,
    EDGES_PATH,
    NODE_FEATURE_COLS,
    NODES_PATH,
    PARQUET_DIR,
)
from ml.pipeline.features import build_edge_features, build_node_features, load_tables

# Protocol migration: the saved file is used by TemporalGINE, which expects these names.
DEFAULT_OUTPUT = PARQUET_DIR / "temporal_events.pt"
# Day definition comes from the original dataset; it is not a hyperparameter.
DAY_SECONDS = 86400
SPLIT_CODES = {"train": 0, "val": 1, "test": 2}
# Increment when the saved structure changes, so loaders can detect old files.
FORMAT_VERSION = 2


def feature_layout(edges: dict) -> dict:
    """Check the feature layout and return a summary of the columns and their sizes."""
    #The categorical columns are stored as integers, so the size is one more than the max value. If the column is empty, the size is zero.
    return {
        "node": list(NODE_FEATURE_COLS),
        "edge_continuous": list(EDGE_CONTINUOUS_COLS),
        "edge_categorical": [
            [col, int(edges[col].max()) + 1 if len(edges[col]) else 0] for col in EDGE_CATEGORICAL_COLS
        ],
    }


def build_temporal(nodes: dict, edges: dict) -> dict:
    """Build the ordered event sequence and its day index from the Parquet tables."""
    # edge_id is assigned in time order (02_build_graph.py),
    # so sorting by it gives the event order the protocol requires.
    order = np.argsort(edges["edge_id"], kind="stable")
    edges = {name: values[order] for name, values in edges.items()}
    t = torch.tensor(edges["Timestamp"], dtype=torch.long)
    if len(t) and not bool((t[1:] >= t[:-1]).all()):
        raise ValueError("edge_id order is not chronological; check 02_build_graph.py")

    # Shared transforms: identical to 03, so both model families see the same features.
    # The raw timestamp and the label are excluded from msg; time is carried in t.
    x = build_node_features(nodes)
    msg = build_edge_features(edges)

    day = torch.div(t, DAY_SECONDS, rounding_mode="floor")
    num_days = int(day.max()) + 1 if len(day) else 0
    # day_ptr[d] is the first event of day d, and day_ptr[d + 1] is one past its last.
    # Days with no events get equal consecutive entries.
    day_ptr = torch.searchsorted(day, torch.arange(num_days + 1))

    split_np = np.full(len(t), -1, dtype=np.int64)
    for name, code in SPLIT_CODES.items():
        split_np[edges["split"] == name] = code
    if (split_np < 0).any():
        raise ValueError("edges.parquet contains an unknown split value")

    events = TemporalData(
        src=torch.tensor(edges["src_node_id"], dtype=torch.long),
        dst=torch.tensor(edges["dst_node_id"], dtype=torch.long),
        t=t,
        msg=msg,
        y=torch.tensor(edges["y"], dtype=torch.float32),
        day=day,
        split=torch.tensor(split_np, dtype=torch.long),
        # Kept so scores can be joined back to edges.parquet.
        edge_id=torch.tensor(edges["edge_id"], dtype=torch.long),
    )
    return {
        "events": events,
        "x": x,
        "day_ptr": day_ptr,
        "num_nodes": x.shape[0],
        "split_codes": SPLIT_CODES,
        "day_seconds": DAY_SECONDS,
        "feature_layout": feature_layout(edges),
        "format_version": FORMAT_VERSION,
    }


def main() -> None:
    """Write the TemporalGINE event file from the node and edge Parquet tables."""
    p = argparse.ArgumentParser()
    p.add_argument("--nodes", type=Path, default=NODES_PATH)
    p.add_argument("--edges", type=Path, default=EDGES_PATH)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = p.parse_args()

    nodes, edges = load_tables(args.nodes, args.edges)
    out = build_temporal(nodes, edges)
    # Identifies the edges.parquet build, so scores are joined only across matching builds.
    out["edges_sha256"] = hashlib.sha256(args.edges.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.output)

    ev = out["events"]
    counts = {name: int((ev.split == code).sum()) for name, code in SPLIT_CODES.items()}
    print(f"events={ev.num_events:,}; nodes={out['num_nodes']:,}; msg={tuple(ev.msg.shape)} {ev.msg.dtype}; "
          f"days={len(out['day_ptr']) - 1}")
    print(f"splits: train={counts['train']:,}, val={counts['val']:,}, test={counts['test']:,}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
