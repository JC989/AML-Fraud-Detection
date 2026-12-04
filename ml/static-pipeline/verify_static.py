"""Verify static-pipeline preprocessing outputs and causal day windows."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ml.config import NODE_FEATURE_COLS


SPLIT_CODE = {"train": 0, "val": 1, "test": 2}


def require(ok: bool, message: str) -> None:
    if not ok:
        raise AssertionError(message)


def verify_preprocessing(preprocessing_dir: Path) -> None:
    for name in ("feature_scalers.json", "categorical_maps.json", "manifest.json"):
        path = preprocessing_dir / name
        require(path.exists(), f"Missing preprocessing artifact: {path}")

    scalers = json.loads((preprocessing_dir / "feature_scalers.json").read_text())
    require(scalers.get("fit_split") == "train", "feature_scalers.json must be fit on train")
    require(scalers.get("node_feature_cols") == list(NODE_FEATURE_COLS), "node_feature_cols mismatch in feature_scalers.json")
    require(len(scalers.get("node_mean", [])) == len(NODE_FEATURE_COLS), "node_mean length mismatch")
    require(len(scalers.get("node_scale", [])) == len(NODE_FEATURE_COLS), "node_scale length mismatch")

    cat_maps = json.loads((preprocessing_dir / "categorical_maps.json").read_text())
    for key in ("payment_format", "currency", "receiving_currency"):
        require(isinstance(cat_maps.get(key), dict) and len(cat_maps[key]) > 0, f"Invalid categorical map for {key}")

    manifest = json.loads((preprocessing_dir / "manifest.json").read_text())
    require(manifest.get("causal_rule_version") == "causal-day-v1", "Unexpected causal_rule_version in manifest.json")
    print(f"[PASS] preprocessing package files verified in {preprocessing_dir}")


def verify_split_artifact(path: Path, expected_split: str) -> dict:
    require(path.exists(), f"Missing static artifact: {path}")
    artifact = torch.load(path, map_location="cpu", weights_only=False)
    require(artifact.get("format") == "static-gnn-causal-v2", f"{path}: expected format static-gnn-causal-v2")
    require(artifact.get("split") == expected_split, f"{path}: split mismatch")
    x = artifact["x"]
    require(x.dtype == torch.float32 and x.ndim == 2 and bool(torch.isfinite(x).all()), f"{path}: invalid node features")
    edge_index = artifact["edge_index"]
    edge_attr = artifact["edge_attr"]
    edge_id = artifact["edge_id"]
    edge_day = artifact["edge_day"]
    split_code = artifact["split_code"]
    y = artifact["y"]
    n_nodes = x.shape[0]
    n_edges = edge_index.shape[1]
    require(edge_index.dtype == torch.int64 and edge_index.shape == (2, n_edges), f"{path}: invalid edge_index")
    require(int(edge_index.min()) >= 0 and int(edge_index.max()) < n_nodes, f"{path}: orphan endpoints")
    require(edge_attr.dtype == torch.float32 and edge_attr.shape[0] == n_edges and bool(torch.isfinite(edge_attr).all()), f"{path}: invalid edge_attr")
    require(edge_id.shape == (n_edges,) and edge_day.shape == (n_edges,) and split_code.shape == (n_edges,), f"{path}: invalid edge metadata")
    require(bool(torch.all((y == 0) | (y == 1))), f"{path}: non-binary labels")

    windows = artifact.get("windows", [])
    require(len(windows) > 0, f"{path}: empty windows list")
    expected_code = SPLIT_CODE[expected_split]
    seen_targets = 0
    prev_day = None
    saw_val_in_test_message = False

    for w in windows:
        day = int(w["day"])
        require(w["split"] == expected_split, f"{path}: window split mismatch")
        if prev_day is not None:
            require(day > prev_day, f"{path}: non-increasing window days {prev_day} -> {day}")
        prev_day = day

        msg_end = int(w["message_end"])
        tgt_start, tgt_end = int(w["target_start"]), int(w["target_end"])
        require(0 <= msg_end <= n_edges, f"{path}: invalid message_end")
        require(0 <= tgt_start < tgt_end <= n_edges, f"{path}: invalid target slice")

        tgt_days = edge_day[tgt_start:tgt_end]
        tgt_splits = split_code[tgt_start:tgt_end]
        require(bool(torch.all(tgt_days == day)), f"{path}: target day mismatch on day {day}")
        require(bool(torch.all(tgt_splits == expected_code)), f"{path}: target split mismatch on day {day}")
        seen_targets += tgt_end - tgt_start

        msg_days = edge_day[:msg_end]
        msg_splits = split_code[:msg_end]
        if expected_split == "train":
            require(bool(torch.all(msg_splits == SPLIT_CODE["train"])), f"{path}: non-train message edge in train")
        else:
            require(bool(torch.all(msg_days < day)), f"{path}: causal violation (message edge_day >= {day})")
            if expected_split == "val":
                require(bool(torch.all((msg_splits == 0) | (msg_splits == 1))), f"{path}: test edge leaked into val")
            elif expected_split == "test":
                if bool(torch.any(msg_splits == SPLIT_CODE["val"])):
                    saw_val_in_test_message = True

    require(seen_targets == int((split_code == expected_code).sum().item()), f"{path}: target windows do not cover all {expected_split} edges")
    if expected_split == "test" and bool(torch.any(split_code == SPLIT_CODE["val"])):
        require(saw_val_in_test_message, f"{path}: validation edges were excluded from test message passing")

    print(f"[PASS] {path.name}: {len(windows)} windows, {seen_targets:,} target edges, causal boundaries verified")
    return {"windows": len(windows), "targets": seen_targets, "edges": n_edges}


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify static GNN preprocessing and causal window artifacts")
    parser.add_argument("--data-dir", type=Path, default=Path("data/static-pipeline"))
    parser.add_argument("--preprocessing-dir", type=Path, default=Path("data/parquet"))
    args = parser.parse_args()
    verify_preprocessing(args.preprocessing_dir)
    for split in ("train", "val", "test"):
        verify_split_artifact(args.data_dir / f"{split}.pt", split)
    print("=== ALL STATIC PIPELINE CHECKS PASSED ===")


if __name__ == "__main__":
    main()
