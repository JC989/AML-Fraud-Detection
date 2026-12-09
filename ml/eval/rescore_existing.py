"""Rescore existing static-GNN and GBT packages on the canonical edge IDs.

This utility never trains or rebuilds graph artifacts.  It consumes the already
materialized causal static windows and GBT feature tables, both derived from
the canonical data/parquet/edges.parquet.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def load_static_train_module():
    path = ROOT / "ml/static-pipeline/static_train.py"
    spec = importlib.util.spec_from_file_location("static_train_for_rescore", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def write_scores(path: Path, edge_id, day, split: str, scores, threshold: float) -> None:
    frame = pd.DataFrame({
        "edge_id": np.asarray(edge_id, dtype=np.int64),
        "day": np.asarray(day, dtype=np.int64),
        "split": np.full(len(scores), split, dtype=object),
        "score": np.asarray(scores, dtype=np.float32),
        "flagged": np.asarray(scores >= threshold, dtype=bool),
    }).sort_values("edge_id", kind="mergesort")
    frame = frame[["edge_id", "day", "split", "score", "flagged"]]
    frame.to_parquet(path, index=False)


def static_scores(run: Path, family: str, artifact_path: Path, split: str, mod):
    artifact = mod.load_artifact(artifact_path, torch.device("cpu"))
    ckpt = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=False)
    model = mod.StaticModel(family, int(ckpt["input_dim"]), int(ckpt["edge_dim"]),
                            int(ckpt["hidden"]), int(ckpt["heads"]))
    model.load_state_dict(ckpt["model"])
    model.eval()
    ids, days, scores = [], [], []
    with torch.no_grad():
        for window in mod.iter_windows(artifact):
            logits = model(window)
            ids.extend(window["target_edge_id"].numpy())
            days.extend([int(window["day"])] * len(logits))
            scores.extend(mod.sigmoid(logits.numpy()))
    threshold = json.loads((run / "threshold.json").read_text())["threshold"]
    return np.asarray(ids), np.asarray(days), np.asarray(scores), float(threshold)


def main() -> None:
    edges = ROOT / "data/parquet/edges.parquet"
    print("canonical_edges", edges)
    print("canonical_sha256", hashlib.sha256(edges.read_bytes()).hexdigest())
    mod = load_static_train_module()
    created = []

    for family in ("graphsage", "gat"):
        for seed in range(5):
            run = ROOT / f"artifacts/static/{family}-seed-{seed}"
            for split in ("val", "test"):
                ids, days, scores, threshold = static_scores(
                    run, family, ROOT / f"data/static-pipeline/{split}.pt", split, mod)
                out = run / f"scores_{split}.parquet"
                write_scores(out, ids, days, split, scores, threshold)
                created.append(out)

    # Import the GBT feature definitions without importing its CLI entry point.
    gbt_path = ROOT / "ml/gbt-pipeline/train_gbt.py"
    spec = importlib.util.spec_from_file_location("train_gbt_for_rescore", gbt_path)
    gbt = importlib.util.module_from_spec(spec); assert spec.loader is not None; spec.loader.exec_module(gbt)
    cat_maps = json.loads((ROOT / "data/parquet/categorical_maps.json").read_text())
    for seed in range(5):
        run = ROOT / f"artifacts/gbt/gbt-seed-{seed}"
        booster = xgb.Booster(); booster.load_model(str(run / "model.ubj"))
        threshold = json.loads((run / "threshold.json").read_text())["threshold"]
        best_iteration = int(yaml.safe_load((run / "config.yaml").read_text())["best_iteration"])
        for split in ("val", "test"):
            table = ROOT / f"data/gbt-pipeline/{split}.parquet"
            cols = ["edge_id", "edge_day", *gbt.FEATURE_COLS]
            with duckdb.connect() as con:
                df = con.execute(f"SELECT {', '.join(cols)} FROM read_parquet(?) ORDER BY edge_day, edge_id", [str(table)]).df()
            ids = df.pop("edge_id").to_numpy(np.int64); days = df.pop("edge_day").to_numpy(np.int64)
            for col in gbt.EDGE_CATEGORICAL_COLS:
                df[col] = pd.Categorical(df[col].astype(np.int64), categories=list(range(len(cat_maps[gbt.CAT_MAP_KEYS[col]]))))
            for col in gbt.FEATURE_COLS:
                if col not in gbt.EDGE_CATEGORICAL_COLS: df[col] = df[col].astype(np.float32)
            dmat = xgb.DMatrix(df, enable_categorical=True, feature_names=gbt.FEATURE_COLS)
            scores = 1.0 / (1.0 + np.exp(-np.clip(booster.predict(dmat, output_margin=True, iteration_range=(0, best_iteration + 1)), -80, 80)))
            out = run / f"scores_{split}.parquet"; write_scores(out, ids, days, split, scores, threshold); created.append(out)
    print("created", len(created), "score files")


if __name__ == "__main__": main()
