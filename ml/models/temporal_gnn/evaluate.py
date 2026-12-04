"""Evaluate trained TemporalGINE runs and turn them into model packages.

For each run folder written by train.py, this script:

1. checks that the event file is the one the run was trained on;
2. scores validation day by day, sets the alert-budget threshold on it, and
   writes the validation report (docs/CONTRACTS.md, section 5);
3. with ``--test`` only, scores the test split once with that threshold.
   Test is evaluated once per trained model after the configuration is fixed,
   so a run whose test split was already scored is refused;
4. writes per-transaction scores for the dashboard, and the package files
   from section 7 (version.json, plus the scalers, category maps, and manifest
   copied from ``--preprocessing-dir`` after checking they match the model's
   feature layout).

With several runs, it also writes a mean and standard deviation summary.

Usage::

    python -m ml.models.temporal_gnn.evaluate runs/HI-Small_* --preprocessing-dir <dir>
    python -m ml.models.temporal_gnn.evaluate runs/HI-Small_* --preprocessing-dir <dir> --test
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import torch

from ml.eval import metrics
from ml.models.temporal_gnn import stream
from ml.models.temporal_gnn.model import EventHistory, load_checkpoint
from ml.models.temporal_gnn.train import DEFAULT_EVENTS, KNOWN_LIMITATIONS, sha256_file

PACKAGE_COPIES = ("feature_scalers.json", "categorical_maps.json", "manifest.json")
DEFAULT_EDGE_CHUNK = 1_000_000


def check_preprocessing(pre_dir: Path, layout: dict) -> None:
    """Refuse scalers or category maps that do not describe the model's inputs."""
    missing = [name for name in PACKAGE_COPIES if not (pre_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"{pre_dir}: missing {missing}")
    scalers = json.loads((pre_dir / "feature_scalers.json").read_text())
    if scalers.get("node_feature_cols") != layout["node"] or scalers.get("edge_continuous_cols") != layout["edge_continuous"]:
        raise ValueError(f"{pre_dir}/feature_scalers.json: columns differ from the model's feature layout")
    maps = json.loads((pre_dir / "categorical_maps.json").read_text())
    for col, width in layout["edge_categorical"]:
        vocab = maps[maps["columns"][col]]
        if len(vocab) != width or sorted(vocab.values()) != list(range(width)):
            raise ValueError(f"{pre_dir}/categorical_maps.json: '{col}' has {len(vocab)} categories, model expects {width}")


@torch.no_grad()
def score_split(net, data: dict, x, phase: str, chunk: int) -> dict:
    """Probabilities, labels, days, and edge IDs for one split, scored causally day by day."""
    history, out = EventHistory(), {"logits": [], "y": [], "day": [], "edge_id": []}
    events = data["events"]
    for step in stream.iter_days(data, phase, history):
        h = net.encode(x, history, step.day * data["day_seconds"], edge_chunk_size=chunk)
        out["logits"].append(net.score(h, step.targets).double().cpu())
        out["y"].append(events.y[step.target_index])
        out["day"].append(events.day[step.target_index])
        out["edge_id"].append(events.edge_id[step.target_index])
    cols = {k: torch.cat(v).numpy() for k, v in out.items()}
    cols["prob"] = metrics.sigmoid(cols.pop("logits"))
    return cols


def write_scores(path: Path, cols: dict, split: str, threshold: float) -> None:
    """Per-transaction scores for the dashboard; join to edges.parquet on edge_id."""
    frame = pd.DataFrame({
        "edge_id": cols["edge_id"], "day": cols["day"], "split": split,
        "score": cols["prob"], "flagged": cols["prob"] >= threshold,
    })
    con = duckdb.connect()
    con.register("scores", frame)
    con.execute(f"COPY scores TO '{path.resolve()}' (FORMAT PARQUET)")


def evaluate_run(run_dir: Path, data: dict, events_sha: str, pre_dir: Path, test: bool,
                 device: torch.device, chunk: int) -> dict:
    run = json.loads((run_dir / "run.json").read_text())
    if run["events_sha256"] != events_sha:
        raise ValueError(f"{run_dir}: event file differs from the one this run was trained on")
    metrics_path = run_dir / "metrics.json"
    previous = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    # Once test is scored the run is final: no second test evaluation, and no
    # validation-only rerun that would overwrite the recorded test results.
    if previous.get("test") is not None or (run_dir / "scores_test.parquet").exists():
        raise ValueError(f"{run_dir}: test was already evaluated; this run is final")

    layout = data["feature_layout"]
    check_preprocessing(pre_dir, layout)
    net, ckpt = load_checkpoint(run_dir / "checkpoint.pt", layout, device)
    x = data["x"].to(device)

    val = score_split(net, data, x, "val", chunk)
    threshold = metrics.threshold_at_budget(val["prob"])
    val_report = metrics.report(val["y"], val["prob"], val["day"], threshold)
    write_scores(run_dir / "scores_val.parquet", val, "val", threshold)

    events, code = data["events"], data["split_codes"]["train"]
    y_train = events.y[events.split == code]
    result = {
        "model_family": "temporal_gnn",
        "seed": run["seed"],
        "best_epoch": ckpt.get("epoch"),
        "train": {"transactions": len(y_train), "positives": int(y_train.sum()),
                  "suspicious_rate": float(y_train.mean())},
        "validation": val_report,
        "test": None,
        "best_validation_pr_auc": val_report["pr_auc"],
        "known_limitations": KNOWN_LIMITATIONS,
    }
    if test:
        tst = score_split(net, data, x, "test", chunk)
        result["test"] = metrics.report(tst["y"], tst["prob"], tst["day"], threshold,
                                        f1_cutoff=val_report["f1_optimal_threshold"])
        result["score_distribution_shift"] = {
            key + "_delta": result["test"]["score_distribution"][key] - val_report["score_distribution"][key]
            for key in ("mean", "std")
        }
        write_scores(run_dir / "scores_test.parquet", tst, "test", threshold)
    else:
        result["test_note"] = "not evaluated yet; run evaluate.py --test once the configuration is fixed"

    metrics_path.write_text(json.dumps(result, indent=2) + "\n")
    (run_dir / "threshold.json").write_text(json.dumps({
        "threshold": threshold,
        "method": "validation-alert-budget",
        "alert_rate": metrics.ALERT_BUDGET,
        "validation_f1_optimal_threshold": val_report["f1_optimal_threshold"],
    }, indent=2) + "\n")
    (run_dir / "version.json").write_text(json.dumps({
        "model_version": f"temporal-gine-seed-{run['seed']}",
        "source_run_id": run["run_id"],
        "training_dataset": run["dataset"],
        "model_family": "temporal_gnn",
    }, indent=2) + "\n")
    for name in PACKAGE_COPIES:
        shutil.copyfile(pre_dir / name, run_dir / name)
    return result


def write_summary(path: Path, results: list[dict]) -> None:
    """Mean and standard deviation across seeds, in the static GNN summary layout."""
    tested = all(r["test"] is not None for r in results)
    summary = {
        "model_family": "temporal_gnn",
        "seeds": [r["seed"] for r in results],
        "validation_pr_auc": metrics.summarize([r["validation"]["pr_auc"] for r in results]),
        "test_pr_auc": metrics.summarize([r["test"]["pr_auc"] for r in results]) if tested else None,
        "test_precision_at_budget": metrics.summarize([r["test"]["precision_at_budget"] for r in results]) if tested else None,
        "test_recall_at_budget": metrics.summarize([r["test"]["recall_at_budget"] for r in results]) if tested else None,
        "per_seed": {str(r["seed"]): r for r in results},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n")


def main(argv: list[str] | None = None) -> list[dict]:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("runs", type=Path, nargs="+", help="run folders written by train.py")
    p.add_argument("--preprocessing-dir", type=Path, required=True,
                   help="folder with feature_scalers.json, categorical_maps.json, manifest.json")
    p.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    p.add_argument("--test", action="store_true", help="also score the test split (once per run)")
    p.add_argument("--summary", type=Path, help="defaults to <parent of first run>/temporal-gine-summary/metrics.json")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    p.add_argument("--edge-chunk-size", type=int, default=DEFAULT_EDGE_CHUNK)
    args = p.parse_args(argv)

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    torch.use_deterministic_algorithms(True, warn_only=True)
    data = stream.load_events(args.events)
    if data.get("feature_layout") is None:
        raise ValueError(f"{args.events}: no feature_layout; rerun 03b_to_temporal.py")
    events_sha = sha256_file(args.events)

    results = []
    for run_dir in args.runs:
        result = evaluate_run(run_dir, data, events_sha, args.preprocessing_dir, args.test, device,
                              args.edge_chunk_size)
        results.append(result)
        line = f"{run_dir.name}: val_pr_auc={result['validation']['pr_auc']:.5f}"
        if result["test"] is not None:
            line += f" test_pr_auc={result['test']['pr_auc']:.5f}"
        print(line)
    if len(results) > 1:
        summary = args.summary or args.runs[0].parent / "temporal-gine-summary" / "metrics.json"
        write_summary(summary, results)
        print(f"wrote {summary}")
    return results


if __name__ == "__main__":
    main()
