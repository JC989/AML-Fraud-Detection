"""End-to-end tests for ml/static-pipeline against docs/CONTRACTS.md."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = REPO_ROOT / "ml" / "static-pipeline"
sys.path.insert(0, str(STATIC_DIR))

import static_train  # noqa: E402
import verify_static  # noqa: E402


def _write_synthetic_csv(path: Path) -> None:
    """Create a multi-day synthetic CSV spanning train, val, and test splits."""
    rows = []
    # 12 train rows (days 0-2), 4 val rows (days 3-4), 4 test rows (days 5-6).
    base_ts = pd.Timestamp("2022-09-01 00:00:00")
    specs = [
        # (day, hour, from_bank, from_acc, to_bank, to_acc, paid, recv, cur_p, cur_r, fmt, y)
        (0, 1, "1", "A", "1", "B", 100.0, 100.0, "USD", "USD", "ACH", 0),
        (0, 2, "1", "B", "2", "C", 200.0, 200.0, "USD", "USD", "Wire", 1),
        (0, 3, "2", "C", "1", "A", 150.0, 140.0, "USD", "EUR", "ACH", 0),
        (0, 4, "1", "A", "1", "A", 50.0, 50.0, "USD", "USD", "ACH", 0),
        (1, 1, "1", "A", "2", "C", 300.0, 300.0, "USD", "USD", "Wire", 0),
        (1, 2, "2", "C", "1", "B", 400.0, 400.0, "EUR", "EUR", "ACH", 1),
        (1, 3, "1", "B", "1", "A", 120.0, 120.0, "USD", "USD", "ACH", 0),
        (1, 4, "1", "A", "1", "B", 220.0, 220.0, "USD", "USD", "Wire", 0),
        (2, 1, "2", "C", "1", "A", 500.0, 500.0, "USD", "USD", "ACH", 0),
        (2, 2, "1", "B", "2", "C", 60.0, 60.0, "USD", "USD", "ACH", 0),
        (2, 3, "1", "A", "2", "C", 90.0, 90.0, "USD", "USD", "Wire", 0),
        (2, 4, "2", "C", "1", "B", 110.0, 110.0, "USD", "USD", "ACH", 0),
        (3, 1, "1", "A", "3", "D", 700.0, 700.0, "USD", "USD", "Wire", 1),
        (3, 2, "3", "D", "1", "B", 80.0, 80.0, "USD", "USD", "ACH", 0),
        (4, 1, "1", "B", "3", "D", 90.0, 90.0, "USD", "USD", "ACH", 0),
        (4, 2, "3", "D", "2", "C", 130.0, 130.0, "USD", "USD", "Wire", 0),
        (5, 1, "1", "A", "4", "E", 800.0, 800.0, "USD", "USD", "Wire", 1),
        (5, 2, "4", "E", "1", "B", 40.0, 40.0, "USD", "USD", "ACH", 0),
        (6, 1, "2", "C", "4", "E", 250.0, 250.0, "USD", "USD", "ACH", 0),
        (6, 2, "4", "E", "1", "A", 350.0, 350.0, "USD", "USD", "Wire", 0),
    ]
    for day, hour, fb, fa, tb, ta, paid, recv, cp, cr, fmt, y in specs:
        ts = (base_ts + pd.Timedelta(days=day, hours=hour)).strftime("%Y/%m/%d %H:%M")
        rows.append({
            "Timestamp": ts,
            "From Bank": fb,
            "Account": fa,
            "To Bank": tb,
            "Account_1": ta,
            "Amount Received": recv,
            "Receiving Currency": cr,
            "Amount Paid": paid,
            "Payment Currency": cp,
            "Payment Format": fmt,
            "Is Laundering": y,
        })
    pd.DataFrame(rows).to_csv(path, index=False)


def _run_pipeline(tmp_path: Path) -> tuple[Path, Path]:
    raw_csv = tmp_path / "raw.csv"
    clean_parquet = tmp_path / "parquet" / "clean_tx.parquet"
    preproc_dir = tmp_path / "parquet"
    static_dir = tmp_path / "static"
    _write_synthetic_csv(raw_csv)

    subprocess.run(
        [sys.executable, str(STATIC_DIR / "01_ingest_clean.py"), "--raw", str(raw_csv), "--output", str(clean_parquet)],
        check=True,
    )
    subprocess.run(
        [
            sys.executable, str(STATIC_DIR / "02_build_graph.py"),
            "--clean", str(clean_parquet),
            "--output-dir", str(preproc_dir),
            "--dataset", "synthetic-test",
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable, str(STATIC_DIR / "03_build_static.py"),
            "--nodes", str(preproc_dir / "nodes.parquet"),
            "--edges", str(preproc_dir / "edges.parquet"),
            "--output-dir", str(static_dir),
        ],
        check=True,
    )
    return preproc_dir, static_dir


def test_static_pipeline_artifacts_and_causal_rules(tmp_path: Path) -> None:
    preproc_dir, static_dir = _run_pipeline(tmp_path)

    # Verify preprocessing outputs required by contracts.md §2 & §7.
    cat_maps = json.loads((preproc_dir / "categorical_maps.json").read_text())
    assert cat_maps["payment_format"] == {"ACH": 0, "Wire": 1}
    assert cat_maps["currency"] == {"EUR": 0, "USD": 1}
    assert cat_maps["receiving_currency"] == {"EUR": 0, "USD": 1}

    scalers = json.loads((preproc_dir / "feature_scalers.json").read_text())
    assert scalers["fit_split"] == "train"
    assert len(scalers["node_mean"]) == len(scalers["node_feature_cols"])
    assert len(scalers["edge_mean"]) == len(scalers["edge_continuous_cols"])

    manifest = json.loads((preproc_dir / "manifest.json").read_text())
    assert manifest["dataset"] == "synthetic-test"
    assert manifest["causal_rule_version"] == "causal-day-v1"

    # Run official static verifier across train/val/test.pt.
    verify_static.verify_preprocessing(preproc_dir)
    for split in ("train", "val", "test"):
        verify_static.verify_split_artifact(static_dir / f"{split}.pt", split)

    # Specifically assert test day 5 includes BOTH train (code 0) and val (code 1) message edges.
    test_art = torch.load(static_dir / "test.pt", map_location="cpu", weights_only=False)
    day5 = next(w for w in test_art["windows"] if w["day"] == 5)
    msg_splits = test_art["split_code"][:day5["message_end"]]
    assert bool(torch.any(msg_splits == 0))
    assert bool(torch.any(msg_splits == 1))
    assert not bool(torch.any(msg_splits == 2))


def test_verifier_rejects_same_day_leakage(tmp_path: Path) -> None:
    _, static_dir = _run_pipeline(tmp_path)
    val_path = static_dir / "val.pt"
    val_art = torch.load(val_path, map_location="cpu", weights_only=False)
    val_art["windows"][0]["message_end"] = val_art["windows"][0]["target_end"]
    torch.save(val_art, val_path)
    with pytest.raises(AssertionError, match="causal violation"):
        verify_static.verify_split_artifact(val_path, "val")


@pytest.mark.parametrize("kind", ["graphsage", "gat"])
def test_train_one_produces_contract_compliant_package(tmp_path: Path, kind: str) -> None:
    preproc_dir, static_dir = _run_pipeline(tmp_path)
    out_dir = tmp_path / "artifacts"
    args = SimpleNamespace(
        data_dir=static_dir,
        preprocessing_dir=preproc_dir,
        dataset="synthetic-test",
        output_dir=out_dir,
        seed=0,
        epochs=2,
        patience=2,
        hidden=16,
        heads=4,
        lr=1e-3,
        weight_decay=1e-4,
        device="cpu",
    )
    run_dir = static_train.train_one(kind, args)

    expected_files = {
        "checkpoint.pt",
        "threshold.json",
        "config.yaml",
        "metrics.json",
        "run.json",
        "train.log",
        "feature_scalers.json",
        "categorical_maps.json",
        "manifest.json",
        "version.json",
    }
    assert expected_files.issubset({p.name for p in run_dir.iterdir()})

    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert "train" in metrics and "suspicious_rate" in metrics["train"]
    assert "validation" in metrics and "test" in metrics
    assert metrics["test"]["f1_optimal_threshold"] == metrics["validation"]["f1_optimal_threshold"]

    run_meta = json.loads((run_dir / "run.json").read_text())
    assert run_meta["dataset"] == "synthetic-test"
    assert "git_commit" in run_meta
    assert "torch_geometric" in run_meta["library_versions"]
    assert "nondeterministic_ops" in run_meta

    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert "feature_settings" in cfg
    assert "node_feature_cols" in cfg["feature_settings"]

    version = json.loads((run_dir / "version.json").read_text())
    assert version["model_family"] == "static_gnn"
    assert version["training_dataset"] == "synthetic-test"


def test_aggregate_runs_computes_mean_and_std(tmp_path: Path) -> None:
    preproc_dir, static_dir = _run_pipeline(tmp_path)
    out_dir = tmp_path / "artifacts"
    for seed in (0, 1):
        args = SimpleNamespace(
            data_dir=static_dir,
            preprocessing_dir=preproc_dir,
            dataset="synthetic-test",
            output_dir=out_dir,
            seed=seed,
            epochs=2,
            patience=2,
            hidden=16,
            heads=4,
            lr=1e-3,
            weight_decay=1e-4,
            device="cpu",
        )
        static_train.train_one("graphsage", args)

    subprocess.run(
        [
            sys.executable, str(STATIC_DIR / "aggregate_runs.py"),
            "--output-dir", str(out_dir),
            "--model-family", "graphsage",
            "--seeds", "0", "1",
        ],
        check=True,
    )
    summary = json.loads((out_dir / "graphsage-summary" / "metrics.json").read_text())
    assert summary["seeds"] == [0, 1]
    assert set(summary["per_seed"].keys()) == {"0", "1"}
    assert "mean" in summary["test_pr_auc"] and "std" in summary["test_pr_auc"]
    assert "mean" in summary["test_precision_at_budget"]
    assert "mean" in summary["test_recall_at_budget"]
