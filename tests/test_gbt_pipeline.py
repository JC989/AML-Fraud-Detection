"""End-to-end tests for ml/gbt-pipeline against docs/CONTRACTS.md."""
from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = REPO_ROOT / "ml" / "static-pipeline"
GBT_DIR = REPO_ROOT / "ml" / "gbt-pipeline"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(GBT_DIR))

from ml.config import EDGE_CATEGORICAL_COLS, EDGE_CONTINUOUS_COLS, NODE_FEATURE_COLS  # noqa: E402
import verify_gbt  # noqa: E402

# Load 01_build_gbt_tables dynamically because its filename starts with digits.
_build_spec = importlib.util.spec_from_file_location("build_gbt_tables", GBT_DIR / "01_build_gbt_tables.py")
assert _build_spec and _build_spec.loader
build_gbt_tables = importlib.util.module_from_spec(_build_spec)
_build_spec.loader.exec_module(build_gbt_tables)


def _write_synthetic_csv(path: Path) -> None:
    """Create a multi-day synthetic CSV spanning train, val, and test splits."""
    rows = []
    # 12 train rows (days 0-2), 4 val rows (days 3-4), 4 test rows (days 5-6).
    # Includes a self-loop on day 0, cross-currency/cross-bank transfers, multiple
    # same-day transactions for (1, "A") on day 1, and a cold-start account (4, "E")
    # on day 5 to exercise every causal boundary rule.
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
    """Run static stages 1-2 followed by GBT table generation on synthetic data."""
    raw_csv = tmp_path / "raw.csv"
    clean_parquet = tmp_path / "parquet" / "clean_tx.parquet"
    preproc_dir = tmp_path / "parquet"
    gbt_dir = tmp_path / "gbt"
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
            sys.executable, str(GBT_DIR / "01_build_gbt_tables.py"),
            "--edges", str(preproc_dir / "edges.parquet"),
            "--preprocessing-dir", str(preproc_dir),
            "--output-dir", str(gbt_dir),
        ],
        check=True,
    )
    return preproc_dir, gbt_dir


def test_causal_historical_features_and_schema(tmp_path: Path) -> None:
    """Verify causal historical features strictly reflect event_day < d and exclude raw Timestamp/labels."""
    preproc_dir, gbt_dir = _run_pipeline(tmp_path)

    verify_gbt.verify_all(gbt_dir, preproc_dir)

    con = duckdb.connect()
    train_df = con.execute("SELECT * FROM read_parquet(?)", [str(gbt_dir / "train.parquet")]).df()
    val_df = con.execute("SELECT * FROM read_parquet(?)", [str(gbt_dir / "val.parquet")]).df()
    test_df = con.execute("SELECT * FROM read_parquet(?)", [str(gbt_dir / "test.parquet")]).df()

    expected_cols = ["edge_id", "edge_day", "y", *build_gbt_tables.FEATURE_COLS]
    assert list(train_df.columns) == expected_cols
    assert "Timestamp" not in train_df.columns
    assert "is_laundering" not in train_df.columns
    assert len(train_df) == 12 and len(val_df) == 4 and len(test_df) == 4

    # Day-0 rows must have exact zero for every historical feature.
    hist_cols = [f"src_{c}" for c in NODE_FEATURE_COLS] + [f"dst_{c}" for c in NODE_FEATURE_COLS]
    day0 = train_df[train_df["edge_day"] == 0]
    assert len(day0) == 4
    assert (day0[hist_cols].to_numpy() == 0.0).all()

    # Check day-1 rows for (1, "A"): on day 0, (1, "A") sent twice (100 to B, 50 to A) and received twice (150 from C, 50 from A).
    # Importantly, both day-1 outgoing transactions of (1, "A") (at hours 1 and 4) must see ONLY day-0 activity (out_degree=2),
    # confirming zero same-day leakage between hour 1 and hour 4 on day 1.
    day1_a_rows = train_df[(train_df["edge_day"] == 1) & (np.isclose(train_df["log_amount"], math.log1p(300.0)) | np.isclose(train_df["log_amount"], math.log1p(220.0)))]
    assert len(day1_a_rows) == 2
    assert (day1_a_rows["src_out_degree"] == 2.0).all()
    assert (day1_a_rows["src_in_degree"] == 2.0).all()
    assert (day1_a_rows["src_unique_counterparties"] == 2.0).all()  # B and A
    assert (day1_a_rows["src_self_loop_ratio"] == 0.5).all()
    assert (day1_a_rows["src_active_days_out"] == 1.0).all()
    assert (day1_a_rows["src_max_daily_out"] == 2.0).all()
    expected_sum_sent = math.log1p(100.0) + math.log1p(50.0)
    assert np.allclose(day1_a_rows["src_sum_log_sent"], expected_sum_sent, atol=1e-5)

    # Check test day-5 transaction from (1, "A") -> (4, "E"):
    # (1, "A") sent on days 0 (2), 1 (2), 2 (1), 3 (1) = 6 outgoing edges across 4 active days.
    # (4, "E") is cold-start on day 5 hour 1, so dst_* must all be zero even though (4, "E") sends later on day 5!
    test_day5_ae = test_df[(test_df["edge_day"] == 5) & np.isclose(test_df["log_amount"], math.log1p(800.0))]
    assert len(test_day5_ae) == 1
    assert float(test_day5_ae["src_out_degree"].iloc[0]) == 6.0
    assert float(test_day5_ae["src_active_days_out"].iloc[0]) == 4.0
    dst_cols = [f"dst_{c}" for c in NODE_FEATURE_COLS]
    assert (test_day5_ae[dst_cols].to_numpy() == 0.0).all()


def test_verifier_rejects_same_day_and_future_leakage(tmp_path: Path) -> None:
    """Ensure verify_gbt.py catches any historical count that exceeds prior-day edges."""
    preproc_dir, gbt_dir = _run_pipeline(tmp_path)
    val_path = gbt_dir / "val.parquet"
    con = duckdb.connect()
    val_df = con.execute("SELECT * FROM read_parquet(?)", [str(val_path)]).df()

    # Inject same-day/future leakage into a validation row's src_out_degree.
    leaked = val_df.copy()
    leaked.loc[0, "src_out_degree"] = leaked.loc[0, "src_out_degree"] + 1.0
    con.register("leaked_df", leaked)
    con.execute(f"COPY leaked_df TO '{val_path.resolve()}' (FORMAT PARQUET)")

    with pytest.raises(AssertionError, match="causal violation"):
        verify_gbt.verify_all(gbt_dir, preproc_dir)


def test_verifier_rejects_nonzero_day0(tmp_path: Path) -> None:
    """Ensure verify_gbt.py rejects any day-0 row with non-zero historical activity."""
    preproc_dir, gbt_dir = _run_pipeline(tmp_path)
    train_path = gbt_dir / "train.parquet"
    con = duckdb.connect()
    train_df = con.execute("SELECT * FROM read_parquet(?)", [str(train_path)]).df()

    bad = train_df.copy()
    day0_idx = bad.index[bad["edge_day"] == 0][0]
    bad.loc[day0_idx, "src_out_degree"] = 1.0
    con.register("bad_df", bad)
    con.execute(f"COPY bad_df TO '{train_path.resolve()}' (FORMAT PARQUET)")

    with pytest.raises(AssertionError, match="day-0"):
        verify_gbt.verify_all(gbt_dir, preproc_dir)


def _run_train_cli(
    gbt_dir: Path,
    preproc_dir: Path,
    out_dir: Path,
    seed: int = 0,
    n_estimators: int = 20,
    check: bool = True,
) -> subprocess.CompletedProcess:
    """Invoke train_gbt.py in a subprocess to test CLI args and isolate OpenMP runtimes."""
    return subprocess.run(
        [
            sys.executable, str(GBT_DIR / "train_gbt.py"),
            "--data-dir", str(gbt_dir),
            "--preprocessing-dir", str(preproc_dir),
            "--dataset", "synthetic-test",
            "--output-dir", str(out_dir),
            "--seed", str(seed),
            "--n-estimators", str(n_estimators),
            "--early-stopping-rounds", "5",
            "--max-depth", "3",
            "--learning-rate", "0.1",
            "--subsample", "0.8",
            "--colsample-bytree", "0.8",
            "--device", "cpu",
        ],
        check=check,
        capture_output=True,
        text=True,
    )


def test_train_gbt_fails_without_preprocessing_json(tmp_path: Path) -> None:
    """Confirm train_gbt.py fails fast before training if a §7 preprocessing JSON is missing."""
    preproc_dir, gbt_dir = _run_pipeline(tmp_path)
    (preproc_dir / "manifest.json").unlink()
    proc = _run_train_cli(gbt_dir, preproc_dir, tmp_path / "artifacts", seed=0, n_estimators=10, check=False)
    assert proc.returncode != 0
    assert "manifest.json" in proc.stderr


def test_train_gbt_produces_contract_compliant_package_and_logits(tmp_path: Path) -> None:
    """Verify full §6/§7 output package, frozen val thresholds, and raw log-odds inference."""
    preproc_dir, gbt_dir = _run_pipeline(tmp_path)
    out_dir = tmp_path / "artifacts"
    _run_train_cli(gbt_dir, preproc_dir, out_dir, seed=0, n_estimators=20)
    run_dir = out_dir / "gbt-seed-0"

    expected_files = {
        "checkpoint.pt",
        "model.ubj",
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
    assert "best_validation_pr_auc" in metrics
    assert "score_distribution_shift" in metrics
    assert metrics["test"]["f1_optimal_threshold"] == metrics["validation"]["f1_optimal_threshold"]

    run_meta = json.loads((run_dir / "run.json").read_text())
    assert run_meta["dataset"] == "synthetic-test"
    assert run_meta["model_family"] == "gbt"
    assert run_meta["causal_rule"] == "causal-day-v1"
    assert "git_commit" in run_meta
    assert "xgboost" in run_meta["library_versions"]

    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert cfg["feature_settings"]["day_seconds"] == 86400
    assert cfg["feature_settings"]["categorical_handling"] == "enable_categorical"
    assert cfg["feature_settings"]["edge_continuous_cols"] == list(EDGE_CONTINUOUS_COLS)
    assert cfg["feature_settings"]["edge_categorical_cols"] == list(EDGE_CATEGORICAL_COLS)

    version = json.loads((run_dir / "version.json").read_text())
    assert version["model_family"] == "gbt"
    assert version["training_dataset"] == "synthetic-test"

    log_text = (run_dir / "train.log").read_text()
    assert "val_pr_auc=" in log_text and "done " in log_text

    # Verify deterministic booster loading and raw log-odds output (margin vs sigmoid) in an isolated process.
    verify_script = (
        "import json, sys, numpy as np\n"
        f"sys.path.insert(0, {str(GBT_DIR)!r})\n"
        "import train_gbt\n"
        f"from pathlib import Path\n"
        f"run_dir = Path({str(run_dir)!r})\n"
        f"test_pq = Path({str(gbt_dir / 'test.parquet')!r})\n"
        "cat_maps = json.loads((run_dir / 'categorical_maps.json').read_text())\n"
        "dtest, _, _ = train_gbt.build_dmatrix(test_pq, cat_maps)\n"
        "booster = train_gbt.load_booster(run_dir)\n"
        "raw_logits = booster.predict(dtest, output_margin=True)\n"
        "probs = booster.predict(dtest, output_margin=False)\n"
        "assert np.all(np.isfinite(raw_logits))\n"
        "assert np.allclose(train_gbt.sigmoid(raw_logits), probs, atol=1e-6)\n"
    )
    subprocess.run([sys.executable, "-c", verify_script], check=True)


def test_aggregate_runs_computes_mean_and_std(tmp_path: Path) -> None:
    """Verify aggregate_runs.py computes cross-seed mean/std and preserves per-seed metrics."""
    preproc_dir, gbt_dir = _run_pipeline(tmp_path)
    out_dir = tmp_path / "artifacts"
    for seed in (0, 1):
        _run_train_cli(gbt_dir, preproc_dir, out_dir, seed=seed, n_estimators=15)

    subprocess.run(
        [
            sys.executable, str(GBT_DIR / "aggregate_runs.py"),
            "--output-dir", str(out_dir),
            "--model-family", "gbt",
            "--seeds", "0", "1",
        ],
        check=True,
    )
    summary = json.loads((out_dir / "gbt-summary" / "metrics.json").read_text())
    assert summary["model_family"] == "gbt"
    assert summary["seeds"] == [0, 1]
    assert set(summary["per_seed"].keys()) == {"0", "1"}
    assert "mean" in summary["validation_pr_auc"] and "std" in summary["validation_pr_auc"]
    assert "mean" in summary["test_pr_auc"] and "std" in summary["test_pr_auc"]
    assert "mean" in summary["test_precision_at_budget"]
    assert "mean" in summary["test_recall_at_budget"]
