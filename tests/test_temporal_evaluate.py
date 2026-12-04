"""Tests for ml/models/temporal_gnn/evaluate.py"""
from __future__ import annotations
import json
import duckdb
import pytest
import torch
import yaml
from ml.config import EDGE_CONTINUOUS_COLS, NODE_FEATURE_COLS
from ml.models.temporal_gnn import evaluate, train

PACKAGE_FILES = {"version.json", "feature_scalers.json", "categorical_maps.json", "manifest.json"}


@pytest.fixture
def trained(temporal_outputs, tmp_path):
    """Two short training runs on the fixture, plus matching preprocessing files."""
    saved = temporal_outputs[0]
    events_path = tmp_path / "temporal_events.pt"
    torch.save(saved, events_path)
    cfg = yaml.safe_load(train.DEFAULT_CONFIG.read_text())
    cfg["model"].update(hidden_dim=8, time_dim=4)
    cfg["train"].update(max_epochs=2, patience=2, min_epochs=1)
    config_path = tmp_path / "cfg.yaml"
    config_path.write_text(yaml.safe_dump(cfg))
    runs = [
        train.main(["--config", str(config_path), "--events", str(events_path), "--out-dir", str(tmp_path / "runs"),
                    "--dataset", "fixture", "--run-id", f"s{seed}", "--seed", str(seed), "--device", "cpu"])
        for seed in (0, 1)
    ]

    pre = tmp_path / "pre"
    pre.mkdir()
    layout = saved["feature_layout"]
    widths = dict(layout["edge_categorical"])
    (pre / "feature_scalers.json").write_text(json.dumps({
        "node_feature_cols": list(NODE_FEATURE_COLS), "edge_continuous_cols": list(EDGE_CONTINUOUS_COLS),
    }))
    (pre / "categorical_maps.json").write_text(json.dumps({
        "payment_format": {f"pf{i}": i for i in range(widths["payment_format_id"])},
        "currency": {f"c{i}": i for i in range(widths["currency_id"])},
        "receiving_currency": {f"c{i}": i for i in range(widths["receiving_currency_id"])},
        "columns": {"payment_format_id": "payment_format", "currency_id": "currency",
                    "receiving_currency_id": "receiving_currency"},
    }))
    (pre / "manifest.json").write_text(json.dumps({"dataset": "fixture"}))

    def run_eval(*extra: str, run_dirs=None):
        dirs = [str(d) for d in (run_dirs or runs)]
        return evaluate.main([*dirs, "--preprocessing-dir", str(pre), "--events", str(events_path),
                              "--device", "cpu", "--edge-chunk-size", "3", *extra])

    return run_eval, runs, saved, pre


def _rows(path):
    return duckdb.connect().execute(f"SELECT * FROM read_parquet('{path}')").fetchdf()


def test_validation_only_writes_package_without_test(trained):
    run_eval, runs, saved, _ = trained
    run_eval()
    ev, codes = saved["events"], saved["split_codes"]
    for run_dir in runs:
        names = {p.name for p in run_dir.iterdir()}
        assert PACKAGE_FILES | {"scores_val.parquet", "metrics.json", "threshold.json"} <= names
        assert "scores_test.parquet" not in names
        result = json.loads((run_dir / "metrics.json").read_text())
        assert result["test"] is None and result["model_family"] == "temporal_gnn"
        for key in ("pr_auc", "precision_at_budget", "recall_at_budget", "best_possible_recall_at_budget",
                    "daily_alert_counts", "score_distribution"):
            assert key in result["validation"]
        scores = _rows(run_dir / "scores_val.parquet")
        assert len(scores) == int((ev.split == codes["val"]).sum())
        assert set(scores["split"]) == {"val"}
        threshold = json.loads((run_dir / "threshold.json").read_text())
        assert threshold["method"] == "validation-alert-budget"
        assert list(scores["flagged"]) == list(scores["score"] >= threshold["threshold"])
        version = json.loads((run_dir / "version.json").read_text())
        assert version["model_family"] == "temporal_gnn"
    summary = json.loads((runs[0].parent / "temporal-gine-summary" / "metrics.json").read_text())
    assert summary["seeds"] == [0, 1] and summary["test_pr_auc"] is None


def test_test_is_scored_once_with_the_validation_threshold(trained):
    run_eval, runs, saved, _ = trained
    run_eval("--test")
    ev, codes = saved["events"], saved["split_codes"]
    for run_dir in runs:
        result = json.loads((run_dir / "metrics.json").read_text())
        threshold = json.loads((run_dir / "threshold.json").read_text())["threshold"]
        assert result["test"]["threshold"] == threshold == result["validation"]["threshold"]
        scores = _rows(run_dir / "scores_test.parquet")
        assert len(scores) == int((ev.split == codes["test"]).sum())
        assert "score_distribution_shift" in result
    summary = json.loads((runs[0].parent / "temporal-gine-summary" / "metrics.json").read_text())
    assert set(summary["test_pr_auc"]) == {"mean", "std"}
    # A second test evaluation, or a validation rerun over the final results, is refused.
    with pytest.raises(ValueError, match="already evaluated"):
        run_eval("--test")
    with pytest.raises(ValueError, match="already evaluated"):
        run_eval()


def test_mismatched_category_map_is_refused(trained):
    run_eval, runs, _, pre = trained
    maps = json.loads((pre / "categorical_maps.json").read_text())
    maps["payment_format"]["extra"] = len(maps["payment_format"])
    (pre / "categorical_maps.json").write_text(json.dumps(maps))
    with pytest.raises(ValueError, match="categories"):
        run_eval(run_dirs=runs[:1])


def test_run_trained_on_other_events_is_refused(trained):
    run_eval, runs, _, _ = trained
    info = json.loads((runs[0] / "run.json").read_text())
    info["events_sha256"] = "0" * 64
    (runs[0] / "run.json").write_text(json.dumps(info))
    with pytest.raises(ValueError, match="event file differs"):
        run_eval(run_dirs=runs[:1])
