"""Tests for temporal_gnn's train.py"""
from __future__ import annotations

import json

import pytest
import torch
import yaml

from ml.models.temporal_gnn import model as tm
from ml.models.temporal_gnn import stream
from ml.models.temporal_gnn import train

RUN_FILES = {"config.yaml", "run.json", "checkpoint.pt", "metrics.json", "threshold.json", "train.log"}


@pytest.fixture
def setup(temporal_outputs, tmp_path):
    """Write the fixture's event file and a small config; return a runner."""
    saved = temporal_outputs[0]
    events_path = tmp_path / "temporal_events.pt"
    torch.save(saved, events_path)
    cfg = yaml.safe_load(train.DEFAULT_CONFIG.read_text())
    cfg["model"]["hidden_dim"] = 8
    cfg["model"]["time_dim"] = 4
    cfg["train"].update(max_epochs=3, patience=2, min_epochs=1)

    def run(run_id: str, **overrides) -> "Path":
        for section, values in overrides.items():
            cfg[section].update(values)
        config_path = tmp_path / f"{run_id}.yaml"
        config_path.write_text(yaml.safe_dump(cfg))
        return train.main([
            "--config", str(config_path), "--events", str(events_path), "--out-dir", str(tmp_path / "runs"),
            "--dataset", "fixture", "--run-id", run_id, "--device", "cpu",
        ])

    return run, saved


def test_run_writes_every_required_file(setup):
    run, saved = setup
    run_dir = run("a")
    assert {p.name for p in run_dir.iterdir()} == RUN_FILES
    info = json.loads((run_dir / "run.json").read_text())
    for key in ("git", "seed", "versions", "dataset", "rows", "started", "ended", "events_sha256",
                "feature_layout_hash", "nondeterministic_ops"):
        assert key in info
    assert info["feature_layout_hash"] == tm.layout_hash(saved["feature_layout"])
    threshold = json.loads((run_dir / "threshold.json").read_text())
    assert threshold["chosen_on"] == "val" and threshold["method"] == "alert_budget"
    assert 0.0 <= threshold["threshold"] <= 1.0
    results = json.loads((run_dir / "metrics.json").read_text())
    assert 0.0 <= results["val"]["pr_auc"] <= 1.0
    assert results["test"] is None


def test_training_never_scores_the_test_split(setup, monkeypatch):
    run, _ = setup
    phases = []
    real = stream.iter_days

    def spy(data, phase, state):
        phases.append(phase)
        return real(data, phase, state)

    monkeypatch.setattr(stream, "iter_days", spy)
    run("spy")
    assert "test" not in phases and {"train", "val"} <= set(phases)


def test_checkpoint_rejects_a_different_feature_layout(setup):
    run, saved = setup
    run_dir = run("layout")
    net, ckpt = tm.load_checkpoint(run_dir / "checkpoint.pt", saved["feature_layout"])
    assert ckpt["layout_hash"] == tm.layout_hash(saved["feature_layout"])
    changed = json.loads(json.dumps(saved["feature_layout"]))
    changed["edge_categorical"][1][1] += 1  # one more currency: every later column shifts
    with pytest.raises(ValueError, match="feature layout differs"):
        tm.load_checkpoint(run_dir / "checkpoint.pt", changed)


def test_history_window_must_cover_the_training_period(setup):
    run, saved = setup
    ev = saved["events"]
    train_t = ev.t[ev.split == saved["split_codes"]["train"]]
    # The fixture's training events span several hours, so a 0-day window drops some of them.
    assert int(train_t.max()) > int(train_t.min())
    with pytest.raises(ValueError, match="shorter than the training period"):
        run("window", model={"max_history_days": 0})


def test_same_seed_gives_same_results(setup):
    run, _ = setup
    a = json.loads((run("s1") / "metrics.json").read_text())
    b = json.loads((run("s2") / "metrics.json").read_text())
    assert a["val"] == b["val"] and a["best_epoch"] == b["best_epoch"]


def test_unknown_train_setting_is_rejected(tmp_path):
    cfg = yaml.safe_load(train.DEFAULT_CONFIG.read_text())
    cfg["train"]["learning_rate"] = 0.1
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="unknown"):
        train.load_config(path)


def test_no_early_stop_before_min_epochs(setup):
    run, _ = setup
    # patience=1 would normally stop after the first epoch without improvement.
    run_dir = run("min", train={"max_epochs": 4, "patience": 1, "min_epochs": 4})
    assert json.loads((run_dir / "run.json").read_text())["epochs_run"] == 4
