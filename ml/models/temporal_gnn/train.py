"""Train TemporalGINE and select it on validation.

This script never scores the test split. Test evaluation is a separate step,
run once per trained model after the configuration is fixed
(docs/CONTRACTS.md, sections 5 and 6).

Usage::

    python -m ml.models.temporal_gnn.train --seed 0 --out-dir runs

On GPUs, set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid
out-of-memory errors from fragmentation during validation.

Writes ``<out-dir>/<dataset>_<run-id>/`` with config.yaml, run.json,
checkpoint.pt, metrics.json, threshold.json, and train.log.
"""
from __future__ import annotations

import os

# Required for deterministic cuBLAS; must be set before CUDA initializes.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import dataclasses
import hashlib
import importlib
import json
import logging
import platform
import random
import subprocess
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
import torch
import torch_geometric
import yaml

from ml.config import RAW_FILENAME
from ml.eval import metrics
from ml.models.temporal_gnn import stream
from ml.models.temporal_gnn.model import EventHistory, build_model, layout_hash, load_checkpoint, save_checkpoint

DEFAULT_EVENTS = importlib.import_module("ml.pipeline.03b_to_temporal").DEFAULT_OUTPUT
DEFAULT_CONFIG = Path("configs/temporal_gnn.yaml")
DEFAULT_OUT_DIR = Path("runs")
DEFAULT_DATASET = Path(RAW_FILENAME).stem.removesuffix("_Trans")
TRAIN_KEYS = {"seed", "lr", "weight_decay", "max_epochs", "min_epochs", "patience", "eval_every", "target_chunk_size"}
KNOWN_LIMITATIONS = [
    "Training uses the full train graph, so training edges can see later training edges "
    "(docs/CONTRACTS.md, section 4).",
    "Node IDs and categorical vocabularies are built over the full dataset (transductive setup).",
]

log = logging.getLogger("temporal_gnn.train")


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    if set(cfg) != {"model", "train"}:
        raise ValueError(f"{path}: expected sections 'model' and 'train', got {sorted(cfg)}")
    unknown = set(cfg["train"]) - TRAIN_KEYS
    missing = TRAIN_KEYS - set(cfg["train"])
    if unknown or missing:
        raise ValueError(f"{path}: train settings unknown={sorted(unknown)} missing={sorted(missing)}")
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def git_info() -> dict:
    def run(*cmd: str) -> str:
        return subprocess.run(["git", *cmd], capture_output=True, text=True, check=True).stdout.strip()

    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "dirty": None}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def _slice(batch: stream.EventBatch, sl: slice) -> stream.EventBatch:
    return stream.EventBatch(**{f.name: getattr(batch, f.name)[sl] for f in dataclasses.fields(batch)})


def train_epoch(net, opt, x, history, step, y, pos_weight, chunk: int, ref_time: int) -> float:
    """One full-batch step: encode the train graph once, accumulate the loss over target chunks."""
    net.train()
    opt.zero_grad()
    h = net.encode(x, history, ref_time)
    n, total = len(y), 0.0
    for start in range(0, n, chunk):
        sl = slice(start, start + chunk)
        logits = net.score(h, _slice(step.targets, sl))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, y[sl], pos_weight=pos_weight, reduction="sum"
        ) / n
        # Keep the encoder graph until the last chunk has back-propagated through it.
        loss.backward(retain_graph=start + chunk < n)
        total += float(loss)
    opt.step()
    return total


@torch.no_grad()
def score_val(net, data: dict, x) -> tuple[np.ndarray, np.ndarray]:
    """Labels and logits for every validation transaction, scored day by day."""
    net.eval()
    history, labels, logits = EventHistory(), [], []
    for step in stream.iter_days(data, "val", history):
        logits.append(net(x, history, step.targets, step.day * data["day_seconds"]).cpu())
        labels.append(data["events"].y[step.target_index])
    return torch.cat(labels).numpy(), torch.cat(logits).double().numpy()


def _peak_memory(device: torch.device) -> int | None:
    return int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None


def _write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2) + "\n")


def _setup_logging(path: Path) -> list[logging.Handler]:
    handlers = [logging.FileHandler(path), logging.StreamHandler()]
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        log.addHandler(handler)
    log.setLevel(logging.INFO)
    return handlers


def main(argv: list[str] | None = None) -> Path:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--events", type=Path, default=DEFAULT_EVENTS)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--dataset", default=DEFAULT_DATASET)
    p.add_argument("--seed", type=int, help="overrides train.seed in the config")
    p.add_argument("--run-id", help="defaults to <UTC time>_seed<seed>")
    p.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    args = p.parse_args(argv)

    started = datetime.now(timezone.utc)
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["train"]["seed"] = args.seed
    tc, seed = cfg["train"], cfg["train"]["seed"]
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)

    run_id = args.run_id or f"{started:%Y%m%dT%H%M%SZ}_seed{seed}"
    run_dir = args.out_dir / f"{args.dataset}_{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    handlers = _setup_logging(run_dir / "train.log")
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    try:
        data = stream.load_events(args.events)
        layout = data.get("feature_layout")
        if layout is None:
            raise ValueError(f"{args.events}: no feature_layout; rerun 03b_to_temporal.py")
        events, codes = data["events"], data["split_codes"]
        counts = {name: int((events.split == code).sum()) for name, code in codes.items()}
        positives = {name: int(events.y[events.split == codes[name]].sum()) for name in ("train", "val")}
        if not positives["val"]:
            raise ValueError("validation split has no suspicious transactions; PR-AUC is undefined")
        log.info("device=%s seed=%d events=%s rows=%s positives=%s", device, seed, args.events, counts, positives)

        set_seed(seed)
        x = data["x"].to(device)
        net = build_model(cfg["model"], x.shape[1], events.msg.shape[1]).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])

        # The train state is the full train graph. It does not depend on the weights, so build it once.
        train_history = EventHistory()
        (train_step,) = stream.iter_days(data, "train", train_history)
        train_t = events.t[train_step.target_index]
        ref_train = int(train_t.max())
        if net.window_seconds is not None and ref_train - int(train_t.min()) > net.window_seconds:
            raise ValueError("max_history_days is shorter than the training period; "
                             "training must use the full train graph (docs/CONTRACTS.md, section 4)")
        y_train = events.y[train_step.target_index].to(device)
        n_pos = float(y_train.sum())
        # Loss weight from training labels only (docs/CONTRACTS.md, section 5).
        pos_weight = torch.tensor((len(y_train) - n_pos) / n_pos if n_pos else 1.0, device=device)
        log.info("pos_weight=%.2f", float(pos_weight))

        best_ap, best_epoch, stale, epochs_run, peak = -1.0, 0, 0, 0, 0
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for epoch in range(1, tc["max_epochs"] + 1):
                epochs_run = epoch
                t0 = time.perf_counter()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                loss = train_epoch(net, opt, x, train_history, train_step, y_train, pos_weight,
                                   tc["target_chunk_size"], ref_train)
                msg = f"epoch {epoch} loss={loss:.5f}"
                if epoch % tc["eval_every"] == 0 or epoch == tc["max_epochs"]:
                    y_val, s_val = score_val(net, data, x)
                    ap = metrics.pr_auc(y_val, s_val)
                    msg += f" val_pr_auc={ap:.5f}"
                    if ap > best_ap:
                        best_ap, best_epoch, stale = ap, epoch, 0
                        save_checkpoint(run_dir / "checkpoint.pt", net, cfg["model"], layout,
                                        epoch=epoch, val_pr_auc=ap, seed=seed)
                        msg += " (best)"
                    else:
                        stale += tc["eval_every"]
                mem = _peak_memory(device)
                peak = max(peak, mem or 0)
                log.info("%s time=%.1fs peak_gpu_mb=%s", msg, time.perf_counter() - t0,
                         None if mem is None else round(mem / 2**20))
                # Early stopping only after min_epochs: early validation scores are noisy.
                if stale >= tc["patience"] and epoch >= tc["min_epochs"]:
                    log.info("early stop: no improvement in %d epochs", stale)
                    break
        nondeterministic = sorted({str(w.message) for w in caught if "determinis" in str(w.message)})

        # Threshold and validation metrics from the best checkpoint.
        net, _ = load_checkpoint(run_dir / "checkpoint.pt", layout, device)
        y_val, s_val = score_val(net, data, x)
        thr_logit = metrics.threshold_at_budget(s_val)
        f1_logit, f1 = metrics.f1_optimal_threshold(y_val, s_val)
        sigmoid = lambda z: float(1 / (1 + np.exp(-z)))  # noqa: E731
        _write_json(run_dir / "threshold.json", {
            "threshold": sigmoid(thr_logit),
            "threshold_logit": thr_logit,
            "method": "alert_budget",
            "alert_budget": metrics.ALERT_BUDGET,
            "chosen_on": "val",
            "val_at_threshold": metrics.at_threshold(y_val, s_val, thr_logit),
            "f1_optimal": {"threshold": sigmoid(f1_logit), "threshold_logit": f1_logit, "f1": f1,
                           "note": "context only; not the operating point"},
        })
        _write_json(run_dir / "metrics.json", {
            "dataset": args.dataset,
            "seed": seed,
            "best_epoch": best_epoch,
            "val": {
                "pr_auc": metrics.pr_auc(y_val, s_val),
                "at_alert_budget": metrics.at_threshold(y_val, s_val, thr_logit),
                "suspicious_rate": positives["val"] / counts["val"],
            },
            "train": {"suspicious_rate": positives["train"] / counts["train"]},
            "test": None,
            "test_note": "not evaluated by train.py; test is scored once per trained model in a separate step",
            "known_limitations": KNOWN_LIMITATIONS,
        })
        ended = datetime.now(timezone.utc)
        _write_json(run_dir / "run.json", {
            "run_id": run_id,
            "dataset": args.dataset,
            "model_family": "temporal_gnn",
            "seed": seed,
            "git": git_info(),
            "versions": {"python": platform.python_version(), "torch": torch.__version__,
                         "torch_geometric": torch_geometric.__version__, "numpy": np.__version__,
                         "scikit_learn": sklearn.__version__},
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "events_path": str(args.events),
            "events_sha256": sha256_file(args.events),
            "events_format_version": data["format_version"],
            "feature_layout_hash": layout_hash(layout),
            "rows": counts,
            "positives": positives,
            "num_nodes": int(data["num_nodes"]),
            "pos_weight": float(pos_weight),
            "epochs_run": epochs_run,
            "best_epoch": best_epoch,
            "peak_gpu_bytes": peak if device.type == "cuda" else None,
            "nondeterministic_ops": nondeterministic,
            "started": started.isoformat(),
            "ended": ended.isoformat(),
            "duration_seconds": (ended - started).total_seconds(),
        })
        log.info("best epoch %d val_pr_auc=%.5f; wrote %s", best_epoch, best_ap, run_dir)
        return run_dir
    finally:
        for handler in handlers:
            log.removeHandler(handler)
            handler.close()


if __name__ == "__main__":
    main()
