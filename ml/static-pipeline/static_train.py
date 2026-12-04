"""Shared training/evaluation machinery for the static GraphSAGE and GAT scripts.

The public entry points remain separate (`train_graphsage.py` and
`train_gat.py`), but the contract-sensitive bookkeeping lives here so the two
models cannot silently acquire different split, threshold, or metric rules.
"""
from __future__ import annotations

import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
import torch
import torch_geometric
import yaml
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from torch import nn
from torch_geometric.nn import GATConv, SAGEConv

# Make direct execution from ml/static-pipeline import the repository package.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ml.config import (
    EDGE_CATEGORICAL_COLS, EDGE_CONTINUOUS_COLS, NODE_FEATURE_COLS,
    NODE_LOG1P_COLS,
)

# These are protocol values, not convenient defaults. If they change, model
# comparisons are no longer comparisons under the same evaluation protocol.
SEEDS = [0, 1, 2, 3, 4]
ALERT_RATE = 10 / 10_000
DAY_SECONDS = 86_400


def seed_everything(seed: int) -> None:
    """Seed every source named by the contract and request deterministic ops."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def get_git_commit() -> str:
    """Return the current git HEAD hash, or 'unknown' outside a git checkout."""
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def validate_preprocessing_dir(preprocessing_dir: Path) -> None:
    """Fail fast before training if any required model-package JSON is missing."""
    required = ("feature_scalers.json", "categorical_maps.json", "manifest.json")
    missing = [str(preprocessing_dir / name) for name in required if not (preprocessing_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"required model-package file(s) missing: {', '.join(missing)}")
    cat_maps = json.loads((preprocessing_dir / "categorical_maps.json").read_text())
    for key in ("payment_format", "currency", "receiving_currency"):
        if not isinstance(cat_maps.get(key), dict) or not cat_maps[key]:
            raise ValueError(
                f"{preprocessing_dir / 'categorical_maps.json'} must contain a non-empty "
                f"string-to-ID map for '{key}' (re-run 02_build_graph.py)"
            )


class EdgeScorer(nn.Module):
    """Turn endpoint embeddings plus target-edge features into one logit."""

    def __init__(self, hidden: int, edge_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden * 2 + edge_dim, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, 1),
        )

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        # `h` is produced by message passing. The target edge is scored only
        # after that step; target edges are never silently added to the graph.
        src, dst = edge_index
        return self.net(torch.cat((h[src], h[dst], edge_attr), dim=-1)).squeeze(-1)


class StaticModel(nn.Module):
    """A model wrapper shared by GraphSAGE and GAT message-passing layers."""

    def __init__(self, kind: str, in_dim: int, edge_dim: int, hidden: int = 64, heads: int = 4) -> None:
        super().__init__()
        # GraphSAGE does not consume edge attributes during aggregation in
        # this implementation. It still receives target-edge attributes in
        # EdgeScorer, so both static models see the same prediction inputs.
        if kind == "graphsage":
            self.conv1 = SAGEConv(in_dim, hidden)
            self.conv2 = SAGEConv(hidden, hidden)
        elif kind == "gat":
            if hidden % heads != 0:
                raise ValueError(f"GAT hidden ({hidden}) must be divisible by heads ({heads})")
            self.conv1 = GATConv(in_dim, hidden // heads, heads=heads, edge_dim=edge_dim)
            self.conv2 = GATConv(hidden, hidden // heads, heads=heads, edge_dim=edge_dim)
        else:
            raise ValueError(f"unknown static model: {kind}")
        self.scorer = EdgeScorer(hidden, edge_dim)
        self.kind = kind

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        if self.kind == "graphsage":
            h = self.conv1(x, edge_index).relu()
            return self.conv2(h, edge_index).relu()
        h = self.conv1(x, edge_index, edge_attr).relu()
        return self.conv2(h, edge_index, edge_attr).relu()

    def forward(self, window: dict) -> torch.Tensor:
        h = self.encode(window["x"], window["message_edge_index"], window["message_edge_attr"])
        return self.scorer(h, window["target_edge_index"], window["target_edge_attr"])


def load_artifact(path: Path, device: torch.device) -> dict:
    """Load one static artifact and move its tensors to the selected device."""
    artifact = torch.load(path, map_location=device, weights_only=False)
    for key, value in list(artifact.items()):
        if torch.is_tensor(value):
            artifact[key] = value.to(device)
    for item in artifact["windows"]:
        for key, value in item.items():
            if torch.is_tensor(value):
                item[key] = value.to(device)
    return artifact


def iter_windows(artifact: dict):
    """Yield per-day window views for both compact (v2) and legacy (v1) artifacts."""
    is_v2 = artifact.get("format") == "static-gnn-causal-v2"
    for item in artifact["windows"]:
        if not is_v2:
            yield item
            continue
        msg_end = item["message_end"]
        tgt_start, tgt_end = item["target_start"], item["target_end"]
        yield {
            "split": item["split"],
            "day": item["day"],
            "x": artifact["x"],
            "message_edge_index": artifact["edge_index"][:, :msg_end],
            "message_edge_attr": artifact["edge_attr"][:msg_end],
            "message_edge_id": artifact["edge_id"][:msg_end],
            "target_edge_index": artifact["edge_index"][:, tgt_start:tgt_end],
            "target_edge_attr": artifact["edge_attr"][tgt_start:tgt_end],
            "target_edge_id": artifact["edge_id"][tgt_start:tgt_end],
            "target_y": artifact["y"][tgt_start:tgt_end],
        }


def collect_targets(artifact: dict) -> torch.Tensor:
    """Concatenate target labels across all windows in an artifact."""
    return torch.cat([w["target_y"] for w in iter_windows(artifact)])


def predict(model: nn.Module, artifact: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score only target transactions, preserving day order and labels."""
    model.eval()
    logits, labels, days = [], [], []
    with torch.no_grad():
        for item in iter_windows(artifact):
            value = model(item)
            logits.extend(value.detach().cpu().numpy())
            labels.extend(item["target_y"].cpu().numpy())
            days.extend([item["day"]] * len(value))
    return np.asarray(logits), np.asarray(labels), np.asarray(days)


def sigmoid(logits: np.ndarray) -> np.ndarray:
    """Convert raw logits to probabilities stably."""
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -80, 80)))


def threshold_at_budget(scores: np.ndarray) -> float:
    """Select a validation cutoff whose flagged share matches the alert budget."""
    count = max(1, int(np.floor(len(scores) * ALERT_RATE)))
    return float(np.partition(scores, -count)[-count])


def f1_threshold(y: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Compute the cutoff maximizing F1 on the provided labels/scores."""
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    index = int(np.nanargmax(f1[:-1])) if len(thresholds) else 0
    return (float(thresholds[index]) if len(thresholds) else float("inf"), float(f1[index]))


def f1_at_cutoff(y: np.ndarray, scores: np.ndarray, cutoff: float) -> float:
    """Compute F1 at a fixed probability cutoff without re-tuning."""
    pred = scores >= cutoff
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom else 0.0


def report(
    y: np.ndarray,
    logits: np.ndarray,
    days: np.ndarray,
    threshold: float,
    fixed_f1_cutoff: float | None = None,
) -> dict:
    """Produce the contract's split report from logits and one fixed threshold."""
    scores = sigmoid(logits)
    flagged = scores >= threshold
    positives = int(y.sum())
    true_positive = int((flagged & (y == 1)).sum())
    if fixed_f1_cutoff is None:
        f1_cut, f1 = f1_threshold(y, scores)
    else:
        f1_cut = float(fixed_f1_cutoff)
        f1 = f1_at_cutoff(y, scores, f1_cut)
    budget_n = max(1, int(np.floor(len(y) * ALERT_RATE)))
    best_recall = min(1.0, budget_n / positives) if positives else 0.0
    return {
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)) if len(np.unique(y)) > 1 else None,
        "threshold": float(threshold),
        "alerts": int(flagged.sum()),
        "precision_at_budget": float(true_positive / flagged.sum()) if flagged.any() else 0.0,
        "recall_at_budget": float(true_positive / positives) if positives else 0.0,
        "best_possible_recall_at_budget": float(best_recall),
        "f1_optimal_threshold": f1_cut,
        "f1_optimal_f1": f1,
        "suspicious_rate": float(y.mean()),
        "score_distribution": {
            "mean": float(scores.mean()),
            "std": float(scores.std()),
            "min": float(scores.min()),
            "max": float(scores.max()),
        },
        "daily_alert_counts": {str(int(day)): int((flagged & (days == day)).sum()) for day in np.unique(days)},
    }


def _train_epoch(model: StaticModel, train: dict, loss_fn: nn.Module, total_targets: int) -> float:
    """Run one full-train-graph epoch without redundant GNN encodings."""
    total_loss = torch.zeros((), device=train["x"].device)
    if train.get("format") == "static-gnn-causal-v2":
        h = model.encode(train["x"], train["edge_index"], train["edge_attr"])
        for w in iter_windows(train):
            logits = model.scorer(h, w["target_edge_index"], w["target_edge_attr"])
            weight = len(w["target_y"]) / total_targets
            total_loss = total_loss + loss_fn(logits, w["target_y"]) * weight
    else:
        for w in iter_windows(train):
            weight = len(w["target_y"]) / total_targets
            total_loss = total_loss + loss_fn(model(w), w["target_y"]) * weight
    total_loss.backward()
    return float(total_loss.detach().cpu())


def train_one(kind: str, args) -> Path:
    """Train one seed, select on validation PR-AUC, then evaluate test once."""
    preprocessing_dir = Path(args.preprocessing_dir)
    validate_preprocessing_dir(preprocessing_dir)

    seed_everything(args.seed)
    started_at = datetime.now(timezone.utc)
    device = torch.device(args.device)
    root = Path(args.data_dir)
    out = Path(args.output_dir) / f"{kind}-seed-{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train.log"
    log_lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)
        log_path.write_text("\n".join(log_lines) + "\n")

    nondeterministic_ops: list[str] = []
    seen_warnings: set[str] = set()
    orig_showwarning = warnings.showwarning

    def capture_warning(message, category, filename, lineno, file=None, line=None):
        text = str(message)
        if "deterministic" in text.lower() and text not in seen_warnings:
            seen_warnings.add(text)
            nondeterministic_ops.append(text)
        orig_showwarning(message, category, filename, lineno, file=file, line=line)

    warnings.showwarning = capture_warning
    try:
        train = load_artifact(root / "train.pt", device)
        val = load_artifact(root / "val.pt", device)
        if not train["windows"] or not val["windows"]:
            raise ValueError("static artifacts must contain train and validation windows")

        first_window = next(iter_windows(train))
        edge_dim = int(first_window["target_edge_attr"].shape[1])
        in_dim = int(train["x"].shape[1])
        model = StaticModel(kind, in_dim, edge_dim, args.hidden, args.heads).to(device)

        # Class weighting is fitted from training labels only.
        y_train = collect_targets(train)
        total_train_targets = int(len(y_train))
        positives = y_train.sum()
        negatives = total_train_targets - positives
        train_suspicious_rate = float((positives / total_train_targets).item()) if total_train_targets else 0.0
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=(negatives / positives).clamp(min=1).to(device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        log(f"start model={kind} seed={args.seed} device={device} train_tx={total_train_targets:,} in_dim={in_dim} edge_dim={edge_dim}")
        best_ap, best_state, stale = -1.0, None, 0
        for epoch in range(1, args.epochs + 1):
            t0 = time.monotonic()
            model.train()
            optimizer.zero_grad()
            train_loss = _train_epoch(model, train, loss_fn, total_train_targets)
            optimizer.step()

            val_logits, val_y, val_days = predict(model, val)
            ap = float(average_precision_score(val_y, sigmoid(val_logits)))
            if ap > best_ap:
                best_ap = ap
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                stale = 0
                marker = "*"
            else:
                stale += 1
                marker = ""
            elapsed = time.monotonic() - t0
            log(f"epoch={epoch:03d} train_loss={train_loss:.6f} val_pr_auc={ap:.6f} best_val_pr_auc={best_ap:.6f} stale={stale}/{args.patience} dt={elapsed:.1f}s {marker}".rstrip())
            if stale >= args.patience:
                log(f"early_stopping epoch={epoch}")
                break

        if best_state is None:
            raise RuntimeError("no validation checkpoint was selected")
        model.load_state_dict(best_state)
        model.to(device)

        val_logits, val_y, val_days = predict(model, val)
        val_scores = sigmoid(val_logits)
        threshold = threshold_at_budget(val_scores)
        validation_report = report(val_y, val_logits, val_days, threshold)
        val_f1_cut = validation_report["f1_optimal_threshold"]
        val_count = int(len(val_y))

        # Free train and val tensors before loading test so GPU/RAM peak stays low.
        del train, val, val_logits, val_y, val_days, val_scores, y_train
        if device.type == "cuda":
            torch.cuda.empty_cache()

        test = load_artifact(root / "test.pt", device)
        if not test["windows"]:
            raise ValueError("static test artifact must contain test windows")
        test_logits, test_y, test_days = predict(model, test)
        test_count = int(len(test_y))
        test_report = report(test_y, test_logits, test_days, threshold, fixed_f1_cutoff=val_f1_cut)
        del test
        if device.type == "cuda":
            torch.cuda.empty_cache()

        metrics = {
            "train": {
                "transactions": total_train_targets,
                "positives": int(positives.item()),
                "suspicious_rate": train_suspicious_rate,
            },
            "validation": validation_report,
            "test": test_report,
            "best_validation_pr_auc": best_ap,
            "score_distribution_shift": {
                "mean_delta": test_report["score_distribution"]["mean"] - validation_report["score_distribution"]["mean"],
                "std_delta": test_report["score_distribution"]["std"] - validation_report["score_distribution"]["std"],
            },
        }

        torch.save({
            "model": model.state_dict(),
            "model_family": kind,
            "input_dim": in_dim,
            "edge_dim": edge_dim,
            "hidden": args.hidden,
            "heads": args.heads,
        }, out / "checkpoint.pt")
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        (out / "threshold.json").write_text(json.dumps({
            "threshold": threshold,
            "method": "validation-alert-budget",
            "alert_rate": ALERT_RATE,
            "validation_f1_optimal_threshold": val_f1_cut,
        }, indent=2) + "\n")

        config = {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        } | {
            "model_family": kind,
            "alert_rate": ALERT_RATE,
            "seeds": SEEDS,
            "feature_settings": {
                "node_feature_cols": list(NODE_FEATURE_COLS),
                "node_log1p_cols": list(NODE_LOG1P_COLS),
                "edge_continuous_cols": list(EDGE_CONTINUOUS_COLS),
                "edge_categorical_cols": list(EDGE_CATEGORICAL_COLS),
                "day_seconds": DAY_SECONDS,
                "input_dim": in_dim,
                "edge_dim": edge_dim,
            },
        }
        (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=True))

        run = {
            "dataset": args.dataset,
            "git_commit": get_git_commit(),
            "model_family": kind,
            "seed": args.seed,
            "device": str(device),
            "started_at": started_at.isoformat(),
            "ended_at": datetime.now(timezone.utc).isoformat(),
            "library_versions": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "torch_geometric": torch_geometric.__version__,
                "numpy": np.__version__,
                "scikit_learn": sklearn.__version__,
                "pyyaml": yaml.__version__,
            },
            "train_transactions": total_train_targets,
            "validation_transactions": val_count,
            "test_transactions": test_count,
            "transductive_node_ids": True,
            "causal_rule": "causal-day-v1",
            "train_full_graph_limitation": True,
            "deterministic_algorithms_requested": True,
            "nondeterministic_ops": nondeterministic_ops,
        }
        (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")

        log(
            f"done validation_pr_auc={validation_report['pr_auc']:.8f} "
            f"test_pr_auc={test_report['pr_auc']:.8f} "
            f"test_precision_at_budget={test_report['precision_at_budget']:.6f} "
            f"test_recall_at_budget={test_report['recall_at_budget']:.6f}"
        )

        for name in ("feature_scalers.json", "categorical_maps.json", "manifest.json"):
            shutil.copy2(preprocessing_dir / name, out / name)

        (out / "version.json").write_text(json.dumps({
            "model_version": f"{kind}-seed-{args.seed}",
            "source_run_id": out.name,
            "training_dataset": args.dataset,
            "model_family": "static_gnn",
        }, indent=2) + "\n")
        return out
    finally:
        warnings.showwarning = orig_showwarning
