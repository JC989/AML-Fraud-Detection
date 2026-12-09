"""Train the contract-compliant XGBoost GBT baseline model."""
from __future__ import annotations

import argparse
import gc
import json
import platform
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Import xgboost before any lazy torch import; on macOS ARM64, loading PyTorch's
# bundled libomp before Homebrew's libomp causes an OpenMP runtime conflict.
import duckdb
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
import yaml
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

# Ensure direct execution (`python ml/gbt-pipeline/train_gbt.py`) can import `ml.config`.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ml.config import (
    EDGE_CATEGORICAL_COLS,
    EDGE_CONTINUOUS_COLS,
    NODE_FEATURE_COLS,
    NODE_LOG1P_COLS,
)

# Protocol constants matching ml/static-pipeline/static_train.py and docs/CONTRACTS.md.
SEEDS = [0, 1, 2, 3, 4]
ALERT_RATE = 10 / 10_000
DAY_SECONDS = 86_400

SRC_HISTORICAL_COLS = [f"src_{col}" for col in NODE_FEATURE_COLS]
DST_HISTORICAL_COLS = [f"dst_{col}" for col in NODE_FEATURE_COLS]
FEATURE_COLS = list(EDGE_CONTINUOUS_COLS) + list(EDGE_CATEGORICAL_COLS) + SRC_HISTORICAL_COLS + DST_HISTORICAL_COLS
# Map each integer ID column back to its string-to-ID dictionary in categorical_maps.json.
CAT_MAP_KEYS = {
    "payment_format_id": "payment_format",
    "currency_id": "currency",
    "receiving_currency_id": "receiving_currency",
}


def seed_everything(seed: int) -> None:
    """Seed Python and NumPy deterministically."""
    random.seed(seed)
    np.random.seed(seed)


def get_git_commit() -> str:
    """Return the current git HEAD hash, or 'unknown' outside a git checkout."""
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def validate_preprocessing_dir(preprocessing_dir: Path) -> dict:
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
    return cat_maps


def build_dmatrix(
    parquet_path: Path,
    cat_maps: dict,
) -> tuple[xgb.DMatrix, np.ndarray, np.ndarray]:
    """Load one GBT split table into an XGBoost DMatrix with fixed categorical dtypes."""
    if not parquet_path.exists():
        raise FileNotFoundError(f"missing GBT split table: {parquet_path}")
    cols = ["edge_day", "y", *FEATURE_COLS]
    with duckdb.connect() as con:
        df = con.execute(
            f"SELECT {', '.join(cols)} FROM read_parquet(?) ORDER BY edge_day, edge_id",
            [str(parquet_path)],
        ).df()

    # Deterministic (edge_day, edge_id) ordering guarantees daily_alert_counts and
    # threshold tie-breaking match across runs and datasets.
    days = df.pop("edge_day").to_numpy(dtype=np.int64)
    y = df.pop("y").to_numpy(dtype=np.float32)

    # Pin the full vocabulary [0, vocab_size) from categorical_maps.json rather than
    # inferring categories from the current split alone, so train/val/test share
    # identical categorical metadata even if a rare category is absent from one split.
    for col in EDGE_CATEGORICAL_COLS:
        vocab_size = len(cat_maps[CAT_MAP_KEYS[col]])
        dtype = pd.CategoricalDtype(categories=list(range(vocab_size)), ordered=False)
        df[col] = pd.Categorical(df[col].astype(np.int64), dtype=dtype)

    for col in FEATURE_COLS:
        if col not in EDGE_CATEGORICAL_COLS:
            df[col] = df[col].astype(np.float32)

    dmat = xgb.DMatrix(df, label=y, enable_categorical=True, feature_names=FEATURE_COLS)
    return dmat, y, days


def load_booster(run_dir: Path) -> xgb.Booster:
    """Deterministically load a trained XGBoost booster from a model package."""
    # Prefer native UBJSON so the scoring adapter needs no PyTorch runtime, with
    # checkpoint.pt fallback for environments expecting the §7 checkpoint filename.
    ubj_path = run_dir / "model.ubj"
    booster = xgb.Booster()
    if ubj_path.exists():
        booster.load_model(str(ubj_path))
        return booster
    ckpt_path = run_dir / "checkpoint.pt"
    if ckpt_path.exists():
        import torch

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        booster.load_model(bytearray(ckpt["booster_ubj"]))
        return booster
    raise FileNotFoundError(f"neither model.ubj nor checkpoint.pt found in {run_dir}")


def sigmoid(logits: np.ndarray) -> np.ndarray:
    """Convert raw log-odds to probabilities stably."""
    # Clip extreme margins to prevent float64 exp overflow while preserving ranking.
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -80, 80)))


def threshold_at_budget(scores: np.ndarray) -> float:
    """Select a validation cutoff whose flagged share matches the alert budget."""
    # O(N) partial sort picks the exact top-k probability threshold without sorting all scores.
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
    """Produce the contract's split report from raw log-odds and one fixed threshold."""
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


def _val_pr_auc(preds: np.ndarray, dmatrix: xgb.DMatrix) -> tuple[str, float]:
    """Compute exact sklearn average precision for early stopping."""
    labels = dmatrix.get_label()
    return "pr_auc", float(average_precision_score(labels, preds))


class LiveLogCallback(xgb.callback.TrainingCallback):
    """Stream per-round training loss and validation PR-AUC to stdout and train.log."""

    def __init__(self, log_fn, patience: int, log_every: int = 1) -> None:
        self.log_fn = log_fn
        self.patience = patience
        self.log_every = log_every
        self.best_ap = -1.0
        self.stale = 0
        self.last_time = time.monotonic()

    def after_iteration(self, model: xgb.Booster, epoch: int, evals_log: dict) -> bool:
        now = time.monotonic()
        dt = now - self.last_time
        self.last_time = now

        train_logloss = evals_log.get("train", {}).get("logloss", [None])[-1]
        val_ap = evals_log.get("validation", {}).get("pr_auc", [None])[-1]
        if isinstance(train_logloss, tuple):
            train_logloss = train_logloss[0]
        if isinstance(val_ap, tuple):
            val_ap = val_ap[0]

        marker = ""
        if val_ap is not None:
            if val_ap > self.best_ap:
                self.best_ap = float(val_ap)
                self.stale = 0
                marker = "*"
            else:
                self.stale += 1

        if marker == "*" or (epoch + 1) % self.log_every == 0 or epoch == 0:
            loss_str = f"{train_logloss:.6f}" if train_logloss is not None else "nan"
            ap_str = f"{val_ap:.6f}" if val_ap is not None else "nan"
            self.log_fn(
                f"round={epoch + 1:04d} train_logloss={loss_str} val_pr_auc={ap_str} "
                f"best_val_pr_auc={self.best_ap:.6f} stale={self.stale}/{self.patience} "
                f"dt={dt:.2f}s {marker}".rstrip()
            )
        return False


def train_one(args) -> Path:
    """Train one XGBoost seed, select on validation PR-AUC, then evaluate test once."""
    preprocessing_dir = Path(args.preprocessing_dir)
    cat_maps = validate_preprocessing_dir(preprocessing_dir)

    seed_everything(args.seed)
    started_at = datetime.now(timezone.utc)
    root = Path(args.data_dir)
    out = Path(args.output_dir) / f"gbt-seed-{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train.log"

    with log_path.open("w", encoding="utf-8") as log_file:
        def log(msg: str) -> None:
            print(msg, flush=True)
            log_file.write(msg + "\n")
            log_file.flush()

        dtrain, y_train, _ = build_dmatrix(root / "train.parquet", cat_maps)
        dval, val_y, val_days = build_dmatrix(root / "val.parquet", cat_maps)

        # Compute class imbalance weight from training labels only (docs/CONTRACTS.md §5).
        train_count = int(len(y_train))
        val_count = int(len(val_y))
        positives = int((y_train == 1).sum())
        negatives = train_count - positives
        train_suspicious_rate = float(positives / train_count) if train_count else 0.0
        scale_pos_weight = float(negatives / positives) if positives > 0 else 1.0

        # Use histogram binning (`tree_method="hist"`) with binary logistic loss so
        # `output_margin=True` emits raw log-odds compatible with the GNN logit contract.
        xgb_params = {
            "objective": "binary:logistic",
            "tree_method": "hist",
            "device": args.device,
            "max_depth": args.max_depth,
            "learning_rate": args.learning_rate,
            "subsample": args.subsample,
            "colsample_bytree": args.colsample_bytree,
            "scale_pos_weight": scale_pos_weight,
            "seed": args.seed,
            "eval_metric": "logloss",
        }

        log(
            f"start model=gbt seed={args.seed} device={args.device} "
            f"train_tx={train_count:,} val_tx={val_count:,} features={len(FEATURE_COLS)} "
            f"scale_pos_weight={scale_pos_weight:.4f}"
        )

        early_stop = xgb.callback.EarlyStopping(
            rounds=args.early_stopping_rounds,
            metric_name="pr_auc",
            data_name="validation",
            maximize=True,
            save_best=True,
        )
        live_cb = LiveLogCallback(log, patience=args.early_stopping_rounds, log_every=10)

        booster = xgb.train(
            params=xgb_params,
            dtrain=dtrain,
            num_boost_round=args.n_estimators,
            evals=[(dtrain, "train"), (dval, "validation")],
            custom_metric=_val_pr_auc,
            callbacks=[early_stop, live_cb],
            verbose_eval=False,
        )

        # Truncate booster explicitly to best_iteration + 1 as an extra safeguard
        # alongside EarlyStopping(save_best=True) before scoring validation/test.
        best_iteration = int(booster.best_iteration)
        if booster.num_boosted_rounds() > best_iteration + 1:
            booster = booster[: best_iteration + 1]
        if live_cb.stale >= args.early_stopping_rounds:
            log(f"early_stopping best_round={best_iteration + 1}")

        # Output raw log-odds (output_margin=True); convert via sigmoid only for thresholding/metrics.
        # Validation fixes both the alert-budget threshold and context F1 cutoff before touching test.
        val_logits = booster.predict(dval, output_margin=True, iteration_range=(0, best_iteration + 1))
        val_scores = sigmoid(val_logits)
        threshold = threshold_at_budget(val_scores)
        validation_report = report(val_y, val_logits, val_days, threshold)
        val_f1_cut = validation_report["f1_optimal_threshold"]
        best_ap = float(validation_report["pr_auc"])

        # Free train and validation DMatrices before loading test to minimize peak RAM/VRAM,
        # then score test exactly once using the frozen validation cutoffs (docs/CONTRACTS.md §5).
        del dtrain, y_train, dval, val_y, val_days, val_logits, val_scores
        gc.collect()

        dtest, test_y, test_days = build_dmatrix(root / "test.parquet", cat_maps)
        test_count = int(len(test_y))
        test_logits = booster.predict(dtest, output_margin=True, iteration_range=(0, best_iteration + 1))
        test_report = report(test_y, test_logits, test_days, threshold, fixed_f1_cutoff=val_f1_cut)
        del dtest, test_y, test_days, test_logits
        gc.collect()

        metrics = {
            "train": {
                "transactions": train_count,
                "positives": positives,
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

        # Save native UBJSON model and §7 checkpoint.pt wrapper for deterministic adapter loading.
        import torch

        booster.save_model(str(out / "model.ubj"))
        raw_ubj = bytes(booster.save_raw(raw_format="ubj"))
        cat_sizes = {col: len(cat_maps[CAT_MAP_KEYS[col]]) for col in EDGE_CATEGORICAL_COLS}
        torch.save(
            {
                "model_family": "gbt",
                "format": "xgboost-ubj-v1",
                "booster_ubj": raw_ubj,
                "best_iteration": best_iteration,
                "feature_cols": FEATURE_COLS,
                "edge_continuous_cols": list(EDGE_CONTINUOUS_COLS),
                "edge_categorical_cols": list(EDGE_CATEGORICAL_COLS),
                "categorical_sizes": cat_sizes,
            },
            out / "checkpoint.pt",
        )

        (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        (out / "threshold.json").write_text(
            json.dumps(
                {
                    "threshold": threshold,
                    "method": "validation-alert-budget",
                    "alert_rate": ALERT_RATE,
                    "validation_f1_optimal_threshold": val_f1_cut,
                },
                indent=2,
            )
            + "\n"
        )

        config = {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        } | {
            "model_family": "gbt",
            "tree_method": "hist",
            "scale_pos_weight": scale_pos_weight,
            "best_iteration": best_iteration,
            "alert_rate": ALERT_RATE,
            "seeds": SEEDS,
            "feature_settings": {
                "day_seconds": DAY_SECONDS,
                "categorical_handling": "enable_categorical",
                "scaling": "none",
                "node_feature_cols": list(NODE_FEATURE_COLS),
                "node_log1p_cols": list(NODE_LOG1P_COLS),
                "edge_continuous_cols": list(EDGE_CONTINUOUS_COLS),
                "edge_categorical_cols": list(EDGE_CATEGORICAL_COLS),
                "src_historical_cols": SRC_HISTORICAL_COLS,
                "dst_historical_cols": DST_HISTORICAL_COLS,
                "feature_cols": FEATURE_COLS,
                "categorical_sizes": cat_sizes,
                "num_features": len(FEATURE_COLS),
            },
        }
        (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=True))

        nondeterministic_ops = (
            ["cuda hist atomic adds may vary slightly across runs"] if str(args.device).startswith("cuda") else []
        )
        run = {
            "dataset": args.dataset,
            "git_commit": get_git_commit(),
            "model_family": "gbt",
            "seed": args.seed,
            "device": str(args.device),
            "started_at": started_at.isoformat(),
            "ended_at": datetime.now(timezone.utc).isoformat(),
            "library_versions": {
                "python": platform.python_version(),
                "xgboost": xgb.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__,
                "duckdb": duckdb.__version__,
                "torch": torch.__version__,
                "pyyaml": yaml.__version__,
            },
            "train_transactions": train_count,
            "validation_transactions": val_count,
            "test_transactions": test_count,
            "best_iteration": best_iteration,
            "transductive_node_ids": True,
            "causal_rule": "causal-day-v1",
            "train_full_graph_limitation": False,
            "deterministic_algorithms_requested": True,
            "nondeterministic_ops": nondeterministic_ops,
        }
        (out / "run.json").write_text(json.dumps(run, indent=2) + "\n")

        log(
            f"done best_iteration={best_iteration} validation_pr_auc={validation_report['pr_auc']:.8f} "
            f"test_pr_auc={test_report['pr_auc']:.8f} "
            f"test_precision_at_budget={test_report['precision_at_budget']:.6f} "
            f"test_recall_at_budget={test_report['recall_at_budget']:.6f}"
        )

        # Copy exact preprocessing files used for training so the §7 package is self-contained.
        for name in ("feature_scalers.json", "categorical_maps.json", "manifest.json"):
            shutil.copy2(preprocessing_dir / name, out / name)

        (out / "version.json").write_text(
            json.dumps(
                {
                    "model_version": f"gbt-seed-{args.seed}",
                    "source_run_id": out.name,
                    "training_dataset": args.dataset,
                    "model_family": "gbt",
                },
                indent=2,
            )
            + "\n"
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train XGBoost GBT baseline")
    parser.add_argument("--data-dir", type=Path, default=Path("data/gbt-pipeline"))
    parser.add_argument("--preprocessing-dir", type=Path, default=Path("data/parquet"))
    parser.add_argument("--dataset", default="HI-Small")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/gbt"))
    parser.add_argument("--seed", type=int, default=0, choices=SEEDS)
    parser.add_argument("--n-estimators", type=int, default=1000)
    parser.add_argument("--early-stopping-rounds", type=int, default=50)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--colsample-bytree", type=float, default=0.8)
    default_device = "cuda" if (shutil.which("nvidia-smi") and xgb.build_info().get("USE_CUDA", False)) else "cpu"
    parser.add_argument("--device", default=default_device)
    args = parser.parse_args()
    print(f"wrote {train_one(args)}")


if __name__ == "__main__":
    main()
