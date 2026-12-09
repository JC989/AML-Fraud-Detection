"""Aggregate 5-seed GBT runs into a protocol summary report."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Ensure direct script execution can import shared repository modules if extended later.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Protocol seeds defined in docs/CONTRACTS.md §6.
SEEDS = [0, 1, 2, 3, 4]


def summarize(values: list[float]) -> dict[str, float]:
    """Compute sample mean and standard deviation (ddof=1 when multiple seeds exist)."""
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
    }


def main() -> None:
    """Collect per-seed metrics.json files and write the aggregated summary report."""
    parser = argparse.ArgumentParser(description="Aggregate 5-seed GBT metrics")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/gbt"))
    parser.add_argument("--model-family", default="gbt", choices=["gbt"])
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()

    per_seed: dict[str, dict] = {}
    val_pr_auc: list[float] = []
    test_pr_auc: list[float] = []
    test_precision: list[float] = []
    test_recall: list[float] = []

    for seed in args.seeds:
        metrics_path = args.output_dir / f"{args.model_family}-seed-{seed}" / "metrics.json"
        if not metrics_path.exists():
            raise FileNotFoundError(f"missing seed metrics: {metrics_path}")
        data = json.loads(metrics_path.read_text())
        per_seed[str(seed)] = data
        val_pr_auc.append(float(data["validation"]["pr_auc"]))
        test_pr_auc.append(float(data["test"]["pr_auc"]))
        test_precision.append(float(data["test"]["precision_at_budget"]))
        test_recall.append(float(data["test"]["recall_at_budget"]))

    # Preserve full per-seed reports alongside cross-seed mean/std for §6 comparisons.
    summary = {
        "model_family": args.model_family,
        "seeds": list(args.seeds),
        "validation_pr_auc": summarize(val_pr_auc),
        "test_pr_auc": summarize(test_pr_auc),
        "test_precision_at_budget": summarize(test_precision),
        "test_recall_at_budget": summarize(test_recall),
        "per_seed": per_seed,
    }

    summary_dir = args.output_dir / f"{args.model_family}-summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    out_path = summary_dir / "metrics.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
