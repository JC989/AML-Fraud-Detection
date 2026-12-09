"""Train the contract-compliant static GraphSAGE model."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from static_train import train_one


def main() -> None:
    # This script is intentionally a separate entrypoint so GraphSAGE can be
    # trained, debugged, and merged independently from the GAT implementation.
    parser = argparse.ArgumentParser(description="Train static GraphSAGE")
    parser.add_argument("--data-dir", type=Path, default=Path("data/static-pipeline"))
    parser.add_argument("--preprocessing-dir", type=Path, default=Path("data/parquet"))
    parser.add_argument("--dataset", default="HI-Small")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/static"))
    # Run once for each contract seed: --seed 0, ..., --seed 4.
    parser.add_argument("--seed", type=int, default=0, choices=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=500); parser.add_argument("--patience", type=int, default=30)
    # `--heads` is ignored by GraphSAGE but kept for a matching CLI/config
    # shape with GAT, which simplifies experiment automation.
    parser.add_argument("--hidden", type=int, default=64); parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3); parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda" if __import__("torch").cuda.is_available() else "cpu")
    args = parser.parse_args(); print(f"wrote {train_one('graphsage', args)}")


if __name__ == "__main__": main()
