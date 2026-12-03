"""FastAPI shell for the AML transaction review dashboard.

The model folders currently do not contain a static-GNN scorer or trained
model packages, so scoring routes return an explicit 503 until adapters and
artifacts are supplied.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException


PROJECT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PROJECT_ROOT.parents[1]
STATIC_GNN_ROOT = Path(
    os.getenv(
        "STATIC_GNN_ROOT",
        str(WORKSPACE_ROOT / "static-gnn" / "AML-Fraud-Detection"),
    )
)
TEMPORAL_GINE_ROOT = Path(
    os.getenv("TEMPORAL_GINE_ROOT", str(WORKSPACE_ROOT / "temporal-gine"))
)
REQUIRED_PACKAGE_FILES = (
    "checkpoint.pt",
    "threshold.json",
    "config.yaml",
    "feature_scalers.json",
    "categorical_maps.json",
    "manifest.json",
    "version.json",
)

# Model-specific adapters will be registered here once their serving interfaces
# and trained packages are available.
MODEL_ADAPTERS: dict[str, Any] = {}

app = FastAPI(
    title="AML Transaction Review API",
    description="Backend API scaffold for the Streamlit transaction review dashboard.",
    version="0.1.0",
)


def _checkpoint_path(family: str, root: Path) -> Path | None:
    configured = os.getenv(f"{family.upper()}_CHECKPOINT")
    if configured:
        return Path(configured)
    runs_dir = root / "runs"
    if runs_dir.is_dir():
        candidates = sorted(runs_dir.glob("*/checkpoint.pt"))
        if candidates:
            return candidates[-1]
    return None


def _model_status(
    family: str,
    root: Path,
    implementation: Path,
    requires_events: bool = False,
) -> dict[str, Any]:
    checkpoint = _checkpoint_path(family, root)
    package_dir = checkpoint.parent if checkpoint is not None else None
    missing_package_files = (
        [
            name
            for name in REQUIRED_PACKAGE_FILES
            if package_dir is None or not (package_dir / name).is_file()
        ]
    )
    events_path = Path(
        os.getenv(
            "TEMPORAL_GINE_EVENTS",
            str(root / "data" / "parquet" / "temporal_events.pt"),
        )
    )
    missing: list[str] = []
    if not implementation.is_file():
        missing.append("model implementation")
    if checkpoint is None:
        missing.append("checkpoint path")
    missing.extend(f"package file: {name}" for name in missing_package_files)
    if requires_events and not events_path.is_file():
        missing.append("temporal event data")
    if family not in MODEL_ADAPTERS:
        missing.append("serving adapter")

    return {
        "family": family,
        "ready": not missing,
        "missing": missing,
    }


def model_status() -> dict[str, dict[str, Any]]:
    """Report whether each model family has the files and adapter it needs."""
    return {
        "static_gnn": _model_status(
            "static_gnn",
            STATIC_GNN_ROOT,
            STATIC_GNN_ROOT / "ml" / "models" / "static_gnn" / "model.py",
        ),
        "temporal_gnn": _model_status(
            "temporal_gnn",
            TEMPORAL_GINE_ROOT,
            TEMPORAL_GINE_ROOT / "ml" / "models" / "temporal_gnn" / "model.py",
            requires_events=True,
        ),
    }


def _scoring_unavailable() -> None:
    raise HTTPException(
        status_code=503,
        detail={
            "message": "Scoring is unavailable until a model package and serving adapter are configured.",
            "models": model_status(),
        },
    )


@app.get("/health")
def health() -> dict[str, Any]:
    models = model_status()
    ready = any(model["ready"] for model in models.values())
    return {"status": "ready" if ready else "degraded", "models": models}


@app.get("/models")
def models() -> dict[str, dict[str, Any]]:
    return model_status()


@app.get("/alerts")
def alerts(
    day: int | None = None,
    score_min: float = 0.0,
    score_max: float = 1.0,
    amount_min: float = 0.0,
    amount_max: float | None = None,
    payment_format: str | None = None,
    currency: str | None = None,
    bank: str | None = None,
) -> None:
    _scoring_unavailable()


@app.get("/unscored")
def unscored(day: int | None = None) -> None:
    _scoring_unavailable()


@app.get("/transactions/{edge_id}")
def transaction(edge_id: int, day: int | str | None = None) -> None:
    _scoring_unavailable()


@app.get("/transactions/{edge_id}/network")
def transaction_network(edge_id: int, day: int | str | None = None) -> None:
    _scoring_unavailable()


@app.get("/accounts/{node_id}/activity")
def account_activity(node_id: int, before_day: int | None = None) -> None:
    _scoring_unavailable()


@app.post("/transactions/{edge_id}/case-actions")
def save_case_action(edge_id: int, payload: dict[str, Any]) -> None:
    _scoring_unavailable()
