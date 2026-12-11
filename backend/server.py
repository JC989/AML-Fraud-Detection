"""FastAPI service for scoring aligned test cases across trained AML models."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sqlite3
import sys
import threading
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Protocol

import duckdb
import numpy as np
import pandas as pd
import xgboost as xgb
import torch
import yaml
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator
from torch import Tensor


BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent.parent
STATIC_GNN_ROOT = Path(
    os.getenv(
        "STATIC_GNN_ROOT",
        str(WORKSPACE_ROOT / "static-gnn" / "AML-Fraud-Detection"),
    )
)
TEMPORAL_GINE_ROOT = Path(
    os.getenv("TEMPORAL_GINE_ROOT", str(WORKSPACE_ROOT / "temporal-gine"))
)
ARTIFACT_ROOT = PROJECT_ROOT / "artifacts"
STATIC_PACKAGE_ROOT = Path(
    os.getenv(
        "STATIC_GNN_PACKAGES_DIR",
        os.getenv("MODEL_PACKAGES_DIR", str(ARTIFACT_ROOT / "static")),
    )
)
GBT_PACKAGE_ROOT = Path(
    os.getenv("GBT_MODEL_PACKAGES_DIR", str(ARTIFACT_ROOT / "gbt"))
)
TEMPORAL_PACKAGE_ROOT = Path(
    os.getenv("TEMPORAL_GINE_PACKAGES_DIR", str(ARTIFACT_ROOT / "temporal"))
)
PARQUET_DIR = Path(
    os.getenv(
        "AML_PARQUET_DIR",
        str(TEMPORAL_GINE_ROOT / "data" / "parquet"),
    )
)
EDGES_PATH = Path(os.getenv("AML_EDGES_PATH", str(PARQUET_DIR / "edges.parquet")))
NODES_PATH = Path(os.getenv("AML_NODES_PATH", str(PARQUET_DIR / "nodes.parquet")))
CLEAN_TX_PATH = Path(
    os.getenv("AML_CLEAN_TX_PATH", str(PARQUET_DIR / "clean_tx.parquet"))
)
GRAPH_DATA_PATH = Path(
    os.getenv("AML_GRAPH_DATA_PATH", str(PARQUET_DIR / "graph_data.pt"))
)
SCORE_CACHE_PATH = Path(
    os.getenv(
        "AML_SCORE_CACHE",
        str(PROJECT_ROOT / "artifacts" / "scoring" / "scores.sqlite3"),
    )
)
MODEL_PACKAGE_ROOTS = {
    "graphsage": STATIC_PACKAGE_ROOT,
    "gat": STATIC_PACKAGE_ROOT,
    "gbt": GBT_PACKAGE_ROOT,
    "temporal-gine": TEMPORAL_PACKAGE_ROOT,
}
REQUIRED_PACKAGE_FILES = (
    "checkpoint.pt",
    "threshold.json",
    "config.yaml",
    "feature_scalers.json",
    "categorical_maps.json",
    "manifest.json",
    "version.json",
)
MODEL_FAMILIES = tuple(MODEL_PACKAGE_ROOTS)
DAY_SECONDS = 86_400
DEFAULT_MODEL = os.getenv(
    "AML_DEFAULT_MODEL", os.getenv("STATIC_GNN_MODEL", "graphsage")
).lower()
DEFAULT_SEED = int(os.getenv("AML_DEFAULT_SEED", os.getenv("STATIC_GNN_SEED", "0")))
RELATED_LEAD_MODEL = os.getenv("AML_RELATED_LEAD_MODEL", "gat-seed-0")
COMPARE_DIR = Path(os.getenv("AML_COMPARE_DIR", str(ARTIFACT_ROOT / "compare")))
MODEL_DEVICE = os.getenv(
    "AML_MODEL_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"
)
TEMPORAL_EDGE_CHUNK_SIZE = int(os.getenv("TEMPORAL_GINE_EDGE_CHUNK_SIZE", "100000"))
if TEMPORAL_EDGE_CHUNK_SIZE < 1:
    raise ValueError("TEMPORAL_GINE_EDGE_CHUNK_SIZE must be a positive integer.")

app = FastAPI(
    title="AML Transaction Review API",
    description="Causal static-GNN scoring and transaction review endpoints.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get(
        "AML_CORS_ORIGINS", "http://localhost:5500,http://127.0.0.1:5500"
    ).split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_graph_lock = threading.Lock()
_edge_times_lock = threading.Lock()
_score_lock = threading.Lock()
_adapter_lock = threading.Lock()
_graph_tensors: tuple[Tensor, Tensor, Tensor] | None = None
_edge_timestamps: Tensor | None = None
_adapters: dict[str, Any] = {}


class CaseAction(BaseModel):
    decision: Literal["escalate", "false_positive", "needs_info"]
    reviewer: str
    notes: str = ""

    @field_validator("reviewer")
    @classmethod
    def reviewer_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("reviewer must not be blank")
        return value.strip()


class ModelAdapter(Protocol):
    model_id: str
    model_key: str
    threshold: float
    category_maps: dict[str, Any]

    def score_day(self, day: int) -> list[dict[str, Any]]: ...


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _query(sql: str, parameters: list[Any] | tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    connection = duckdb.connect(database=":memory:")
    try:
        result = connection.execute(sql, parameters)
        columns = [column[0] for column in result.description]
        return [dict(zip(columns, row)) for row in result.fetchall()]
    finally:
        connection.close()


def _one(sql: str, parameters: list[Any] | tuple[Any, ...] = ()) -> tuple[Any, ...] | None:
    connection = duckdb.connect(database=":memory:")
    try:
        return connection.execute(sql, parameters).fetchone()
    finally:
        connection.close()


def _query_column(
    sql: str, parameters: list[Any] | tuple[Any, ...] = ()
) -> np.ndarray:
    connection = duckdb.connect(database=":memory:")
    try:
        columns = connection.execute(sql, parameters).fetchnumpy()
        if len(columns) != 1:
            raise ValueError("Expected a query with exactly one result column.")
        return next(iter(columns.values()))
    finally:
        connection.close()


def _query_frame(
    sql: str, parameters: list[Any] | tuple[Any, ...] = ()
) -> pd.DataFrame:
    connection = duckdb.connect(database=":memory:")
    try:
        return connection.execute(sql, parameters).df()
    finally:
        connection.close()


def _package_paths() -> list[Path]:
    paths: list[Path] = []
    for family, root in MODEL_PACKAGE_ROOTS.items():
        if not root.is_dir():
            continue
        pattern = {
            "graphsage": r"graphsage-seed-\d+",
            "gat": r"gat-seed-\d+",
            "gbt": r"gbt-seed-\d+",
            "temporal-gine": r"temporal-gine-seed-\d+",
        }[family]
        paths.extend(
            path
            for path in root.iterdir()
            if path.is_dir() and re.fullmatch(pattern, path.name)
        )
    return sorted(paths)


def _package_status(path: Path) -> dict[str, Any]:
    family = path.name.split("-seed-", 1)[0]
    missing = [
        filename
        for filename in REQUIRED_PACKAGE_FILES
        if not (path / filename).is_file()
    ]
    if family == "gbt" and not (path / "model.ubj").is_file():
        missing.append("model.ubj")
    if family not in MODEL_PACKAGE_ROOTS:
        missing.append("supported model family")
    version: dict[str, Any] = {}
    if not (path / "version.json").is_file():
        missing.append("valid version metadata")
    else:
        try:
            version = _read_json(path / "version.json")
        except (OSError, json.JSONDecodeError, ValueError):
            missing.append("valid version metadata")
    return {
        "id": path.name,
        "family": family,
        "seed": int(path.name.rsplit("-", 1)[1]),
        "ready": not missing,
        "scoring_ready": not missing,
        "missing": missing,
        "version": version.get("model_version"),
    }


def model_status() -> dict[str, Any]:
    packages: list[dict[str, Any]] = []
    for path in _package_paths():
        package = _package_status(path)
        metrics_path = path / "metrics.json"
        package["metrics"] = _read_json(metrics_path) if metrics_path.is_file() else None
        if package["family"] in {"graphsage", "gat", "temporal-gine"}:
            required_data = (("edges.parquet", EDGES_PATH), ("nodes.parquet", NODES_PATH))
            required_data += (("graph_data.pt", GRAPH_DATA_PATH),)
        else:
            required_data = (("edges.parquet", EDGES_PATH), ("nodes.parquet", NODES_PATH))
        package_data_missing = [name for name, file_path in required_data if not file_path.is_file()]
        package["missing"].extend(package_data_missing)
        package["scoring_ready"] = package["scoring_ready"] and not package_data_missing
        if package["family"] == "gat" and MODEL_DEVICE.split(":", 1)[0] == "cpu":
            package["scoring_note"] = (
                "CPU scoring is disabled for days with more than 1,000,000 historical "
                "edges. Set AML_MODEL_DEVICE=cuda to score those days."
            )
        if package["family"] == "temporal-gine" and not (
            TEMPORAL_GINE_ROOT / "ml" / "models" / "temporal_gnn" / "model.py"
        ).is_file():
            package["missing"].append("TemporalGINE implementation")
            package["scoring_ready"] = False
        package["ready"] = package["scoring_ready"]
        packages.append(package)

    selected_id = f"{DEFAULT_MODEL}-seed-{DEFAULT_SEED}"
    static_packages = [p for p in packages if p["family"] in {"graphsage", "gat"}]
    gbt_packages = [p for p in packages if p["family"] == "gbt"]
    temporal_packages = [p for p in packages if p["family"] == "temporal-gine"]
    return {
        "selected_model": selected_id,
        "models": packages,
        "static_gnn": {
            "ready": any(package["scoring_ready"] for package in static_packages),
            "packages": static_packages,
        },
        "gbt": {
            "ready": any(package["scoring_ready"] for package in gbt_packages),
            "packages": gbt_packages,
        },
        "temporal_gnn": {
            "ready": any(package["scoring_ready"] for package in temporal_packages),
            "packages": temporal_packages,
        },
    }


def _package_path(model_id: str) -> Path:
    match = re.fullmatch(r"(graphsage|gat|gbt|temporal-gine)-seed-\d+", model_id)
    if match is None:
        raise HTTPException(status_code=404, detail=f"Unknown model package '{model_id}'.")
    path = MODEL_PACKAGE_ROOTS[match.group(1)] / model_id
    if not path.is_dir():
        raise HTTPException(status_code=404, detail=f"Model package '{model_id}' was not found.")
    status = _package_status(path)
    if not status["ready"]:
        raise HTTPException(
            status_code=503,
            detail={"message": "Model package is incomplete.", "missing": status["missing"]},
        )
    return path


def _resolve_model_id(model: str | None, seed: int | None) -> str:
    if model and re.fullmatch(r"(graphsage|gat|gbt|temporal-gine)-seed-\d+", model):
        if seed is not None:
            raise HTTPException(status_code=400, detail="Do not combine a package ID with seed.")
        return model
    family = (model or DEFAULT_MODEL).lower()
    selected_seed = DEFAULT_SEED if seed is None else seed
    if family not in MODEL_FAMILIES or selected_seed < 0:
        raise HTTPException(
            status_code=400,
            detail=(
                "Use model=graphsage|gat|gbt|temporal-gine and a non-negative seed."
            ),
        )
    return f"{family}-seed-{selected_seed}"


@lru_cache(maxsize=1)
def _static_model_module() -> Any:
    source = STATIC_GNN_ROOT / "ml" / "static-pipeline" / "static_train.py"
    if not source.is_file():
        raise FileNotFoundError(f"Static model implementation not found: {source}")
    sys.path.insert(0, str(STATIC_GNN_ROOT))
    spec = importlib.util.spec_from_file_location("aml_static_train", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load static model implementation from {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_static_network(package_dir: Path, device: torch.device) -> tuple[Any, str, str]:
    checkpoint_path = package_dir / "checkpoint.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    family = checkpoint.get("model_family")
    if family not in {"graphsage", "gat"}:
        raise ValueError(f"{checkpoint_path} has unsupported model_family {family!r}")
    model = _static_model_module().StaticModel(
        family,
        int(checkpoint["input_dim"]),
        int(checkpoint["edge_dim"]),
        int(checkpoint["hidden"]),
        int(checkpoint["heads"]),
    ).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    fingerprint = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    return model, family, fingerprint


def _load_graph_tensors() -> tuple[Tensor, Tensor, Tensor]:
    global _graph_tensors
    with _graph_lock:
        if _graph_tensors is not None:
            return _graph_tensors
        if not GRAPH_DATA_PATH.is_file():
            raise FileNotFoundError(f"Graph data not found: {GRAPH_DATA_PATH}")
        graph = torch.load(GRAPH_DATA_PATH, map_location="cpu", weights_only=False)
        x = graph.x
        edge_index = graph.edge_index
        edge_attr = graph.edge_attr
        del graph
        if x.ndim != 2 or edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError("graph_data.pt does not satisfy the static-GNN tensor contract")
        if edge_attr.ndim != 2 or edge_attr.shape[0] != edge_index.shape[1]:
            raise ValueError("graph_data.pt edge_attr does not align with edge_index")
        if not torch.is_floating_point(x) or not torch.is_floating_point(edge_attr):
            raise ValueError("graph_data.pt node and edge features must be floating point")
        _validate_graph_alignment(edge_index, x.shape[0])
        _graph_tensors = (x.contiguous(), edge_index.contiguous(), edge_attr.contiguous())
        return _graph_tensors


def _validate_graph_alignment(edge_index: Tensor, node_count: int) -> None:
    result = _one(
        "SELECT count(*), min(edge_id), max(edge_id), count(DISTINCT edge_id) "
        "FROM read_parquet(?)",
        [str(EDGES_PATH)],
    )
    if result is None:
        raise ValueError("Could not read the transaction edge table")
    count, minimum, maximum, unique_count = (int(value) for value in result)
    if count != edge_index.shape[1] or minimum != 0 or maximum != count - 1 or unique_count != count:
        raise ValueError("graph_data.pt edges do not align with edge_id in edges.parquet")
    node_result = _one("SELECT count(*) FROM read_parquet(?)", [str(NODES_PATH)])
    if node_result is None or int(node_result[0]) != node_count:
        raise ValueError("graph_data.pt node features do not align with nodes.parquet")
    probes = sorted({0, count // 2, count - 1})
    placeholders = ", ".join("?" for _ in probes)
    rows = _query(
        "SELECT edge_id, src_node_id, dst_node_id FROM read_parquet(?) "
        f"WHERE edge_id IN ({placeholders}) ORDER BY edge_id",
        [str(EDGES_PATH), *probes],
    )
    for row in rows:
        edge_id = int(row["edge_id"])
        if (
            int(edge_index[0, edge_id]) != int(row["src_node_id"])
            or int(edge_index[1, edge_id]) != int(row["dst_node_id"])
        ):
            raise ValueError("graph_data.pt edge order does not match edges.parquet edge_id")


def _chunked_graphsage_encode(
    model: Any,
    x: Tensor,
    edge_index: Tensor,
    chunk_size: int = 200_000,
) -> Tensor:
    """Run the trained two-layer SAGE convolutions without materializing E x H messages."""
    hidden = x
    source, target = edge_index
    for conv in (model.conv1, model.conv2):
        aggregate = torch.zeros_like(hidden)
        degree = torch.zeros(hidden.shape[0], dtype=hidden.dtype, device=hidden.device)
        for start in range(0, source.numel(), chunk_size):
            end = min(start + chunk_size, source.numel())
            source_chunk = source[start:end]
            target_chunk = target[start:end]
            aggregate.index_add_(0, target_chunk, hidden.index_select(0, source_chunk))
            degree.index_add_(
                0,
                target_chunk,
                torch.ones(target_chunk.numel(), dtype=hidden.dtype, device=hidden.device),
            )
        aggregate.div_(degree.clamp_min_(1).unsqueeze(1))
        hidden = torch.relu(conv.lin_l(aggregate) + conv.lin_r(hidden))
    return hidden


class StaticGNNAdapter:
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.package_dir = _package_path(model_id)
        self.version = _read_json(self.package_dir / "version.json")
        self.threshold_data = _read_json(self.package_dir / "threshold.json")
        self.threshold = float(self.threshold_data["threshold"])
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"{self.package_dir / 'threshold.json'} has an invalid threshold")
        self.category_maps = _read_json(self.package_dir / "categorical_maps.json")
        device_name = MODEL_DEVICE
        if device_name.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"AML_MODEL_DEVICE={device_name} requested but CUDA is unavailable")
        self.device = torch.device(device_name)
        self.model, family, self.checkpoint_hash = _load_static_network(
            self.package_dir, self.device
        )
        if family not in {"graphsage", "gat"} or model_id.split("-seed-", 1)[0] != family:
            raise ValueError(f"{self.package_dir / 'checkpoint.pt'} has a model family inconsistent with {model_id}")
        self.model_key = f"{model_id}:{self.checkpoint_hash[:16]}"
        self.family = family
        feature_scalers = _read_json(self.package_dir / "feature_scalers.json")
        edge_dim = len(feature_scalers["edge_mean"]) + sum(
            len(self.category_maps[name])
            for name in ("payment_format", "currency", "receiving_currency")
        )
        self.package_metadata = {
            "version": self.version,
            "threshold": self.threshold_data,
            "config": yaml.safe_load((self.package_dir / "config.yaml").read_text(encoding="utf-8")),
            "manifest": _read_json(self.package_dir / "manifest.json"),
            "feature_scalers": feature_scalers,
        }
        x, edge_index, edge_attr = _load_graph_tensors()
        if (
            self.model.conv1.in_channels != x.shape[1]
            or len(feature_scalers["node_mean"]) != x.shape[1]
            or edge_dim != edge_attr.shape[1]
            or self.model.scorer.net[0].in_features
            != 2 * self.model.scorer.net[0].out_features + edge_dim
        ):
            raise ValueError(f"{model_id} dimensions do not match graph_data.pt")
        self.x = x.to(self.device)
        self.edge_index = edge_index
        self.edge_attr = edge_attr

    def score_day(self, day: int) -> list[dict[str, Any]]:
        history = _one(
            "SELECT count(*), coalesce(max(edge_id), -1) FROM read_parquet(?) "
            "WHERE Timestamp // ? < ?",
            [str(EDGES_PATH), DAY_SECONDS, day],
        )
        if history is None:
            raise ValueError("Could not calculate the causal history boundary")
        history_end, last_history_id = int(history[0]), int(history[1])
        if last_history_id != history_end - 1:
            raise ValueError(
                f"edge_id order is not chronological before day {day}; refusing non-causal scoring"
            )
        targets = _query(
            "SELECT edge_id FROM read_parquet(?) "
            "WHERE split = 'test' AND Timestamp // ? = ? ORDER BY edge_id",
            [str(EDGES_PATH), DAY_SECONDS, day],
        )
        target_ids = [int(row["edge_id"]) for row in targets]
        if not target_ids:
            raise HTTPException(
                status_code=404,
                detail=f"No test-split transactions are available for scored day {day}.",
            )
        if target_ids[0] < history_end or target_ids[-1] >= self.edge_index.shape[1]:
            raise ValueError("Target transactions do not align with the causal graph boundary")

        if self.family == "gat" and self.device.type == "cpu" and history_end > 1_000_000:
            raise HTTPException(
                status_code=503,
                detail=(
                    "GAT inference on this graph requires more CPU memory than the "
                    "server safely allocates. Set AML_MODEL_DEVICE=cuda or select GraphSAGE."
                ),
            )
        history_edge_index = self.edge_index[:, :history_end].to(self.device)
        target_index = torch.tensor(target_ids, dtype=torch.long)
        target_edge_index = self.edge_index.index_select(1, target_index).to(self.device)
        target_edge_attr = self.edge_attr.index_select(0, target_index).to(self.device)
        with torch.inference_mode():
            if self.family == "graphsage":
                embeddings = _chunked_graphsage_encode(
                    self.model, self.x, history_edge_index
                )
            else:
                history_edge_attr = self.edge_attr[:history_end].to(self.device)
                embeddings = self.model.encode(
                    self.x, history_edge_index, history_edge_attr
                )
            logits = self.model.scorer(embeddings, target_edge_index, target_edge_attr)
            scores = torch.sigmoid(logits).clamp_(0, 1).cpu().numpy()
        return [
            {
                "edge_id": edge_id,
                "score": float(score),
                "threshold": self.threshold,
                "flagged": bool(score >= self.threshold),
            }
            for edge_id, score in zip(target_ids, scores)
        ]


class GBTAdapter:
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.package_dir = _package_path(model_id)
        self.version = _read_json(self.package_dir / "version.json")
        self.threshold_data = _read_json(self.package_dir / "threshold.json")
        self.threshold = float(self.threshold_data["threshold"])
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"{self.package_dir / 'threshold.json'} has an invalid threshold")
        self.category_maps = _read_json(self.package_dir / "categorical_maps.json")
        self.config = yaml.safe_load(
            (self.package_dir / "config.yaml").read_text(encoding="utf-8")
        )
        checkpoint = torch.load(
            self.package_dir / "checkpoint.pt", map_location="cpu", weights_only=False
        )
        if checkpoint.get("model_family") != "gbt":
            raise ValueError(f"{self.package_dir / 'checkpoint.pt'} is not a GBT package")
        self.feature_cols = list(checkpoint["feature_cols"])
        self.edge_categorical_cols = list(checkpoint["edge_categorical_cols"])
        self.edge_continuous_cols = list(checkpoint["edge_continuous_cols"])
        settings = self.config["feature_settings"]
        self.node_feature_cols = list(settings["node_feature_cols"])
        self.edge_feature_cols = set(
            self.edge_categorical_cols + self.edge_continuous_cols
        )
        if not self.feature_cols or any(
            not isinstance(name, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name)
            for name in self.feature_cols
        ):
            raise ValueError(f"{self.package_dir / 'checkpoint.pt'} has invalid feature names")
        self.best_iteration = int(
            self.config.get(
                "best_iteration",
                checkpoint.get("best_iteration", 0),
            )
        )
        self.booster = xgb.Booster()
        self.booster.load_model(str(self.package_dir / "model.ubj"))
        fingerprint = hashlib.sha256((self.package_dir / "model.ubj").read_bytes()).hexdigest()
        self.model_key = f"{model_id}:{fingerprint[:16]}"
        self.package_metadata = {
            "version": self.version,
            "threshold": self.threshold_data,
            "config": self.config,
            "manifest": _read_json(self.package_dir / "manifest.json"),
            "feature_scalers": _read_json(self.package_dir / "feature_scalers.json"),
        }

    def score_day(self, day: int) -> list[dict[str, Any]]:
        expressions: list[str] = []
        for name in self.feature_cols:
            if name in self.edge_feature_cols:
                source, column = "e", name
            elif name.startswith("src_") and name[4:] in self.node_feature_cols:
                source, column = "src", name[4:]
            elif name.startswith("dst_") and name[4:] in self.node_feature_cols:
                source, column = "dst", name[4:]
            else:
                raise ValueError(f"Unsupported GBT feature column {name!r}")
            if source == "e":
                expressions.append(f'{source}."{column}" AS "{name}"')
            else:
                expressions.append(
                    f'coalesce({source}."{column}", 0)::FLOAT AS "{name}"'
                )

        frame = _query_frame(
            f"""
            WITH hist AS (
                SELECT src_node_id, dst_node_id, Timestamp // ? AS edge_day,
                       log_amount::DOUBLE AS log_amount,
                       is_cross_bank, is_cross_currency, is_self_loop,
                       log_gap_src_prev_in, currency_id
                FROM read_parquet(?)
                WHERE Timestamp // ? < ?
            ),
            out_daily AS (
                SELECT src_node_id AS node_id, edge_day,
                       count(*)::DOUBLE AS daily_out,
                       count(DISTINCT dst_node_id)::DOUBLE AS daily_fanout
                FROM hist GROUP BY src_node_id, edge_day
            ),
            in_daily AS (
                SELECT dst_node_id AS node_id, edge_day,
                       count(DISTINCT src_node_id)::DOUBLE AS daily_fanin
                FROM hist GROUP BY dst_node_id, edge_day
            ),
            out_stats AS (
                SELECT src_node_id AS node_id,
                       count(*)::DOUBLE AS out_degree,
                       sum(log_amount)::DOUBLE AS sum_log_sent,
                       sum(log_amount * log_amount)::DOUBLE AS sum_log_sent_sq,
                       max(log_amount)::DOUBLE AS max_log_sent,
                       sum(is_cross_bank)::DOUBLE AS cum_cross_bank,
                       sum(is_cross_currency)::DOUBLE AS cum_cross_currency,
                       sum(is_self_loop)::DOUBLE AS cum_self_loop,
                       coalesce(
                           sum((log_gap_src_prev_in < ln(1.0 + {DAY_SECONDS}))::BIGINT)
                               FILTER (WHERE is_self_loop = 0),
                           0
                       )::DOUBLE AS cum_pt_num,
                       count(*) FILTER (WHERE is_self_loop = 0)::DOUBLE AS cum_pt_den
                FROM hist GROUP BY src_node_id
            ),
            in_stats AS (
                SELECT dst_node_id AS node_id,
                       count(*)::DOUBLE AS in_degree,
                       sum(log_amount)::DOUBLE AS sum_log_recv,
                       sum(log_amount * log_amount)::DOUBLE AS sum_log_recv_sq,
                       max(log_amount)::DOUBLE AS max_log_recv
                FROM hist GROUP BY dst_node_id
            ),
            counterparties AS (
                SELECT src_node_id AS node_id,
                       count(DISTINCT dst_node_id)::DOUBLE AS unique_counterparties
                FROM hist GROUP BY src_node_id
            ),
            outgoing_currencies AS (
                SELECT src_node_id AS node_id,
                       count(DISTINCT currency_id)::DOUBLE AS count
                FROM hist GROUP BY src_node_id
            ),
            incoming_currencies AS (
                SELECT dst_node_id AS node_id,
                       count(DISTINCT currency_id)::DOUBLE AS count
                FROM hist GROUP BY dst_node_id
            ),
            out_daily_rollup AS (
                SELECT node_id,
                       sum((daily_out > 0)::BIGINT)::DOUBLE AS active_days_out,
                       max(daily_out)::DOUBLE AS max_daily_out,
                       max(daily_fanout)::DOUBLE AS max_daily_fanout
                FROM out_daily GROUP BY node_id
            ),
            in_daily_rollup AS (
                SELECT node_id, max(daily_fanin)::DOUBLE AS max_daily_fanin
                FROM in_daily GROUP BY node_id
            ),
            node_ids AS (
                SELECT node_id FROM out_stats
                UNION
                SELECT node_id FROM in_stats
            ),
            node_features AS (
                SELECT n.node_id,
                       coalesce(o.out_degree, 0)::FLOAT AS out_degree,
                       coalesce(i.in_degree, 0)::FLOAT AS in_degree,
                       coalesce(cp.unique_counterparties, 0)::FLOAT AS unique_counterparties,
                       coalesce(o.sum_log_sent, 0)::FLOAT AS sum_log_sent,
                       coalesce(i.sum_log_recv, 0)::FLOAT AS sum_log_recv,
                       (CASE WHEN o.out_degree > 0 THEN o.sum_log_sent / o.out_degree ELSE 0 END)::FLOAT AS mean_log_sent,
                       (CASE WHEN i.in_degree > 0 THEN i.sum_log_recv / i.in_degree ELSE 0 END)::FLOAT AS mean_log_recv,
                       (coalesce(oc.count, 0) + coalesce(ic.count, 0))::FLOAT AS currency_diversity,
                       coalesce(o.max_log_sent, 0)::FLOAT AS max_log_sent,
                       coalesce(i.max_log_recv, 0)::FLOAT AS max_log_recv,
                       (CASE WHEN o.out_degree > 1 THEN sqrt(greatest(0.0, (o.sum_log_sent_sq - o.sum_log_sent * o.sum_log_sent / o.out_degree) / (o.out_degree - 1.0))) ELSE 0 END)::FLOAT AS std_log_sent,
                       (CASE WHEN i.in_degree > 1 THEN sqrt(greatest(0.0, (i.sum_log_recv_sq - i.sum_log_recv * i.sum_log_recv / i.in_degree) / (i.in_degree - 1.0))) ELSE 0 END)::FLOAT AS std_log_recv,
                       (CASE WHEN o.out_degree > 0 THEN o.cum_cross_bank / o.out_degree ELSE 0 END)::FLOAT AS cross_bank_out_ratio,
                       (CASE WHEN o.out_degree > 0 THEN o.cum_cross_currency / o.out_degree ELSE 0 END)::FLOAT AS cross_currency_out_ratio,
                       (CASE WHEN o.out_degree > 0 THEN o.cum_self_loop / o.out_degree ELSE 0 END)::FLOAT AS self_loop_ratio,
                       (CASE WHEN o.cum_pt_den > 0 THEN o.cum_pt_num / o.cum_pt_den ELSE 0 END)::FLOAT AS pass_through_ratio,
                       coalesce(od.active_days_out, 0)::FLOAT AS active_days_out,
                       coalesce(od.max_daily_out, 0)::FLOAT AS max_daily_out,
                       coalesce(od.max_daily_fanout, 0)::FLOAT AS max_daily_fanout,
                       coalesce(idr.max_daily_fanin, 0)::FLOAT AS max_daily_fanin
                FROM node_ids n
                LEFT JOIN out_stats o USING (node_id)
                LEFT JOIN in_stats i USING (node_id)
                LEFT JOIN counterparties cp USING (node_id)
                LEFT JOIN outgoing_currencies oc USING (node_id)
                LEFT JOIN incoming_currencies ic USING (node_id)
                LEFT JOIN out_daily_rollup od USING (node_id)
                LEFT JOIN in_daily_rollup idr USING (node_id)
            )
            SELECT e.edge_id, {", ".join(expressions)}
            FROM read_parquet(?) e
            LEFT JOIN node_features src ON src.node_id=e.src_node_id
            LEFT JOIN node_features dst ON dst.node_id=e.dst_node_id
            WHERE e.split='test' AND e.Timestamp // ? = ?
            ORDER BY e.edge_id
            """,
            [
                DAY_SECONDS,
                str(EDGES_PATH),
                DAY_SECONDS,
                day,
                str(EDGES_PATH),
                DAY_SECONDS,
                day,
            ],
        )
        if frame.empty:
            raise HTTPException(
                status_code=404,
                detail=f"No test-split transactions are available for scored day {day}.",
            )
        target_ids = frame.pop("edge_id").to_numpy(dtype=np.int64)
        for column in self.edge_categorical_cols:
            map_key = self.category_maps["columns"][column]
            categories = list(range(len(self.category_maps[map_key])))
            frame[column] = pd.Categorical(
                frame[column].astype(np.int64),
                dtype=pd.CategoricalDtype(categories=categories, ordered=False),
            )
        for column in self.feature_cols:
            if column not in self.edge_categorical_cols:
                frame[column] = frame[column].astype(np.float32)
        matrix = xgb.DMatrix(
            frame[self.feature_cols],
            enable_categorical=True,
            feature_names=self.feature_cols,
        )
        logits = self.booster.predict(
            matrix,
            output_margin=True,
            iteration_range=(0, self.best_iteration + 1),
        )
        scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -80, 80)))
        return [
            {
                "edge_id": int(edge_id),
                "score": float(score),
                "threshold": self.threshold,
                "flagged": bool(score >= self.threshold),
            }
            for edge_id, score in zip(target_ids, scores)
        ]


@lru_cache(maxsize=1)
def _temporal_model_module() -> Any:
    source = TEMPORAL_GINE_ROOT / "ml" / "models" / "temporal_gnn" / "model.py"
    if not source.is_file():
        raise FileNotFoundError(f"TemporalGINE implementation not found: {source}")

    prior_ml_modules = {
        name: module
        for name, module in sys.modules.items()
        if name == "ml" or name.startswith("ml.")
    }
    for name in prior_ml_modules:
        del sys.modules[name]
    sys.path.insert(0, str(TEMPORAL_GINE_ROOT))
    spec = importlib.util.spec_from_file_location("aml_temporal_model", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load TemporalGINE implementation from {source}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        for name in list(sys.modules):
            if (name == "ml" or name.startswith("ml.")) and name not in prior_ml_modules:
                del sys.modules[name]
        sys.modules.update(prior_ml_modules)
        sys.path.remove(str(TEMPORAL_GINE_ROOT))
    return module


class TemporalHistoryGraph:
    def __init__(self, src: Tensor, dst: Tensor, timestamps: Tensor, messages: Tensor) -> None:
        self.src = src
        self.dst = dst
        self.timestamps = timestamps
        self.messages = messages

    def graph(
        self,
        ref_time: int,
        msg_dim: int,
        bidirectional: bool,
        device: torch.device,
        window_seconds: int | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if self.messages.ndim != 2 or self.messages.shape[1] != msg_dim:
            raise ValueError("TemporalGINE history messages do not match the model layout")
        src, dst = self.src.to(device), self.dst.to(device)
        timestamps, messages = self.timestamps.to(device), self.messages.to(device)
        if timestamps.numel() and int(timestamps.max()) >= ref_time:
            raise ValueError(f"history contains events at or after ref_time={ref_time}")
        if window_seconds is not None and timestamps.numel():
            keep = timestamps >= ref_time - window_seconds
            src, dst = src[keep], dst[keep]
            timestamps, messages = timestamps[keep], messages[keep]
        age = (ref_time - timestamps).to(torch.float32)
        edge_index = torch.stack((src, dst))
        direction = torch.zeros((len(timestamps), 1), device=device)
        if bidirectional:
            edge_index = torch.cat((edge_index, edge_index.flip(0)), dim=1)
            messages = torch.cat((messages, messages), dim=0)
            age = torch.cat((age, age))
            direction = torch.cat((direction, torch.ones_like(direction)))
        return edge_index, messages, age, direction


def _load_edge_timestamps() -> Tensor:
    global _edge_timestamps
    with _edge_times_lock:
        if _edge_timestamps is not None:
            return _edge_timestamps
        values = _query_column(
            "SELECT Timestamp FROM read_parquet(?) ORDER BY edge_id",
            [str(EDGES_PATH)],
        )
        timestamps = torch.as_tensor(values, dtype=torch.long)
        if timestamps.numel() != _load_graph_tensors()[1].shape[1]:
            raise ValueError("Timestamp rows do not align with graph_data.pt edge order")
        if timestamps.numel() > 1 and not bool((timestamps[1:] >= timestamps[:-1]).all()):
            raise ValueError("edge_id order is not chronological; refusing TemporalGINE scoring")
        _edge_timestamps = timestamps
        return timestamps


class TemporalGINEAdapter:
    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self.package_dir = _package_path(model_id)
        self.version = _read_json(self.package_dir / "version.json")
        self.threshold_data = _read_json(self.package_dir / "threshold.json")
        self.threshold = float(self.threshold_data["threshold"])
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"{self.package_dir / 'threshold.json'} has an invalid threshold")
        self.category_maps = _read_json(self.package_dir / "categorical_maps.json")
        scalers = _read_json(self.package_dir / "feature_scalers.json")
        layout = {
            "node": scalers["node_feature_cols"],
            "edge_continuous": scalers["edge_continuous_cols"],
            "edge_categorical": [
                [column, len(self.category_maps[self.category_maps["columns"][column]])]
                for column in (
                    "payment_format_id",
                    "currency_id",
                    "receiving_currency_id",
                )
            ],
        }
        self.device = torch.device(MODEL_DEVICE)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"AML_MODEL_DEVICE={MODEL_DEVICE} requested but CUDA is unavailable")
        module = _temporal_model_module()
        self.model, checkpoint = module.load_checkpoint(
            self.package_dir / "checkpoint.pt", layout, self.device
        )
        self.edge_batch_type = module.EventBatch
        self.model_key = (
            f"{model_id}:{hashlib.sha256((self.package_dir / 'checkpoint.pt').read_bytes()).hexdigest()[:16]}"
        )
        self.family = "temporal-gine"
        self.x, self.edge_index, self.edge_attr = _load_graph_tensors()
        if (
            self.model.node_in.in_features != self.x.shape[1]
            or self.model.msg_dim != self.edge_attr.shape[1]
            or int(checkpoint["node_dim"]) != self.x.shape[1]
        ):
            raise ValueError(f"{model_id} dimensions do not match graph_data.pt")
        self.x = self.x.to(self.device)
        self.package_metadata = {
            "version": self.version,
            "threshold": self.threshold_data,
            "config": yaml.safe_load(
                (self.package_dir / "config.yaml").read_text(encoding="utf-8")
            ),
            "manifest": _read_json(self.package_dir / "manifest.json"),
            "feature_scalers": scalers,
        }

    def score_day(self, day: int) -> list[dict[str, Any]]:
        boundary = _one(
            "SELECT count(*), coalesce(max(edge_id), -1) FROM read_parquet(?) "
            "WHERE Timestamp // ? < ?",
            [str(EDGES_PATH), DAY_SECONDS, day],
        )
        if boundary is None:
            raise ValueError("Could not calculate the TemporalGINE history boundary")
        history_end, last_history_id = int(boundary[0]), int(boundary[1])
        if last_history_id != history_end - 1:
            raise ValueError(
                f"edge_id order is not chronological before day {day}; refusing non-causal scoring"
            )
        target_ids = _query_column(
            "SELECT edge_id FROM read_parquet(?) "
            "WHERE split='test' AND Timestamp // ? = ? ORDER BY edge_id",
            [str(EDGES_PATH), DAY_SECONDS, day],
        ).astype(np.int64)
        if not target_ids.size:
            raise HTTPException(
                status_code=404,
                detail=f"No test-split transactions are available for scored day {day}.",
            )
        if target_ids[0] < history_end or target_ids[-1] >= self.edge_index.shape[1]:
            raise ValueError("Target transactions do not align with the causal graph boundary")

        timestamps = _load_edge_timestamps()
        history = TemporalHistoryGraph(
            self.edge_index[0, :history_end],
            self.edge_index[1, :history_end],
            timestamps[:history_end],
            self.edge_attr[:history_end],
        )
        target_index = torch.as_tensor(target_ids, dtype=torch.long)
        target_timestamps = timestamps.index_select(0, target_index)
        targets = self.edge_batch_type(
            src=self.edge_index[0].index_select(0, target_index),
            dst=self.edge_index[1].index_select(0, target_index),
            t=target_timestamps,
            msg=self.edge_attr.index_select(0, target_index),
            edge_id=target_index,
            day=torch.full_like(target_index, day),
        )
        reference_time = day * DAY_SECONDS
        with torch.inference_mode():
            embeddings = self.model.encode(
                self.x,
                history,
                reference_time,
                edge_chunk_size=TEMPORAL_EDGE_CHUNK_SIZE,
            )
            logits = self.model.score(embeddings, targets)
            scores = torch.sigmoid(logits).clamp_(0, 1).cpu().numpy()
        return [
            {
                "edge_id": int(edge_id),
                "score": float(score),
                "threshold": self.threshold,
                "flagged": bool(score >= self.threshold),
            }
            for edge_id, score in zip(target_ids, scores)
        ]


def _get_adapter(model_id: str) -> Any:
    with _adapter_lock:
        if model_id not in _adapters:
            family = model_id.split("-seed-", 1)[0]
            adapter_type = {
                "graphsage": StaticGNNAdapter,
                "gat": StaticGNNAdapter,
                "gbt": GBTAdapter,
                "temporal-gine": TemporalGINEAdapter,
            }.get(family)
            if adapter_type is None:
                raise HTTPException(status_code=404, detail=f"Unknown model package '{model_id}'.")
            _adapters[model_id] = adapter_type(model_id)
        return _adapters[model_id]


class ScoreCache:
    def __init__(self, path: Path) -> None:
        self.path = path

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=30)
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS score_runs (
                model_key TEXT NOT NULL,
                day INTEGER NOT NULL,
                threshold REAL NOT NULL,
                count INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (model_key, day)
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS scores (
                model_key TEXT NOT NULL,
                day INTEGER NOT NULL,
                edge_id INTEGER NOT NULL,
                score REAL NOT NULL,
                flagged INTEGER NOT NULL,
                PRIMARY KEY (model_key, day, edge_id)
            )
            """
        )
        return connection

    def summary(self, model_key: str, day: int) -> dict[str, Any] | None:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT threshold, count, created_at FROM score_runs WHERE model_key=? AND day=?",
                (model_key, day),
            ).fetchone()
            if row is None:
                return None
            return {"threshold": row[0], "count": row[1], "created_at": row[2]}
        finally:
            connection.close()

    def save(
        self, model_key: str, day: int, values: list[dict[str, Any]], threshold: float
    ) -> dict[str, Any]:
        created_at = datetime.now(timezone.utc).isoformat()
        connection = self._connect()
        try:
            with connection:
                connection.executemany(
                    "INSERT OR REPLACE INTO scores VALUES (?, ?, ?, ?, ?)",
                    [
                        (model_key, day, item["edge_id"], item["score"], int(item["flagged"]))
                        for item in values
                    ],
                )
                connection.execute(
                    "INSERT OR REPLACE INTO score_runs VALUES (?, ?, ?, ?, ?)",
                    (model_key, day, threshold, len(values), created_at),
                )
        finally:
            connection.close()
        return {"threshold": threshold, "count": len(values), "created_at": created_at}

    def page(
        self,
        model_key: str,
        day: int,
        limit: int,
        offset: int,
        score_min: float = 0.0,
        score_max: float = 1.0,
        flagged_only: bool = False,
    ) -> tuple[list[dict[str, Any]], int]:
        connection = self._connect()
        try:
            condition = "model_key=? AND day=? AND score BETWEEN ? AND ?"
            parameters: list[Any] = [model_key, day, score_min, score_max]
            if flagged_only:
                condition += " AND flagged=1"
            total = int(
                connection.execute(
                    f"SELECT count(*) FROM scores WHERE {condition}", parameters
                ).fetchone()[0]
            )
            rows = connection.execute(
                f"SELECT edge_id, score, flagged FROM scores WHERE {condition} "
                "ORDER BY score DESC, edge_id LIMIT ? OFFSET ?",
                [*parameters, limit, offset],
            ).fetchall()
            return (
                [
                    {"edge_id": row[0], "score": row[1], "flagged": bool(row[2])}
                    for row in rows
                ],
                total,
            )
        finally:
            connection.close()

    def by_ids(
        self, model_key: str, day: int, edge_ids: list[int]
    ) -> dict[int, dict[str, Any]]:
        if not edge_ids:
            return {}
        placeholders = ", ".join("?" for _ in edge_ids)
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT edge_id, score, flagged FROM scores "
                f"WHERE model_key=? AND day=? AND edge_id IN ({placeholders})",
                [model_key, day, *edge_ids],
            ).fetchall()
        finally:
            connection.close()
        return {
            int(row[0]): {"score": float(row[1]), "flagged": bool(row[2])}
            for row in rows
        }

    def aligned_page(
        self, model_key: str, day: int, limit: int, offset: int
    ) -> tuple[list[dict[str, Any]], int]:
        connection = self._connect()
        try:
            total = int(
                connection.execute(
                    "SELECT count(*) FROM scores WHERE model_key=? AND day=?",
                    (model_key, day),
                ).fetchone()[0]
            )
            rows = connection.execute(
                "SELECT edge_id, score, flagged FROM scores "
                "WHERE model_key=? AND day=? ORDER BY edge_id LIMIT ? OFFSET ?",
                (model_key, day, limit, offset),
            ).fetchall()
            return (
                [
                    {"edge_id": int(row[0]), "score": float(row[1]), "flagged": bool(row[2])}
                    for row in rows
                ],
                total,
            )
        finally:
            connection.close()


_score_cache = ScoreCache(SCORE_CACHE_PATH)


def _resolve_day(day: int | str | None) -> int:
    if day is None or day == "latest":
        result = _one(
            "SELECT max(Timestamp // ?) FROM read_parquet(?) WHERE split='test'",
            [DAY_SECONDS, str(EDGES_PATH)],
        )
        if result is None or result[0] is None:
            raise HTTPException(status_code=404, detail="No test-split days are available.")
        return int(result[0])
    try:
        value = int(day)
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=400, detail="day must be a non-negative integer.") from error
    if value < 0:
        raise HTTPException(status_code=400, detail="day must be a non-negative integer.")
    return value


def _score_day(
    day: int | str | None, model: str | None, seed: int | None
) -> tuple[str, int, ModelAdapter, dict[str, Any]]:
    scored_day = _resolve_day(day)
    model_id = _resolve_model_id(model, seed)
    adapter = _get_adapter(model_id)
    with _score_lock:
        summary = _score_cache.summary(adapter.model_key, scored_day)
        if summary is None:
            values = adapter.score_day(scored_day)
            summary = _score_cache.save(
                adapter.model_key, scored_day, values, adapter.threshold
            )
    return model_id, scored_day, adapter, summary


def _transaction_rows(edge_ids: list[int]) -> list[dict[str, Any]]:
    if not edge_ids:
        return []
    placeholders = ", ".join("?" for _ in edge_ids)
    return _query(
        """
        SELECT e.edge_id, e.src_node_id, e.dst_node_id, e.Timestamp,
               e.amount_paid, e.amount_received, e.payment_format,
               e.payment_format_id, e.currency_id, e.receiving_currency_id,
               e.is_cross_currency, e.is_cross_bank, e.is_self_loop,
               src.Bank_ID AS sender_bank, src.Account_String AS sender_account,
               dst.Bank_ID AS receiver_bank, dst.Account_String AS receiver_account
        FROM read_parquet(?) e
        LEFT JOIN read_parquet(?) src ON src.node_id=e.src_node_id
        LEFT JOIN read_parquet(?) dst ON dst.node_id=e.dst_node_id
        WHERE e.edge_id IN (
        """
        + placeholders
        + ")",
        [str(EDGES_PATH), str(NODES_PATH), str(NODES_PATH), *edge_ids],
    )


def _name_for_id(mapping: dict[str, Any], value: Any) -> str | None:
    reverse = {int(index): name for name, index in mapping.items()}
    return reverse.get(int(value)) if value is not None else None


def _transaction_item(
    row: dict[str, Any],
    category_maps: dict[str, Any],
    score: float | None = None,
    threshold: float | None = None,
) -> dict[str, Any]:
    day = int(row["Timestamp"]) // DAY_SECONDS
    signals = []
    if row["is_cross_currency"]:
        signals.append("Cross-currency transfer")
    if row["is_cross_bank"]:
        signals.append("Cross-bank transfer")
    if row["is_self_loop"]:
        signals.append("Self-transfer")
    item: dict[str, Any] = {
        "edge_id": int(row["edge_id"]),
        "day": day,
        "sender_node_id": int(row["src_node_id"]),
        "receiver_node_id": int(row["dst_node_id"]),
        "sender": f"{row['sender_bank']} · {row['sender_account']}",
        "receiver": f"{row['receiver_bank']} · {row['receiver_account']}",
        "amount_paid": float(row["amount_paid"]),
        "amount_received": float(row["amount_received"]),
        "payment_format": row["payment_format"],
        "payment_currency": _name_for_id(category_maps["currency"], row["currency_id"]),
        "receiving_currency": _name_for_id(
            category_maps["receiving_currency"], row["receiving_currency_id"]
        ),
        "signals": signals,
    }
    if score is not None:
        item["score"] = float(score)
        item["flagged"] = threshold is not None and score >= threshold
    return item


@app.get("/health")
def health() -> dict[str, Any]:
    status = model_status()
    selected_id = status["selected_model"]
    selected = next((p for p in status["models"] if p["id"] == selected_id), None)
    ready = bool(selected and selected["scoring_ready"])
    return {
        "status": "ready" if ready else "degraded",
        "selected_model": selected_id,
        "model_status": status,
    }


@app.get("/models")
def models() -> dict[str, Any]:
    return model_status()


@app.get("/models/{model_id}/artifacts")
def model_artifacts(model_id: str) -> dict[str, Any]:
    package_dir = _package_path(model_id)
    return {
        "model_id": model_id,
        "version": _read_json(package_dir / "version.json"),
        "config": yaml.safe_load((package_dir / "config.yaml").read_text(encoding="utf-8")),
        "threshold": _read_json(package_dir / "threshold.json"),
        "manifest": _read_json(package_dir / "manifest.json"),
        "feature_scalers": _read_json(package_dir / "feature_scalers.json"),
        "categorical_maps": _read_json(package_dir / "categorical_maps.json"),
        "metrics": _read_json(package_dir / "metrics.json"),
        "run": _read_json(package_dir / "run.json"),
    }


@app.get("/model-results")
def model_results() -> dict[str, Any]:
    summaries = {
        "graphsage": (STATIC_PACKAGE_ROOT, "graphsage-summary"),
        "gat": (STATIC_PACKAGE_ROOT, "gat-summary"),
        "gbt": (GBT_PACKAGE_ROOT, "gbt-summary"),
        "temporal-gine": (TEMPORAL_PACKAGE_ROOT, "temporal-gine-summary"),
    }
    results = []
    for family, (root, directory) in summaries.items():
        path = root / directory / "metrics.json"
        results.append(
            {
                "family": family,
                "metrics": _read_json(path) if path.is_file() else None,
            }
        )
    return {
        "dataset": "HI-Small",
        "split": "test",
        "results": results,
    }


def _comparison_summary(report: dict[str, Any]) -> dict[str, Any]:
    """Mean results of one GBT-versus-candidate report, plus per-seed case-expansion wins."""
    per_seed = report.get("per_seed") or {}
    seeds = per_seed.values() if isinstance(per_seed, dict) else per_seed
    expansion = [seed["case_expansion"] for seed in seeds if "case_expansion" in seed]
    reference_pr_auc = [
        seed["headline"]["a"]["pr_auc"]
        for seed in seeds
        if "pr_auc" in seed.get("headline", {}).get("a", {})
    ]
    return {
        "models": report["models"],
        "decision": report["decision"],
        "mean": report["mean"],
        "seeds": len(expansion),
        "reference_test_pr_auc_by_seed": reference_pr_auc,
        "case_expansion_seed_wins": sum(
            item["b_linked"]["precision"] > item["a_ranked_linked"]["precision"]
            for item in expansion
        ),
    }


@app.get("/model-comparison")
def model_comparison() -> dict[str, Any]:
    """Saved test comparisons of GBT against each GNN on the shared edges build."""
    paths = sorted(COMPARE_DIR.glob("gbt_vs_*.json"))
    if not paths:
        raise HTTPException(
            status_code=503,
            detail=f"No model comparison reports were found in {COMPARE_DIR}.",
        )
    return {
        "dataset": "HI-Small",
        "split": "test",
        "comparisons": [_comparison_summary(_read_json(path)) for path in paths],
    }


@app.get("/score")
def score(
    day: int | None = None,
    model: str | None = None,
    seed: int | None = Query(default=None, ge=0),
    limit: int = Query(default=500, ge=1, le=5000),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    model_id, scored_day, adapter, summary = _score_day(day, model, seed)
    items, _ = _score_cache.page(
        adapter.model_key, scored_day, limit=limit, offset=offset
    )
    return {
        "model": model_id,
        "day": scored_day,
        "threshold": adapter.threshold,
        "score_semantics": "ranking aid; not a calibrated probability or verdict",
        "count": summary["count"],
        "limit": limit,
        "offset": offset,
        "items": items,
    }


@app.get("/score/compare")
def compare_scores(
    day: int | None = None,
    models: list[str] | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=5000),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    model_ids = models or [
        "gbt-seed-0",
        "graphsage-seed-0",
        "temporal-gine-seed-0",
    ]
    if len(model_ids) < 2:
        raise HTTPException(status_code=400, detail="Choose at least two models to compare.")
    if len(set(model_ids)) != len(model_ids):
        raise HTTPException(status_code=400, detail="Model IDs must be unique.")

    resolved_models = [_resolve_model_id(model_id, None) for model_id in model_ids]
    if len(set(resolved_models)) != len(resolved_models):
        raise HTTPException(status_code=400, detail="Model IDs must be unique.")
    scored_day = _resolve_day(day)
    pages: dict[str, list[dict[str, Any]]] = {}
    thresholds: dict[str, float] = {}
    total_count: int | None = None
    for resolved_id in resolved_models:
        actual_id, _, adapter, _ = _score_day(scored_day, resolved_id, None)
        values, count = _score_cache.aligned_page(
            adapter.model_key, scored_day, limit=limit, offset=offset
        )
        if total_count is not None and count != total_count:
            raise HTTPException(
                status_code=409,
                detail="Selected model packages do not score the same test cases for this day.",
            )
        total_count = count
        pages[actual_id] = values
        thresholds[actual_id] = adapter.threshold

    reference_ids = [item["edge_id"] for item in pages[resolved_models[0]]]
    if any(
        [item["edge_id"] for item in page] != reference_ids
        for page in pages.values()
    ):
        raise HTTPException(
            status_code=409,
            detail="Selected model packages returned different test transaction IDs.",
        )
    items = [
        {
            "edge_id": edge_id,
            "scores": {
                model_id: {
                    "score": float(pages[model_id][index]["score"]),
                    "flagged": bool(pages[model_id][index]["flagged"]),
                    "threshold": thresholds[model_id],
                }
                for model_id in pages
            },
        }
        for index, edge_id in enumerate(reference_ids)
    ]
    return {
        "day": scored_day,
        "models": resolved_models,
        "count": total_count or 0,
        "limit": limit,
        "offset": offset,
        "score_semantics": "ranking aid; not a calibrated probability or verdict",
        "items": items,
    }


@app.get("/alerts")
def alerts(
    day: int | None = None,
    score_min: float = Query(default=0.0, ge=0.0, le=1.0),
    score_max: float = Query(default=1.0, ge=0.0, le=1.0),
    amount_min: float = Query(default=0.0, ge=0.0),
    amount_max: float | None = Query(default=None, ge=0.0),
    payment_format: str | None = None,
    currency: str | None = None,
    bank: str | None = None,
    model: str | None = None,
    seed: int | None = Query(default=None, ge=0),
) -> dict[str, Any]:
    if score_min > score_max:
        raise HTTPException(status_code=400, detail="score_min must not exceed score_max.")
    if amount_max is not None and amount_max > 0 and amount_min > amount_max:
        raise HTTPException(status_code=400, detail="amount_min must not exceed amount_max.")
    model_id, scored_day, adapter, _ = _score_day(day, model, seed)
    scores, _ = _score_cache.page(
        adapter.model_key,
        scored_day,
        limit=100_000,
        offset=0,
        score_min=score_min,
        score_max=score_max,
        flagged_only=True,
    )
    score_by_id = {int(item["edge_id"]): float(item["score"]) for item in scores}
    rows = _transaction_rows(list(score_by_id))
    items = []
    for row in rows:
        score_value = score_by_id[int(row["edge_id"])]
        item = _transaction_item(row, adapter.category_maps, score_value, adapter.threshold)
        if item["amount_paid"] < amount_min:
            continue
        if amount_max is not None and amount_max > 0 and item["amount_paid"] > amount_max:
            continue
        if payment_format and payment_format.casefold() not in item["payment_format"].casefold():
            continue
        if currency and currency.casefold() not in (
            f"{item['payment_currency']} {item['receiving_currency']}".casefold()
        ):
            continue
        if bank and bank.casefold() not in (
            f"{row['sender_bank']} {row['receiver_bank']}".casefold()
        ):
            continue
        items.append(item)
    items.sort(key=lambda item: (-item["score"], item["edge_id"]))
    return {"model": model_id, "day": scored_day, "items": items}


@app.get("/transactions/{edge_id}")
def transaction(
    edge_id: int,
    day: int | str | None = None,
    model: str | None = None,
    seed: int | None = Query(default=None, ge=0),
) -> dict[str, Any]:
    rows = _transaction_rows([edge_id])
    if not rows:
        raise HTTPException(status_code=404, detail=f"Transaction {edge_id} was not found.")
    row = rows[0]
    model_id, scored_day, adapter, _ = _score_day(day, model, seed)
    if int(row["Timestamp"]) // DAY_SECONDS != scored_day:
        raise HTTPException(status_code=404, detail="Transaction is not in the requested scored day.")
    score_rows = _score_cache.by_ids(adapter.model_key, scored_day, [edge_id])
    score_value = score_rows.get(edge_id)
    if score_value is None:
        raise HTTPException(status_code=404, detail="Transaction is not in the scored test split.")
    item = _transaction_item(
        row, adapter.category_maps, score_value["score"], adapter.threshold
    )
    item["model"] = model_id
    return {"transaction": item}


@app.get("/transactions/{edge_id}/network")
def transaction_network(
    edge_id: int,
    day: int | str | None = None,
    model: str | None = None,
    seed: int | None = Query(default=None, ge=0),
) -> dict[str, Any]:
    selected_rows = _transaction_rows([edge_id])
    if not selected_rows:
        raise HTTPException(status_code=404, detail=f"Transaction {edge_id} was not found.")
    selected = selected_rows[0]
    model_id, scored_day, adapter, _ = _score_day(day, model, seed)
    if int(selected["Timestamp"]) // DAY_SECONDS != scored_day:
        raise HTTPException(status_code=404, detail="Transaction is not in the requested scored day.")
    rows = _query(
        """
        SELECT edge_id FROM read_parquet(?)
        WHERE split='test' AND Timestamp // ? = ?
          AND (src_node_id IN (?, ?) OR dst_node_id IN (?, ?))
        ORDER BY edge_id LIMIT 250
        """,
        [
            str(EDGES_PATH),
            DAY_SECONDS,
            scored_day,
            int(selected["src_node_id"]),
            int(selected["dst_node_id"]),
            int(selected["src_node_id"]),
            int(selected["dst_node_id"]),
        ],
    )
    edge_ids = [int(row["edge_id"]) for row in rows]
    scores = _score_cache.by_ids(adapter.model_key, scored_day, edge_ids)
    details = _transaction_rows(edge_ids)
    return {
        "model": model_id,
        "day": scored_day,
        "edges": [
            _transaction_item(
                row,
                adapter.category_maps,
                scores[int(row["edge_id"])]["score"]
                if int(row["edge_id"]) in scores
                else None,
                adapter.threshold,
            )
            for row in details
        ],
    }


def _related_edges(
    day_edges: pd.DataFrame,
    center_id: int,
    lead_scores: pd.Series,
    hops: int,
    limit: int,
) -> tuple[pd.DataFrame, int]:
    """Same-day transactions linked to the center through shared accounts.

    Hop 1 shares an account with the center transaction; hop 2 shares an account with
    a hop-1 transaction. Lower hops come first, then higher lead-model scores. Returns
    the kept rows (edge_id, hop, lead_score) and the number of candidates before the cap.
    """
    center = day_edges.loc[day_edges["edge_id"] == center_id]
    if center.empty:
        raise ValueError(f"Transaction {center_id} is not among the day's transactions")
    accounts = set(center["src_node_id"]) | set(center["dst_node_id"])
    seen = {center_id}
    parts = []
    for hop in range(1, hops + 1):
        touches = day_edges["src_node_id"].isin(accounts) | day_edges["dst_node_id"].isin(accounts)
        found = day_edges.loc[touches & ~day_edges["edge_id"].isin(seen), ["edge_id", "src_node_id", "dst_node_id"]]
        if found.empty:
            break
        parts.append(found.assign(hop=hop))
        seen.update(found["edge_id"].tolist())
        accounts = set(found["src_node_id"]) | set(found["dst_node_id"])
    if not parts:
        return pd.DataFrame({"edge_id": [], "hop": [], "lead_score": []}), 0
    related = pd.concat(parts, ignore_index=True)
    related["lead_score"] = related["edge_id"].map(lead_scores)
    related = related.sort_values(
        ["hop", "lead_score", "edge_id"], ascending=[True, False, True], na_position="last"
    )
    return related.head(limit)[["edge_id", "hop", "lead_score"]], len(related)


LEAD_MODEL_FAMILIES = ("gat", "graphsage", "temporal-gine")


def _resolve_lead_model(lead_model: str | None) -> str:
    """Package ID of the GNN that ranks related transactions; GBT is the alert model."""
    requested = (lead_model or RELATED_LEAD_MODEL).strip().lower()
    family = re.sub(r"-seed-\d+$", "", requested)
    if family not in LEAD_MODEL_FAMILIES:
        raise HTTPException(
            status_code=400,
            detail="lead_model must be gat, graphsage or temporal-gine, optionally with -seed-N.",
        )
    return _resolve_model_id(requested, None)


@app.get("/transactions/{edge_id}/related")
def related_transactions(
    edge_id: int,
    day: int | str | None = None,
    hops: int = Query(default=2, ge=1, le=2),
    limit: int = Query(default=60, ge=1, le=200),
    lead_model: str | None = None,
    model: str | None = None,
    seed: int | None = Query(default=None, ge=0),
) -> dict[str, Any]:
    """Transactions linked to an alert, ranked by the lead model's saved test scores."""
    selected_rows = _transaction_rows([edge_id])
    if not selected_rows:
        raise HTTPException(status_code=404, detail=f"Transaction {edge_id} was not found.")
    model_id, scored_day, adapter, _ = _score_day(day, model, seed)
    if int(selected_rows[0]["Timestamp"]) // DAY_SECONDS != scored_day:
        raise HTTPException(status_code=404, detail="Transaction is not in the requested scored day.")

    lead_model_id = _resolve_lead_model(lead_model)
    lead_dir = _package_path(lead_model_id)
    lead_scores_path = lead_dir / "scores_test.parquet"
    if not lead_scores_path.is_file():
        raise HTTPException(
            status_code=503,
            detail=(
                f"Saved test scores for {lead_model_id} are missing. Download scores.zip "
                "from the data-v1 release (README, Get the data)."
            ),
        )
    lead_threshold = float(_read_json(lead_dir / "threshold.json")["threshold"])

    day_edges = _query_frame(
        "SELECT edge_id, src_node_id, dst_node_id FROM read_parquet(?) "
        "WHERE split = 'test' AND Timestamp // ? = ?",
        [str(EDGES_PATH), DAY_SECONDS, scored_day],
    )
    lead_frame = _query_frame(
        "SELECT edge_id, score FROM read_parquet(?) WHERE day = ?",
        [str(lead_scores_path), scored_day],
    )
    lead_scores = pd.Series(
        lead_frame["score"].to_numpy(float), index=lead_frame["edge_id"].to_numpy(int)
    )
    related, candidates = _related_edges(day_edges, edge_id, lead_scores, hops, limit)

    edge_ids = [edge_id, *related["edge_id"].astype(int).tolist()]
    base_scores = _score_cache.by_ids(adapter.model_key, scored_day, edge_ids)
    rows = {int(row["edge_id"]): row for row in _transaction_rows(edge_ids)}

    def build(edge: int, hop: int) -> dict[str, Any]:
        base = base_scores.get(edge)
        item = _transaction_item(
            rows[edge], adapter.category_maps,
            base["score"] if base else None, adapter.threshold,
        )
        lead_score = lead_scores.get(edge)
        lead_score = None if lead_score is None or np.isnan(lead_score) else float(lead_score)
        lead_flagged = lead_score is not None and lead_score >= lead_threshold
        item.update(
            hop=hop,
            lead_score=lead_score,
            lead_flagged=lead_flagged,
            lead=lead_flagged and not item.get("flagged", False),
        )
        return item

    items = [build(int(row.edge_id), int(row.hop)) for row in related.itertuples()]
    by_lead = sorted(
        range(len(items)),
        key=lambda index: (items[index]["lead_score"] is None, -(items[index]["lead_score"] or 0.0)),
    )
    for rank, index in enumerate(by_lead, start=1):
        items[index]["lead_rank"] = rank
    return {
        "model": model_id,
        "lead_model": lead_model_id,
        "lead_threshold": lead_threshold,
        "day": scored_day,
        "hops": hops,
        "limit": limit,
        "candidates": candidates,
        "center": build(edge_id, 0),
        "items": items,
    }


@app.get("/accounts/{node_id}/activity")
def account_activity(node_id: int, before_day: int | str | None = None) -> dict[str, Any]:
    if not NODES_PATH.is_file() or not EDGES_PATH.is_file():
        raise HTTPException(status_code=503, detail="Transaction history data is unavailable.")
    cutoff = _resolve_day(before_day)
    node = _one(
        "SELECT Bank_ID, Account_String FROM read_parquet(?) WHERE node_id=?",
        [str(NODES_PATH), node_id],
    )
    if node is None:
        raise HTTPException(status_code=404, detail=f"Account node {node_id} was not found.")
    daily = _query(
        """
        WITH activity AS (
            SELECT Timestamp // ? AS day, amount_paid AS sent_amount,
                   0.0 AS received_amount
            FROM read_parquet(?) WHERE src_node_id=? AND Timestamp // ? < ?
            UNION ALL
            SELECT Timestamp // ? AS day, 0.0 AS sent_amount,
                   amount_received AS received_amount
            FROM read_parquet(?) WHERE dst_node_id=? AND Timestamp // ? < ?
        )
        SELECT day, sum(sent_amount) AS sent_amount,
               sum(received_amount) AS received_amount
        FROM activity GROUP BY day ORDER BY day
        """,
        [
            DAY_SECONDS, str(EDGES_PATH), node_id, DAY_SECONDS, cutoff,
            DAY_SECONDS, str(EDGES_PATH), node_id, DAY_SECONDS, cutoff,
        ],
    )
    counterparties = _query(
        """
        WITH activity AS (
            SELECT dst_node_id AS node_id, amount_paid AS sent_amount,
                   0.0 AS received_amount
            FROM read_parquet(?) WHERE src_node_id=? AND Timestamp // ? < ?
            UNION ALL
            SELECT src_node_id AS node_id, 0.0 AS sent_amount,
                   amount_received AS received_amount
            FROM read_parquet(?) WHERE dst_node_id=? AND Timestamp // ? < ?
        )
        SELECT a.node_id, n.Bank_ID AS bank, n.Account_String AS account,
               sum(a.sent_amount) AS sent_amount,
               sum(a.received_amount) AS received_amount,
               count(*) AS transactions
        FROM activity a JOIN read_parquet(?) n USING (node_id)
        GROUP BY a.node_id, n.Bank_ID, n.Account_String
        ORDER BY transactions DESC LIMIT 100
        """,
        [
            str(EDGES_PATH), node_id, DAY_SECONDS, cutoff,
            str(EDGES_PATH), node_id, DAY_SECONDS, cutoff, str(NODES_PATH),
        ],
    )
    daily_counts = _query(
        """
        SELECT Timestamp // ? AS day, count(*) AS outgoing_count
        FROM read_parquet(?) WHERE src_node_id=? AND Timestamp // ? < ?
        GROUP BY day ORDER BY day
        """,
        [DAY_SECONDS, str(EDGES_PATH), node_id, DAY_SECONDS, cutoff],
    )
    maximum = max((int(row["outgoing_count"]) for row in daily_counts), default=0)
    burst_days = (
        [int(row["day"]) for row in daily_counts if int(row["outgoing_count"]) == maximum]
        if maximum >= 2
        else []
    )
    pass_through_count_row = _one(
        """
        SELECT count(*) FROM read_parquet(?)
        WHERE src_node_id=? AND src_node_id<>dst_node_id
          AND Timestamp // ? < ? AND log_gap_src_prev_in < ln(1.0 + ?)
        """,
        [str(EDGES_PATH), node_id, DAY_SECONDS, cutoff, DAY_SECONDS],
    )
    pass_through = _query(
        """
        SELECT edge_id, Timestamp // ? AS day, amount_paid, amount_received,
               dst_node_id AS receiver_node_id
        FROM read_parquet(?)
        WHERE src_node_id=? AND src_node_id<>dst_node_id
          AND Timestamp // ? < ? AND log_gap_src_prev_in < ln(1.0 + ?)
        ORDER BY Timestamp DESC LIMIT 100
        """,
        [DAY_SECONDS, str(EDGES_PATH), node_id, DAY_SECONDS, cutoff, DAY_SECONDS],
    )
    for item in pass_through:
        item["edge_id"] = int(item["edge_id"])
        item["day"] = int(item["day"])
        item["receiver_node_id"] = int(item["receiver_node_id"])
        item["amount_paid"] = float(item["amount_paid"])
        item["amount_received"] = float(item["amount_received"])
    return {
        "node_id": node_id,
        "account": f"{node[0]} · {node[1]}",
        "daily_activity": [
            {
                "day": int(row["day"]),
                "sent_amount": float(row["sent_amount"]),
                "received_amount": float(row["received_amount"]),
            }
            for row in daily
        ],
        "counterparties": [
            {
                "node_id": int(row["node_id"]),
                "bank": row["bank"],
                "account": row["account"],
                "sent_amount": float(row["sent_amount"]),
                "received_amount": float(row["received_amount"]),
                "transactions": int(row["transactions"]),
            }
            for row in counterparties
        ],
        "burst_days": burst_days,
        "pass_through_count": int(pass_through_count_row[0]) if pass_through_count_row else 0,
        "pass_through_events": pass_through,
    }


@app.post("/transactions/{edge_id}/case-actions", status_code=201)
def save_case_action(edge_id: int, payload: CaseAction) -> dict[str, Any]:
    if not _one(
        "SELECT edge_id FROM read_parquet(?) WHERE edge_id=?",
        [str(EDGES_PATH), edge_id],
    ):
        raise HTTPException(status_code=404, detail=f"Transaction {edge_id} was not found.")
    SCORE_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(SCORE_CACHE_PATH, timeout=30) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS case_actions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                edge_id INTEGER NOT NULL,
                decision TEXT NOT NULL,
                reviewer TEXT NOT NULL,
                notes TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        created_at = datetime.now(timezone.utc).isoformat()
        cursor = connection.execute(
            "INSERT INTO case_actions(edge_id, decision, reviewer, notes, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (edge_id, payload.decision, payload.reviewer, payload.notes.strip(), created_at),
        )
        action_id = int(cursor.lastrowid)
    return {
        "id": action_id,
        "edge_id": edge_id,
        "decision": payload.decision,
        "reviewer": payload.reviewer,
        "created_at": created_at,
    }


@app.get("/unscored")
def unscored(
    day: int | None = None,
    model: str | None = None,
    seed: int | None = Query(default=None, ge=0),
) -> dict[str, Any]:
    model_id = _resolve_model_id(model, seed)
    package_dir = _package_path(model_id)
    maps = _read_json(package_dir / "categorical_maps.json")
    if not CLEAN_TX_PATH.is_file():
        raise HTTPException(status_code=503, detail="Clean transaction data is unavailable.")
    scored_day = _resolve_day(day)
    items = _query(
        """
        SELECT event_time, from_bank, from_account, to_bank, to_account,
               amount_paid, amount_received, payment_currency,
               receiving_currency, payment_format, Timestamp // 86400 AS day
        FROM read_parquet(?)
        WHERE Timestamp // ? = ?
          AND (
              NOT list_contains(?, payment_format)
              OR NOT list_contains(?, payment_currency)
              OR NOT list_contains(?, receiving_currency)
          )
        ORDER BY Timestamp LIMIT 10000
        """,
        [
            str(CLEAN_TX_PATH),
            DAY_SECONDS,
            scored_day,
            list(maps["payment_format"]),
            list(maps["currency"]),
            list(maps["receiving_currency"]),
        ],
    )
    for item in items:
        item["day"] = int(item["day"])
        item["amount_paid"] = float(item["amount_paid"])
        item["amount_received"] = float(item["amount_received"])
        item["event_time"] = item["event_time"].isoformat()
    return {"model": model_id, "day": scored_day, "items": items}
