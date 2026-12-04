"""FastAPI service for loading static-GNN packages and scoring test-day alerts."""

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
from typing import Any, Literal

import duckdb
import torch
import yaml
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, field_validator
from torch import Tensor


BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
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
PACKAGE_ROOT = Path(
    os.getenv("MODEL_PACKAGES_DIR", str(PROJECT_ROOT / "artifacts" / "static"))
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
REQUIRED_PACKAGE_FILES = (
    "checkpoint.pt",
    "threshold.json",
    "config.yaml",
    "feature_scalers.json",
    "categorical_maps.json",
    "manifest.json",
    "version.json",
)
DAY_SECONDS = 86_400
DEFAULT_MODEL = os.getenv("STATIC_GNN_MODEL", "graphsage").lower()
DEFAULT_SEED = int(os.getenv("STATIC_GNN_SEED", "0"))
MODEL_DEVICE = os.getenv(
    "AML_MODEL_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"
)

app = FastAPI(
    title="AML Transaction Review API",
    description="Causal static-GNN scoring and transaction review endpoints.",
    version="1.0.0",
)

_graph_lock = threading.Lock()
_score_lock = threading.Lock()
_adapter_lock = threading.Lock()
_graph_tensors: tuple[Tensor, Tensor, Tensor] | None = None
_adapters: dict[str, StaticGNNAdapter] = {}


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


def _package_paths() -> list[Path]:
    if not PACKAGE_ROOT.is_dir():
        return []
    return sorted(
        path
        for path in PACKAGE_ROOT.iterdir()
        if path.is_dir() and re.fullmatch(r"(graphsage|gat)-seed-\d+", path.name)
    )


def _package_status(path: Path) -> dict[str, Any]:
    missing = [
        filename
        for filename in REQUIRED_PACKAGE_FILES
        if not (path / filename).is_file()
    ]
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
        "family": path.name.split("-seed-", 1)[0],
        "seed": int(path.name.rsplit("-", 1)[1]),
        "ready": not missing,
        "missing": missing,
        "version": version.get("model_version"),
    }


def _temporal_status() -> dict[str, Any]:
    artifacts_dir = TEMPORAL_GINE_ROOT / "artifacts"
    packages: list[Path] = []
    if artifacts_dir.is_dir():
        for version_path in artifacts_dir.glob("**/version.json"):
            try:
                version = _read_json(version_path)
            except (OSError, json.JSONDecodeError, ValueError):
                continue
            if (
                version.get("model_family") == "temporal_gnn"
                and (version_path.parent / "checkpoint.pt").is_file()
            ):
                packages.append(version_path.parent)
    events_path = TEMPORAL_GINE_ROOT / "data" / "parquet" / "temporal_events.pt"
    missing: list[str] = []
    if not (TEMPORAL_GINE_ROOT / "ml" / "models" / "temporal_gnn" / "model.py").is_file():
        missing.append("TemporalGINE implementation")
    if not packages:
        missing.append("trained TemporalGINE package")
    if not events_path.is_file():
        missing.append("temporal_events.pt")
    missing.append("TemporalGINE serving adapter")
    return {
        "available": False,
        "ready": False,
        "packages": [path.name for path in packages],
        "missing": missing,
    }


def model_status() -> dict[str, Any]:
    packages = [_package_status(path) for path in _package_paths()]
    data_missing = [
        name
        for name, path in (
            ("edges.parquet", EDGES_PATH),
            ("nodes.parquet", NODES_PATH),
            ("graph_data.pt", GRAPH_DATA_PATH),
        )
        if not path.is_file()
    ]
    for package in packages:
        if data_missing:
            package["ready"] = False
            package["missing"].extend(data_missing)
    selected_id = f"{DEFAULT_MODEL}-seed-{DEFAULT_SEED}"
    return {
        "selected_model": selected_id,
        "static_gnn": {
            "ready": any(package["ready"] for package in packages),
            "packages": packages,
            "missing_data": data_missing,
        },
        "temporal_gnn": _temporal_status(),
    }


def _package_path(model_id: str) -> Path:
    if not re.fullmatch(r"(graphsage|gat)-seed-\d+", model_id):
        raise HTTPException(status_code=404, detail=f"Unknown model package '{model_id}'.")
    path = PACKAGE_ROOT / model_id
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
    if model and re.fullmatch(r"(graphsage|gat)-seed-\d+", model):
        if seed is not None:
            raise HTTPException(status_code=400, detail="Do not combine a package ID with seed.")
        return model
    family = (model or DEFAULT_MODEL).lower()
    selected_seed = DEFAULT_SEED if seed is None else seed
    if family not in {"graphsage", "gat"} or selected_seed < 0:
        raise HTTPException(status_code=400, detail="Use model=graphsage|gat and a non-negative seed.")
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


def _get_adapter(model_id: str) -> StaticGNNAdapter:
    with _adapter_lock:
        if model_id not in _adapters:
            _adapters[model_id] = StaticGNNAdapter(model_id)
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
) -> tuple[str, int, StaticGNNAdapter, dict[str, Any]]:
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
    selected = next(
        (package for package in status["static_gnn"]["packages"] if package["id"] == selected_id),
        None,
    )
    ready = bool(selected and selected["ready"])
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
