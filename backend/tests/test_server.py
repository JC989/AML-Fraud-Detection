from __future__ import annotations

import sys
from pathlib import Path

import torch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from backend import server


@pytest.mark.parametrize(
    ("model_id", "family"),
    [
        ("graphsage-seed-0", "graphsage"),
        ("gat-seed-0", "gat"),
    ],
)
def test_trained_static_package_loads(model_id: str, family: str) -> None:
    package_dir = server._package_path(model_id)
    model, loaded_family, fingerprint = server._load_static_network(
        package_dir, torch.device("cpu")
    )

    assert loaded_family == family
    assert len(fingerprint) == 64
    assert not model.training


def test_graphsage_chunked_encoder_matches_training_encoder() -> None:
    model = server._static_model_module().StaticModel(
        "graphsage", in_dim=5, edge_dim=3, hidden=8, heads=2
    ).eval()
    x = torch.randn(13, 5)
    edge_index = torch.tensor(
        [
            [0, 1, 2, 0, 4, 5, 6, 8, 8, 10, 11],
            [1, 2, 0, 3, 5, 6, 4, 9, 10, 11, 8],
        ],
        dtype=torch.long,
    )
    edge_attr = torch.randn(edge_index.shape[1], 3)

    with torch.inference_mode():
        expected = model.encode(x, edge_index, edge_attr)
        actual = server._chunked_graphsage_encode(
            model, x, edge_index, chunk_size=3
        )

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_model_catalog_finds_all_packages() -> None:
    status = server.model_status()

    assert len(status["static_gnn"]["packages"]) == 10
    assert len(status["models"]) == 20
    assert len(status["gbt"]["packages"]) == 5
    assert len(status["temporal_gnn"]["packages"]) == 5
    assert all(package["scoring_ready"] for package in status["models"])


def test_cpu_model_catalog_explains_gat_history_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "MODEL_DEVICE", "cpu")

    gat = next(
        package for package in server.model_status()["models"]
        if package["id"] == "gat-seed-0"
    )

    assert "more than 1,000,000 historical edges" in gat["scoring_note"]


def test_gbt_serving_matches_saved_test_alert_count() -> None:
    adapter = server._get_adapter("gbt-seed-0")
    scores = adapter.score_day(17)
    metrics = server._read_json(adapter.package_dir / "metrics.json")

    assert len(scores) == 11
    assert sum(item["flagged"] for item in scores) == metrics["test"]["daily_alert_counts"]["17"]


def test_temporal_checkpoint_loads_with_package_feature_layout() -> None:
    package_dir = server._package_path("temporal-gine-seed-0")
    scalers = server._read_json(package_dir / "feature_scalers.json")
    maps = server._read_json(package_dir / "categorical_maps.json")
    layout = {
        "node": scalers["node_feature_cols"],
        "edge_continuous": scalers["edge_continuous_cols"],
        "edge_categorical": [
            [column, len(maps[maps["columns"][column]])]
            for column in ("payment_format_id", "currency_id", "receiving_currency_id")
        ],
    }

    model, _ = server._temporal_model_module().load_checkpoint(
        package_dir / "checkpoint.pt", layout, torch.device("cpu")
    )

    assert not model.training
