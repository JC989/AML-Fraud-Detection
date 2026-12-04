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


def test_package_catalog_finds_all_static_runs() -> None:
    status = server.model_status()

    assert len(status["static_gnn"]["packages"]) == 10
    assert all(package["ready"] for package in status["static_gnn"]["packages"])
