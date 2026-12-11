from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from backend import server


def _expansion(candidate: float, reference: float) -> dict:
    return {
        "case_expansion": {
            "b_linked": {"precision": candidate},
            "a_ranked_linked": {"precision": reference},
        }
    }


def _report(candidate: str, seeds: dict) -> dict:
    return {
        "models": {"a": "gbt", "b": candidate, "stack": f"gbt+{candidate} stack"},
        "decision": {"seeds_needed": 4, "supported": False},
        "mean": {"headline": {}},
        "per_seed": seeds,
    }


def test_model_comparison_counts_case_expansion_seed_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seeds = {"0": _expansion(0.8, 0.6), "1": _expansion(0.5, 0.6), "2": _expansion(0.7, 0.6)}
    (tmp_path / "gbt_vs_gat.json").write_text(json.dumps(_report("gat", seeds)))
    (tmp_path / "notes.json").write_text("{}")
    monkeypatch.setattr(server, "COMPARE_DIR", tmp_path)

    result = server.model_comparison()

    assert [item["models"]["b"] for item in result["comparisons"]] == ["gat"]
    comparison = result["comparisons"][0]
    assert comparison["seeds"] == 3
    assert comparison["case_expansion_seed_wins"] == 2
    assert comparison["decision"]["supported"] is False


def test_model_comparison_reports_missing_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "COMPARE_DIR", tmp_path / "missing")
    with pytest.raises(HTTPException) as error:
        server.model_comparison()
    assert error.value.status_code == 503
