"""HTTP client for the FastAPI model and transaction-review endpoints."""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import quote

import requests


class ApiError(RuntimeError):
    """Raised when the scoring backend cannot serve a dashboard request."""


class ApiClient:
    def __init__(self, base_url: str, timeout: float = 300.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def get(self, path: str, **params: Any) -> Any:
        return self._request("GET", path, params=params)

    def post(self, path: str, payload: dict[str, Any]) -> Any:
        return self._request("POST", path, json=payload)

    def health(self) -> dict[str, Any]:
        return self.get("/health")

    def models(self) -> dict[str, Any]:
        return self.get("/models")

    def model_results(self) -> dict[str, Any]:
        return self.get("/model-results")

    def model_artifacts(self, model_id: str) -> dict[str, Any]:
        return self.get(f"/models/{quote(model_id, safe='')}/artifacts")

    def score(
        self,
        day: int | None = None,
        model: str | None = None,
        seed: int | None = None,
        limit: int = 500,
        offset: int = 0,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if day is not None:
            params["day"] = day
        if model is not None:
            params["model"] = model
        if seed is not None:
            params["seed"] = seed
        return self.get("/score", **params)

    def compare_scores(
        self,
        models: list[str],
        day: int | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "models": models,
            "limit": limit,
            "offset": offset,
        }
        if day is not None:
            params["day"] = day
        return self.get("/score/compare", **params)

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = requests.request(
                method,
                f"{self.base_url}{path}",
                timeout=self.timeout,
                **kwargs,
            )
        except requests.RequestException as exc:
            raise ApiError(f"FastAPI request failed: {exc}") from exc

        if not response.ok:
            try:
                body: Any = response.json()
            except ValueError:
                body = response.text[:1000]
            detail = body.get("detail", body) if isinstance(body, dict) else body
            if not isinstance(detail, str):
                detail = json.dumps(detail, sort_keys=True, default=str)
            raise ApiError(
                f"FastAPI returned HTTP {response.status_code} for {path}: {detail}"
            )

        if response.status_code == 204 or not response.content:
            return None
        try:
            return response.json()
        except ValueError as exc:
            raise ApiError(f"FastAPI returned invalid JSON for {path}.") from exc
