"""Small HTTP client for the FastAPI service used by the Streamlit dashboard."""

from __future__ import annotations

from typing import Any

import requests


class ApiError(RuntimeError):
    """Raised when the backend cannot serve a dashboard request."""


class ApiClient:
    def __init__(self, base_url: str, timeout: float = 5.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def get(self, path: str, **params: Any) -> Any:
        return self._request("GET", path, params=params)

    def post(self, path: str, payload: dict[str, Any]) -> Any:
        return self._request("POST", path, expect_json=False, json=payload)

    def _request(
        self, method: str, path: str, expect_json: bool = True, **kwargs: Any
    ) -> Any:
        try:
            response = requests.request(
                method, f"{self.base_url}{path}", timeout=self.timeout, **kwargs
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise ApiError(f"FastAPI request failed: {exc}") from exc

        if not expect_json:
            return None

        try:
            return response.json()
        except ValueError as exc:
            raise ApiError(f"FastAPI returned invalid JSON for {path}.") from exc
