"""Small HTTP client for the existing hydraulic FastAPI contract."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import requests

from frontend.config import settings


class APIClientError(RuntimeError):
    """Base error for API communication or response failures."""


class APIUnavailableError(APIClientError):
    """Raised when the API cannot be reached or times out."""


class APIHTTPError(APIClientError):
    """Raised when the API responds with a non-success status."""

    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"API returned HTTP {status_code}: {detail}")


class APIResponseError(APIClientError):
    """Raised when the API response is not a JSON object."""


class APIClient:
    """Call existing API routes without loading models in the frontend."""

    def __init__(
        self,
        base_url: str | None = None,
        timeout_seconds: float | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = (base_url or settings.api_base_url).rstrip("/")
        self.timeout_seconds = (
            settings.api_timeout_seconds
            if timeout_seconds is None
            else timeout_seconds
        )
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be a positive finite number")
        self._session = session or requests.Session()

    def _request_json(
        self,
        method: str,
        endpoint: str,
        *,
        body: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        try:
            response = self._session.request(
                method,
                url,
                json=body,
                timeout=self.timeout_seconds,
            )
        except requests.Timeout as exc:
            raise APIUnavailableError(
                f"API request timed out after {self.timeout_seconds:g} seconds"
            ) from exc
        except requests.ConnectionError as exc:
            raise APIUnavailableError("Could not connect to the API") from exc
        except requests.RequestException as exc:
            raise APIClientError(f"API request failed: {exc}") from exc

        if not 200 <= response.status_code < 300:
            detail = response.text.strip() or "No response details"
            raise APIHTTPError(response.status_code, detail)

        try:
            payload = response.json()
        except ValueError as exc:
            raise APIResponseError("API returned invalid JSON") from exc
        if not isinstance(payload, dict):
            raise APIResponseError("API response must be a JSON object")
        return payload

    def health(self) -> dict[str, Any]:
        """Return the FastAPI `/health` response."""
        return self._request_json("GET", "/health")

    def model_info(self) -> dict[str, Any]:
        """Return the FastAPI `/model-info` response."""
        return self._request_json("GET", "/model-info")

    def predict(self, features: Mapping[str, float]) -> dict[str, Any]:
        """Call `/predict` using the existing `{\"features\": ...}` contract."""
        return self._request_json(
            "POST",
            "/predict",
            body={"features": dict(features)},
        )
