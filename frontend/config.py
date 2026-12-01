"""Frontend configuration loaded from environment variables."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from urllib.parse import urlparse


@dataclass(frozen=True)
class FrontendSettings:
    api_base_url: str
    api_timeout_seconds: float


def load_settings() -> FrontendSettings:
    """Load and validate settings for API requests."""
    base_url = os.getenv(
        "HYDRAULIC_API_BASE_URL",
        "http://127.0.0.1:8000",
    ).strip().rstrip("/")
    parsed_url = urlparse(base_url)
    if (
        parsed_url.scheme not in {"http", "https"}
        or not parsed_url.netloc
        or parsed_url.username
        or parsed_url.password
        or parsed_url.query
        or parsed_url.fragment
    ):
        raise ValueError(
            "HYDRAULIC_API_BASE_URL must be an absolute HTTP or HTTPS URL "
            "without credentials, query, or fragment"
        )

    timeout_value = os.getenv("HYDRAULIC_API_TIMEOUT_SECONDS", "5")
    try:
        timeout = float(timeout_value)
    except ValueError as exc:
        raise ValueError(
            "HYDRAULIC_API_TIMEOUT_SECONDS must be a positive number"
        ) from exc
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(
            "HYDRAULIC_API_TIMEOUT_SECONDS must be a positive number"
        )

    return FrontendSettings(
        api_base_url=base_url,
        api_timeout_seconds=timeout,
    )


settings = load_settings()
