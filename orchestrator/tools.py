from __future__ import annotations

import httpx
from typing import Any


def fetch_from_source(url: str, *, timeout: float = 10.0) -> list[dict[str, Any]]:
    """Retrieve data from the upstream source API."""
    response = httpx.get(url, timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, list):
        msg = "Expected JSON array from source API"
        raise ValueError(msg)
    return [item for item in payload if isinstance(item, dict)]


def post_to_sink(url: str, payload: dict[str, Any], *, timeout: float = 10.0) -> dict[str, Any]:
    """Send transformed data to the sink API and return its response."""
    response = httpx.post(url, json=payload, timeout=timeout)
    response.raise_for_status()
    body = response.json()
    if not isinstance(body, dict):
        msg = "Expected JSON object from sink API"
        raise ValueError(msg)
    return body
