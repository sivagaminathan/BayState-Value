"""Standalone API test script for BayState Value.

Usage:
    uv run python tests/test_api.py
"""

import json
import os
import sys

import requests


API_URL = os.getenv("API_URL", "http://localhost:8000")


def test_health() -> None:
    resp = requests.get(f"{API_URL}/health", timeout=10)
    print(f"GET /health -> {resp.status_code}: {resp.json()}")
    assert resp.status_code == 200
    assert resp.json().get("status") == "ok"


def test_predict() -> None:
    payload = {
        "town": "Cambridge",
        "zip_code": "02139",
        "property_type": "Condo",
        "rooms": 5,
        "stories": 1.0,
        "living_sqft": 1250,
        "lot_sqft": 0.0,
        "year_built": 2015,
        "asking_price": 1050000.0,
        "assessed_value": 850000.0,
    }
    resp = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
    print(f"POST /predict -> {resp.status_code}:")
    data = resp.json()
    print(json.dumps(data, indent=2))

    assert resp.status_code == 200
    for key in (
        "predicted_price",
        "asking_price",
        "price_delta",
        "delta_pct",
        "verdict",
        "comp_low",
        "comp_median",
        "comp_high",
        "comps",
    ):
        assert key in data, f"Missing key: {key}"
    assert len(data["comps"]) == 5
    assert data["verdict"] in ("Underpriced Deal", "Fair Market", "Overpriced")


if __name__ == "__main__":
    try:
        test_health()
        test_predict()
        print("All API tests passed!")
    except Exception as exc:
        print(f"API test failed: {exc}", file=sys.stderr)
        sys.exit(1)
