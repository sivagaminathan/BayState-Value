"""Standalone API regression & integration test suite for BayState Value v2.

Usage:
    uv run python tests/test_api.py
"""

import json
import os
import sys

import requests


API_URL = os.getenv("API_URL", "http://127.0.0.1:8001")

CAMBRIDGE_CONDO = {
    "town": "Cambridge",
    "zip_code": "02139",
    "property_type": "Condo",
    "rooms": 5,
    "stories": 1.0,
    "living_sqft": 1250,
    "lot_sqft": 0.0,
    "year_built": 2015,
    "asking_price": 1050000.0,
    "assessed_value": None,
}


def test_health() -> None:
    resp = requests.get(f"{API_URL}/health", timeout=10)
    print(f"GET /health -> {resp.status_code}: {resp.json()}")
    assert resp.status_code == 200
    assert resp.json().get("status") == "ok"


def test_cambridge_condo_and_comps() -> None:
    resp = requests.post(f"{API_URL}/predict", json=CAMBRIDGE_CONDO, timeout=10)
    assert resp.status_code == 200
    data = resp.json()
    print(f"POST /predict (Cambridge Condo) -> predicted=${data['predicted_price']:,.2f}, median_comp=${data['comp_median']:,.2f}")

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

    assert 700_000 <= data["predicted_price"] <= 1_450_000, (
        f"Unrealistic prediction spike: {data['predicted_price']}"
    )
    assert data["comp_low"] <= data["comp_median"] <= data["comp_high"]
    assert len(data["comps"]) == 5
    assert all(c["town"] == "Cambridge" and c["zip_code"] == "02139" for c in data["comps"])


def test_assessed_value_ignored() -> None:
    low = {**CAMBRIDGE_CONDO, "assessed_value": 400000.0}
    high = {**CAMBRIDGE_CONDO, "assessed_value": 1500000.0}
    p_none = requests.post(f"{API_URL}/predict", json=CAMBRIDGE_CONDO, timeout=10).json()["predicted_price"]
    p_low = requests.post(f"{API_URL}/predict", json=low, timeout=10).json()["predicted_price"]
    p_high = requests.post(f"{API_URL}/predict", json=high, timeout=10).json()["predicted_price"]
    assert p_none == p_low == p_high, f"Assessed value leaked into prediction: {p_none}, {p_low}, {p_high}"
    print(f"Assessed-value invariance passed (all=${p_none:,.2f})")


def test_verdict_thresholds() -> None:
    under = requests.post(f"{API_URL}/predict", json={**CAMBRIDGE_CONDO, "asking_price": 500000.0}, timeout=10).json()
    over = requests.post(f"{API_URL}/predict", json={**CAMBRIDGE_CONDO, "asking_price": 2500000.0}, timeout=10).json()
    assert under["verdict"] == "Underpriced Deal"
    assert over["verdict"] == "Overpriced"
    print("Verdict threshold tests passed")


def test_brookline_single_family() -> None:
    payload = {
        "town": "Brookline",
        "zip_code": "02445",
        "property_type": "Single Family",
        "rooms": 8,
        "stories": 2.5,
        "living_sqft": 2400,
        "lot_sqft": 6000.0,
        "year_built": 1925,
        "asking_price": 2100000.0,
    }
    resp = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["comps"]) == 5
    assert all(c["town"] == "Brookline" and c["property_type"] == "Single Family" for c in data["comps"])
    print(f"Brookline Single Family passed -> predicted=${data['predicted_price']:,.2f}, comps_median=${data['comp_median']:,.2f}")


def test_ranch_vs_colonial_comps() -> None:
    ranch = {
        "town": "Arlington",
        "zip_code": "02474",
        "property_type": "Single Family",
        "style": "Ranch",
        "rooms": 6,
        "stories": 1.0,
        "living_sqft": 1500,
        "lot_sqft": 6000.0,
        "year_built": 1958,
        "asking_price": 950000.0,
    }
    resp = requests.post(f"{API_URL}/predict", json=ranch, timeout=10)
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["comps"]) == 5
    assert all("ranch" in c["style"].lower() for c in data["comps"]), (
        f"Non-Ranch comps returned: {[c['style'] for c in data['comps']]}"
    )
    print(f"Ranch 1-story comps passed -> predicted=${data['predicted_price']:,.2f}, styles={[c['style'] for c in data['comps']]}")


def test_invalid_payload_rejected() -> None:
    bad = {**CAMBRIDGE_CONDO, "asking_price": -100.0}
    resp = requests.post(f"{API_URL}/predict", json=bad, timeout=10)
    assert resp.status_code == 422
    print("Invalid payload validation (422) passed")


if __name__ == "__main__":
    try:
        test_health()
        test_cambridge_condo_and_comps()
        test_assessed_value_ignored()
        test_verdict_thresholds()
        test_brookline_single_family()
        test_ranch_vs_colonial_comps()
        test_invalid_payload_rejected()
        print("\nAll 7 API regression tests passed!")
    except Exception as exc:
        print(f"API test failed: {exc}", file=sys.stderr)
        sys.exit(1)
