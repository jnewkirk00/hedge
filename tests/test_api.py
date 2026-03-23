from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from hedge.main import app


def test_health_returns_quantlib_version_field():
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "quantlib_version" in body


def test_cors_headers_present_when_origin_allowed():
    client = TestClient(app)
    r = client.options(
        "/health",
        headers={
            "Origin": "http://localhost:5500",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert r.status_code in (200, 204)
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5500"


def test_validate_market_rejects_bad_yaml_with_422():
    client = TestClient(app, raise_server_exceptions=False)
    r = client.post("/validate-market", json={"market_yaml": "meta: ["})
    assert r.status_code == 422


def test_price_rejects_missing_required_position_fields_with_422():
    client = TestClient(app, raise_server_exceptions=False)
    market_yaml = Path("samples/market_data.yaml").read_text(encoding="utf-8")
    # Missing type/underlying/expiry/quantity
    r = client.post(
        "/price",
        json={
            "market_yaml": market_yaml,
            "positions": [{"instrument_id": "BAD"}],
            "replication_params": {"tolerance": 0.05, "futures_multiplier": 50, "transaction_cost_per_contract": 2.5},
        },
    )
    assert r.status_code == 422
    body = r.json()
    assert body.get("error") in ("Validation failed", "Position validation failed", "YAML parse failed")
