"""
Tests for the deployed API: normal cases, the 3 Assignment #1 examples, and edge cases.

Run:  pytest -v
"""

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

VALID = {"country": "CAN", "objective": "NABS07", "year": 2021,
         "budget_1y_ago": 1962.0, "budget_2y_ago": 1566.0, "budget_3y_ago": 1620.0}


@pytest.fixture(scope="module")
def client():
    import app.main as main
    with TestClient(main.app) as c:      # "with" runs the startup, so the model is loaded
        yield c


# ---------- The service works ----------
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_options(client):
    body = client.get("/options").json()
    assert "CAN" in body["countries"] and len(body["objectives"]) == 14


def test_predict_valid(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_budget_musd"] > 0
    assert body["baseline_last_year_musd"] == 1962.0


def test_response_time(client):
    r = client.post("/predict", json=VALID)
    assert float(r.headers["X-Process-Time-ms"]) < 500   # well under half a second


# ---------- Same predictions as the Assignment #1 notebook ----------
@pytest.mark.parametrize("country,objective,year", [
    ("CAN", "NABS07", 2021),   # Canada - Health
    ("USA", "NABS14", 2023),   # United States - Defence (largest budget)
    ("JPN", "NABS06", 2020),   # Japan - Industrial production (largest error in A1)
])
def test_matches_a1_predictions(client, country, objective, year):
    ref = pd.read_csv(Path(__file__).resolve().parent.parent / "models" / "a1_reference_predictions.csv")
    row = ref[(ref.country == country) & (ref.objective == objective) & (ref.year == year)].iloc[0]
    payload = {"country": country, "objective": objective, "year": year,
               "budget_1y_ago": row.budget_1y_ago, "budget_2y_ago": row.budget_2y_ago,
               "budget_3y_ago": row.budget_3y_ago}
    pred = client.post("/predict", json=payload).json()["predicted_budget_musd"]
    assert pred == pytest.approx(row.a1_prediction, abs=0.01)


def test_auto_fill_gives_same_result(client):
    manual = client.post("/predict", json={**VALID, "budget_1y_ago": 1962.240, "budget_2y_ago": 1566.4,
                                           "budget_3y_ago": 1620.2}).json()
    auto = client.post("/predict/auto", json={"country": "Canada", "objective": "health", "year": 2021}).json()
    assert auto["predicted_budget_musd"] == pytest.approx(manual["predicted_budget_musd"], rel=0.01)


# ---------- Invalid inputs return clear errors, not crashes ----------
@pytest.mark.parametrize("change,status", [
    ({"country": "ZZZ"}, 400),                 # unknown country
    ({"objective": "NABS99"}, 400),            # unknown objective
    ({"year": 1950}, 400),                     # before the data
    ({"year": 2090}, 400),                     # too far in the future
    ({"year": "abc"}, 422),                    # wrong type
    ({"budget_1y_ago": -10}, 422),             # negative budget
    ({"budget_1y_ago": 10_000_000}, 422),      # unrealistic budget (probably in USD instead of millions)
    ({"budget_2y_ago": None}, 422),            # missing value
    ({"country": "   "}, 422),                 # empty text
    ({"extra_field": 1}, 422),                 # unknown field (typo)
])
def test_invalid_inputs(client, change, status):
    r = client.post("/predict", json={**VALID, **change})
    assert r.status_code == status
    assert r.json()["error"] == "Invalid input" and r.json()["details"]


def test_missing_body(client):
    assert client.post("/predict").status_code == 422


def test_not_json(client):
    r = client.post("/predict", content="hello", headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_auto_without_history(client):
    r = client.post("/predict/auto", json={"country": "CAN", "objective": "NABS07", "year": 1960})
    assert r.status_code == 400


# ---------- Unusual but valid inputs still work, with a warning ----------
def test_zero_budgets(client):
    r = client.post("/predict", json={**VALID, "budget_1y_ago": 0, "budget_2y_ago": 0, "budget_3y_ago": 0})
    assert r.status_code == 200 and r.json()["predicted_budget_musd"] >= 0 and r.json()["warnings"]


def test_big_jump_warning(client):
    r = client.post("/predict", json={**VALID, "budget_1y_ago": 27000, "budget_2y_ago": 8000})
    assert r.status_code == 200 and r.json()["warnings"]


def test_future_year_warning(client):
    r = client.post("/predict", json={**VALID, "year": 2026})
    assert r.status_code == 200 and any("forecast" in w for w in r.json()["warnings"])


def test_country_not_in_training(client):
    r = client.post("/predict", json={**VALID, "country": "CHE"})   # Switzerland, test set only in A1
    assert r.status_code == 200 and r.json()["warnings"]


def test_batch_with_one_bad_row(client):
    r = client.post("/predict/batch", json={"items": [VALID, {**VALID, "country": "ZZZ"}]})
    res = r.json()["results"]
    assert r.status_code == 200 and res[0]["ok"] is True and res[1]["ok"] is False


def test_batch_too_large(client):
    assert client.post("/predict/batch", json={"items": [VALID] * 101}).status_code == 422


# ---------- Security ----------
def test_api_key_required_when_set(monkeypatch):
    import app.main as main
    monkeypatch.setattr(main, "API_KEY", "secret-test-key")
    with TestClient(main.app) as c:
        assert c.post("/predict", json=VALID).status_code == 401
        assert c.post("/predict", json=VALID, headers={"X-API-Key": "wrong"}).status_code == 401
        assert c.post("/predict", json=VALID, headers={"X-API-Key": "secret-test-key"}).status_code == 200


def test_rate_limit(monkeypatch):
    import app.main as main
    monkeypatch.setattr(main, "RATE_LIMIT", 3)
    main._requests.clear()
    with TestClient(main.app) as c:
        codes = [c.post("/predict", json=VALID).status_code for _ in range(5)]
    main._requests.clear()
    assert codes[:3] == [200] * 3 and codes[3] == 429
