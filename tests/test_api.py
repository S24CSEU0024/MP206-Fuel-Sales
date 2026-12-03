
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Add src folder to Python path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from app import main

client = TestClient(main.app)


# Fake model so tests do not need the actual trained model
class FakeModel:
    def predict(self, data):
        return [1500.0]


# Sample valid input
sample_data = {
    "highway_distance_km": 2.5,
    "nearby_pumps": 3,
    "price_rs": 105.5,
    "trucks_passing": 1200,
    "temp_c": 30.0,
    "staff": 5,
    "ownership": "private",
    "zone": "Highway"
}


# TEST 1: Check health endpoint
def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# TEST 2: Check successful prediction
def test_predict_success(monkeypatch):
    monkeypatch.setattr(
        main,
        "_load_model",
        lambda: FakeModel()
    )

    response = client.post("/predict", json=sample_data)

    assert response.status_code == 200

    result = response.json()

    assert result["litres_per_day"] == 1500.0
    assert result["model_version"] == "v1"
    assert "request_id" in result


# TEST 3: Check invalid truck count
def test_invalid_trucks():
    data = sample_data.copy()
    data["trucks_passing"] = 4000

    response = client.post("/predict", json=data)

    assert response.status_code == 422


# TEST 4: Check invalid temperature
def test_invalid_temperature():
    data = sample_data.copy()
    data["temp_c"] = 1.0

    response = client.post("/predict", json=data)

    assert response.status_code == 422


# TEST 5: Check missing input
def test_missing_input():
    data = sample_data.copy()
    del data["staff"]

    response = client.post("/predict", json=data)

    assert response.status_code == 422
