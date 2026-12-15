import pickle
import pytest

from fastapi.testclient import TestClient

import api


@pytest.fixture
def client(trained_pipeline, tmp_path, monkeypatch):
    model_path = tmp_path / "model.pkl"

    with open(model_path, "wb") as f:
        pickle.dump(trained_pipeline, f)

    monkeypatch.setattr(api, "MODEL_PATH", model_path)

    with TestClient(api.app) as client:
        yield client


def test_predict(client, sample_data):
    data = sample_data.iloc[0].to_dict()

    response = client.post("/predict", json=data)

    assert response.status_code == 200

    result = response.json()

    assert "predicted_price" in result
    assert result["predicted_price"] > 0
    assert result["currency"] == "GBP"
    assert result["model_version"] == "catboost-ensemble-v1"


def test_invalid_input(client, sample_data):
    data = sample_data.iloc[0].to_dict()

    data["accommodates"] = -1

    response = client.post("/predict", json=data)

    assert response.status_code == 422
