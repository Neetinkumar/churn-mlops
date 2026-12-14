import json
from unittest.mock import MagicMock

import numpy as np
from fastapi.testclient import TestClient

from src.api import main

CUSTOMER = main.Customer.model_config["json_schema_extra"]["example"]


def make_client(monkeypatch, tmp_path, proba: float) -> TestClient:
    """Client with a fake model, so tests need no MLflow server."""
    fake = MagicMock()
    fake.predict_proba.return_value = np.array([[1 - proba, proba]])
    monkeypatch.setattr(main.mlflow.sklearn, "load_model", lambda *a, **k: fake)
    monkeypatch.setattr(main, "get_model_info", lambda uri: MagicMock(model_uuid="test-model"))
    monkeypatch.setenv("THRESHOLD", "0.3")
    monkeypatch.setattr(main, "PREDICTION_LOG", tmp_path / "predictions.jsonl")
    return TestClient(main.app)


def test_predict_flags_high_risk(monkeypatch, tmp_path):
    with make_client(monkeypatch, tmp_path, 0.8) as client:
        r = client.post("/predict", json=CUSTOMER)
    assert r.status_code == 200
    assert r.json()["will_churn"] is True
    assert r.json()["churn_probability"] == 0.8


def test_predict_does_not_flag_low_risk(monkeypatch, tmp_path):
    with make_client(monkeypatch, tmp_path, 0.1) as client:
        assert client.post("/predict", json=CUSTOMER).json()["will_churn"] is False


def test_threshold_boundary(monkeypatch, tmp_path):
    with make_client(monkeypatch, tmp_path, 0.3) as client:
        assert client.post("/predict", json=CUSTOMER).json()["will_churn"] is True


def test_invalid_input_rejected(monkeypatch, tmp_path):
    with make_client(monkeypatch, tmp_path, 0.5) as client:
        bad = {**CUSTOMER, "tenure": -5}
        assert client.post("/predict", json=bad).status_code == 422
        missing = {k: v for k, v in CUSTOMER.items() if k != "Contract"}
        assert client.post("/predict", json=missing).status_code == 422


def test_health(monkeypatch, tmp_path):
    with make_client(monkeypatch, tmp_path, 0.5) as client:
        assert client.get("/health").json()["model_loaded"] is True


def test_prediction_is_logged(monkeypatch, tmp_path):
    with make_client(monkeypatch, tmp_path, 0.8) as client:
        client.post("/predict", json=CUSTOMER)
    lines = (tmp_path / "predictions.jsonl").read_text().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["tenure"] == CUSTOMER["tenure"]
    assert record["churn_probability"] == 0.8 and record["will_churn"] is True
