"""Тесты API: /health и /predict с заглушкой модели."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import src.main as api


class StubModel:
    """Возвращает заданную вероятность дефолта."""

    def __init__(self, proba: float):
        self.proba = proba

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return np.array([[1 - self.proba, self.proba]])


FEATURES = [
    "NAME_CONTRACT_TYPE", "CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY",
    "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "DAYS_BIRTH",
    "DAYS_EMPLOYED", "CNT_FAM_MEMBERS", "NAME_INCOME_TYPE",
    "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE",
    "OCCUPATION_TYPE", "ORGANIZATION_TYPE", "CREDIT_TO_INCOME",
    "ANNUITY_TO_INCOME", "CREDIT_TO_ANNUITY", "EMPLOYED_TO_AGE",
    "INCOME_PER_FAM_MEMBER", "AGE_YEARS", "EMPLOYED_ANOMALY",
    "BUREAU_LOAN_COUNT",
]

BASE_APPLICATION = {
    "amt_income_total": 100_000,
    "amt_credit": 500_000,
    "days_birth": -11_000,
    "days_employed": -3_000,
}


@pytest.fixture
def client():
    return TestClient(api.app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"


def test_predict_without_model_returns_error(client, monkeypatch):
    monkeypatch.setattr(api, "model", None)
    r = client.post("/predict", json=BASE_APPLICATION)
    assert r.status_code == 200
    assert r.json() == {"error": "Model not loaded"}


@pytest.mark.parametrize("proba,expected_decision", [(0.1, "APPROVE"), (0.9, "DECLINE")])
def test_predict_decision(client, monkeypatch, proba, expected_decision):
    monkeypatch.setattr(api, "model", StubModel(proba))
    monkeypatch.setattr(api, "FEATURES", FEATURES)
    monkeypatch.setattr(api, "THRESHOLD", 0.5)
    r = client.post("/predict", json=BASE_APPLICATION)
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] == expected_decision
    assert body["default_probability"] == pytest.approx(proba, abs=1e-4)
    assert body["threshold"] == 0.5


def test_predict_builds_expected_feature_frame(client, monkeypatch):
    """Проверяем, что признаки после feature engineering попадают в модель."""
    seen = {}

    class CaptureModel(StubModel):
        def predict_proba(self, X):
            seen["columns"] = list(X.columns)
            seen["row"] = X.iloc[0].to_dict()
            return super().predict_proba(X)

    monkeypatch.setattr(api, "model", CaptureModel(0.3))
    monkeypatch.setattr(api, "FEATURES", FEATURES)
    monkeypatch.setattr(api, "THRESHOLD", 0.5)

    r = client.post("/predict", json=BASE_APPLICATION)
    assert r.status_code == 200
    row = seen["row"]
    assert row["CREDIT_TO_INCOME"] == pytest.approx(5.0)
    assert row["ANNUITY_TO_INCOME"] == 0.0 or pd.isna(row["ANNUITY_TO_INCOME"])
    assert row["AGE_YEARS"] == pytest.approx(11_000 / 365.25)
    assert row["EMPLOYED_ANOMALY"] == 0
    assert set(seen["columns"]) == set(FEATURES)


def test_predict_rejects_non_positive_amounts(client):
    r = client.post("/predict", json={**BASE_APPLICATION, "amt_income_total": -5})
    assert r.status_code == 422


def test_predict_rejects_non_negative_age(client):
    r = client.post("/predict", json={**BASE_APPLICATION, "days_birth": 100})
    assert r.status_code == 422
