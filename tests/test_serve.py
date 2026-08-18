from fastapi.testclient import TestClient

from src.serve import app

client = TestClient(app)

VALID_PAYLOAD = {
    "Geography": "France",
    "Gender": "Female",
    "Age": 42,
    "CreditScore": 600,
    "Tenure": 3,
    "Balance": 0.0,
    "EstimatedSalary": 50000,
    "NumOfProducts": 1,
    "HasCrCard": 1,
    "IsActiveMember": 1,
}


def test_predict_valid_payload_returns_typed_response():
    response = client.post("/predict", json=VALID_PAYLOAD)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in (0, 1)
    assert body["prediction_label"] in ("Will Stay", "Will Churn")


def test_predict_rejects_invalid_gender():
    payload = {**VALID_PAYLOAD, "Gender": "Unknown"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_rejects_missing_field():
    payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "Age"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_rejects_out_of_range_age():
    payload = {**VALID_PAYLOAD, "Age": -5}
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
