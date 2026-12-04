import pytest
from fastapi.testclient import TestClient

from app import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_predict_valid(client):
    payload = {
        "gender": 1,
        "Near_Location": 1,
        "Partner": 0,
        "Promo_friends": 0,
        "Phone": 1,
        "Contract_period": 1,
        "Group_visits": 0,
        "Age": 27,
        "Avg_additional_charges_total": 120.5,
        "Month_to_end_contract": 1.0,
        "Lifetime": 2,
        "Avg_class_frequency_total": 1.2,
        "Avg_class_frequency_current_month": 0.4,
    }
    response = client.post("/predict", json=payload)
    data = response.json()
    assert response.status_code == 200
    assert 0.0 <= data["churn_probability"] <= 1.0
    assert isinstance(data["will_churn"], bool)


def test_predict_validation_error(client):
    check = client.post(
        "/predict",
        json={
            "gender": 10,
            "Near_Location": 1,
            "Partner": 0,
            "Promo_friends": 0,
            "Phone": 1,
            "Contract_period": 1,
            "Group_visits": 0,
            "Age": -5,
            "Avg_additional_charges_total": 120.5,
            "Month_to_end_contract": 1.0,
            "Lifetime": 2,
            "Avg_class_frequency_total": 1.2,
            "Avg_class_frequency_current_month": 0.4,
        },
    )
    assert check.status_code == 422
