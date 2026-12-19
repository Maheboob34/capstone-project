import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture()
def client(model_dir, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(model_dir))
    import api

    with TestClient(api.app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_ok(client):
    r = client.post("/predict", json={"eva": "8011160", "delay_min": 25, "hour": 8, "dow": 1, "train_type": "ICE"})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["p_k2"] <= 1 and body["band"] in {"normal", "elevated", "high"}


def test_predict_rejects_invalid_hour(client):
    assert client.post("/predict", json={"delay_min": 25, "hour": 30, "dow": 1}).status_code == 422


def test_predict_rejects_missing_fields(client):
    assert client.post("/predict", json={"hour": 8}).status_code == 422


def test_station_search(client):
    r = client.get("/stations", params={"q": "berlin"})
    assert r.status_code == 200 and r.json()[0]["station_name"] == "Berlin Hbf"
