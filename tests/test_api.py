from app.config import FEATURE_NAMES, TARGET
from app.data import generate_data

GOOD = {"features": {"feature_0": 0.2, "feature_1": -1.1, "feature_2": 0.5,
                     "feature_3": 1.2, "feature_4": -0.4, "feature_5": 0.7}}


def _records(scenario, n=300, seed=21):
    df = generate_data(n, seed=seed, scenario=scenario)
    return [{"features": r[FEATURE_NAMES].to_dict(), "label": int(r[TARGET])} for _, r in df.iterrows()]


def test_health_with_model(client):
    body = client.get("/health").json()
    assert body["model_loaded"] is True and body["reference_loaded"] is True


def test_predict(client):
    resp = client.post("/predict", json=GOOD)
    assert resp.status_code == 200
    body = resp.json()
    assert body["predicted_class"] in (0, 1)
    assert 0.0 <= body["probability_class_1"] <= 1.0


def test_predict_rejects_wrong_features(client):
    bad = {"features": {"feature_0": 1.0}}
    assert client.post("/predict", json=bad).status_code == 422


def test_service_without_model(empty_client):
    assert empty_client.get("/health").json()["model_loaded"] is False
    assert empty_client.post("/predict", json=GOOD).status_code == 503


def test_metrics_endpoint(client):
    client.post("/predict", json=GOOD)
    text = client.get("/metrics").text
    for name in ("prediction_requests_total", "http_requests_total",
                 "prediction_latency_seconds_count", "model_drift_detected"):
        assert name in text


def test_monitor_data_drift(client):
    body = client.post("/monitor/batch", json={"records": _records("data_drift")}).json()
    assert body["drift"]["drift_detected"] is True
    assert body["retrain_recommended"] is True


def test_monitor_concept_drift(client):
    body = client.post("/monitor/batch", json={"records": _records("concept_drift")}).json()
    assert body["drift"]["drift_detected"] is False
    assert body["observed_accuracy"] < body["baseline_accuracy"] - 0.05
    assert body["retrain_recommended"] is True


def test_monitor_baseline_is_healthy(client):
    body = client.post("/monitor/batch", json={"records": _records("baseline")}).json()
    assert body["retrain_recommended"] is False


def test_reload_endpoint(client):
    assert client.post("/reload").json()["model_loaded"] is True
