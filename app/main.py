"""FastAPI inference service with Prometheus metrics and drift monitoring."""
import logging
import time
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from app import config
from app.drift import drift_report, recommend_retraining
from app.modeling import load_model, load_reference

logger = logging.getLogger("mlops-api")

# --- Prometheus metrics -----------------------------------------------------
HTTP_REQUESTS = Counter("http_requests_total", "HTTP requests", ["method", "path", "status"])
PREDICTIONS = Counter("prediction_requests_total", "Predictions served", ["predicted_class"])
PREDICTION_LATENCY = Histogram("prediction_latency_seconds", "Time spent computing a prediction")
MODEL_LOADED = Gauge("model_loaded", "1 if a model is loaded")
DRIFT_DETECTED = Gauge("model_drift_detected", "1 if the latest monitored batch shows data drift")
DRIFTED_SHARE = Gauge("model_drifted_feature_share", "Share of features flagged as drifted")
FEATURE_PSI = Gauge("model_feature_psi", "PSI of each feature in the latest batch", ["feature"])
OBSERVED_ACCURACY = Gauge("model_observed_accuracy", "Accuracy on the latest labeled batch")
RETRAIN_RECOMMENDED = Gauge("model_retrain_recommended", "1 if retraining is recommended")


def load_artifacts(app: FastAPI) -> None:
    """(Re)load the serialized model and the training reference from disk."""
    app.state.model = None
    app.state.reference = None
    try:
        app.state.model = load_model(config.model_path())
    except FileNotFoundError:
        logger.warning("No model at %s. Run scripts/train.py, then POST /reload.", config.model_path())
    try:
        app.state.reference = load_reference(config.reference_path())
    except FileNotFoundError:
        logger.warning("No reference file at %s.", config.reference_path())
    MODEL_LOADED.set(1 if app.state.model is not None else 0)
    # Monitoring results describe the previous model/batch; clear them for the new one.
    DRIFT_DETECTED.set(0)
    DRIFTED_SHARE.set(0)
    RETRAIN_RECOMMENDED.set(0)
    OBSERVED_ACCURACY.set(float("nan"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts(app)
    yield


app = FastAPI(title="MLOps Lab API", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def count_requests(request: Request, call_next):
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        path = route.path if route else "unmatched"  # route template keeps label cardinality low
        if path != "/metrics":
            HTTP_REQUESTS.labels(request.method, path, str(status)).inc()


# --- Schemas ----------------------------------------------------------------
class PredictRequest(BaseModel):
    features: dict[str, float]


class PredictResponse(BaseModel):
    predicted_class: int
    probability_class_1: float


class Record(BaseModel):
    features: dict[str, float]
    label: int | None = None


class BatchRequest(BaseModel):
    records: list[Record] = Field(min_length=50, max_length=20000)


# --- Helpers ----------------------------------------------------------------
def require_model(request: Request):
    if request.app.state.model is None:
        raise HTTPException(503, "Model not loaded. Run scripts/train.py, then POST /reload.")
    return request.app.state.model


def to_frame(rows: list[dict[str, float]]) -> pd.DataFrame:
    expected = set(config.FEATURE_NAMES)
    for row in rows:
        if set(row) != expected:
            raise HTTPException(
                422,
                f"Features must be exactly {config.FEATURE_NAMES}; "
                f"missing={sorted(expected - set(row))}, unexpected={sorted(set(row) - expected)}",
            )
    return pd.DataFrame(rows)[config.FEATURE_NAMES]


# --- Endpoints --------------------------------------------------------------
@app.get("/health")
def health(request: Request):
    return {
        "status": "ok",
        "model_loaded": request.app.state.model is not None,
        "reference_loaded": request.app.state.reference is not None,
    }


@app.post("/reload")
def reload_artifacts(request: Request):
    """Load the model/reference files from disk (e.g. after training or promotion)."""
    load_artifacts(request.app)
    return health(request)


@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest, request: Request):
    model = require_model(request)
    frame = to_frame([body.features])
    start = time.perf_counter()
    proba = float(model.predict_proba(frame)[0, 1])
    PREDICTION_LATENCY.observe(time.perf_counter() - start)
    predicted = int(proba >= 0.5)
    PREDICTIONS.labels(str(predicted)).inc()
    return PredictResponse(predicted_class=predicted, probability_class_1=round(proba, 6))


@app.post("/monitor/batch")
def monitor_batch(body: BatchRequest, request: Request):
    """Compare a batch of records with the training reference and update monitoring gauges.

    If records carry a `label`, observed accuracy is computed as well.
    """
    model = require_model(request)
    reference = request.app.state.reference
    if reference is None:
        raise HTTPException(503, "Reference statistics not loaded. Run scripts/train.py, then POST /reload.")

    frame = to_frame([r.features for r in body.records])
    report = drift_report(frame, reference)

    labeled = [(i, r.label) for i, r in enumerate(body.records) if r.label is not None]
    observed = None
    if labeled:
        idx, labels = zip(*labeled)
        preds = model.predict(frame.iloc[list(idx)])
        observed = round(float((preds == pd.Series(labels).to_numpy()).mean()), 4)
        OBSERVED_ACCURACY.set(observed)

    baseline = reference.get("baseline_metrics", {}).get("accuracy")
    recommend, reasons = recommend_retraining(report["drifted_share"], observed, baseline)

    DRIFT_DETECTED.set(int(report["drift_detected"]))
    DRIFTED_SHARE.set(report["drifted_share"])
    RETRAIN_RECOMMENDED.set(int(recommend))
    for name, result in report["features"].items():
        FEATURE_PSI.labels(name).set(result["psi"])

    return {
        "n_records": len(body.records),
        "drift": report,
        "observed_accuracy": observed,
        "baseline_accuracy": baseline,
        "retrain_recommended": recommend,
        "reasons": reasons,
    }


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
