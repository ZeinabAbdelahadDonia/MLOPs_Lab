"""Training, evaluation and serialization (Joblib) of the model and its drift reference."""
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.config import FEATURE_NAMES, TARGET

N_BINS = 10
REFERENCE_SAMPLE_SIZE = 1000


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])


def train_model(train_df: pd.DataFrame) -> Pipeline:
    model = build_pipeline()
    model.fit(train_df[FEATURE_NAMES], train_df[TARGET])
    return model


def evaluate(model: Pipeline, df: pd.DataFrame) -> dict:
    y_true = df[TARGET]
    y_pred = model.predict(df[FEATURE_NAMES])
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }


def build_reference(train_df: pd.DataFrame, metrics: dict, seed: int = 42) -> dict:
    """Summarize the training features so live batches can be compared against them."""
    rng = np.random.default_rng(seed)
    features = {}
    for name in FEATURE_NAMES:
        values = train_df[name].to_numpy()
        # Interior decile edges; np.digitize turns them into N_BINS bins.
        edges = np.quantile(values, np.linspace(0, 1, N_BINS + 1)[1:-1])
        proportions = np.bincount(np.digitize(values, edges), minlength=N_BINS) / len(values)
        sample = rng.choice(values, size=min(REFERENCE_SAMPLE_SIZE, len(values)), replace=False)
        features[name] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "bin_edges": edges.tolist(),
            "bin_proportions": proportions.tolist(),
            "sample": sample.tolist(),
        }
    return {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_train": int(len(train_df)),
        "baseline_metrics": metrics,
        "features": features,
    }


def save_model(model: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load_model(path: Path) -> Pipeline:
    return joblib.load(path)


def save_reference(reference: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reference))


def load_reference(path: Path) -> dict:
    return json.loads(path.read_text())
