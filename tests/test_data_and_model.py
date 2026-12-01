import numpy as np
import pytest

from app.config import FEATURE_NAMES, TARGET
from app.data import generate_data
from app.modeling import evaluate, load_model


def test_generate_data_shape_and_determinism():
    a = generate_data(200, seed=7)
    b = generate_data(200, seed=7)
    assert list(a.columns) == FEATURE_NAMES + [TARGET]
    assert a.equals(b)
    assert set(a[TARGET].unique()) == {0, 1}


def test_unknown_scenario_rejected():
    with pytest.raises(ValueError):
        generate_data(10, seed=1, scenario="nope")


def test_data_drift_shifts_features_only():
    base = generate_data(4000, seed=3)
    drift = generate_data(4000, seed=3, scenario="data_drift")
    assert drift["feature_0"].mean() - base["feature_0"].mean() > 1.0


def test_model_is_accurate_and_roundtrips(trained):
    folder, model, metrics = trained
    assert metrics["accuracy"] > 0.9
    reloaded = load_model(folder / "model.joblib")
    df = generate_data(100, seed=11)
    assert np.array_equal(model.predict(df[FEATURE_NAMES]), reloaded.predict(df[FEATURE_NAMES]))


def test_concept_drift_hurts_accuracy(trained):
    _, model, metrics = trained
    drifted = generate_data(2000, seed=5, scenario="concept_drift")
    assert evaluate(model, drifted)["accuracy"] < metrics["accuracy"] - 0.2
