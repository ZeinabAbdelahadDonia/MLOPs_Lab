import json

from app.data import generate_data
from app.drift import drift_report, population_stability_index, recommend_retraining


def test_psi_is_zero_for_identical_distributions():
    props = [0.1] * 10
    assert population_stability_index(props, props) == 0.0


def test_psi_grows_with_shift():
    assert population_stability_index([0.5, 0.5], [0.9, 0.1]) > 0.2


def _reference(trained):
    folder, _, _ = trained
    return json.loads((folder / "reference.json").read_text())


def test_no_drift_on_fresh_baseline_batch(trained):
    report = drift_report(generate_data(1000, seed=99), _reference(trained))
    assert report["drift_detected"] is False


def test_data_drift_is_detected(trained):
    report = drift_report(generate_data(1000, seed=99, scenario="data_drift"), _reference(trained))
    assert report["drift_detected"] is True
    assert "feature_0" in report["drifted_features"]


def test_concept_drift_is_invisible_to_feature_drift(trained):
    report = drift_report(generate_data(1000, seed=99, scenario="concept_drift"), _reference(trained))
    assert report["drift_detected"] is False


def test_recommendation_rules():
    assert recommend_retraining(0.0, 0.95, 0.96) == (False, [])
    assert recommend_retraining(0.67, None, None)[0] is True
    assert recommend_retraining(0.0, 0.60, 0.96)[0] is True
