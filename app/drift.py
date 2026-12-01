"""Drift detection (PSI + Kolmogorov-Smirnov) and a simple retraining recommendation."""
import numpy as np
import pandas as pd
from scipy import stats

from app.config import (
    ACCURACY_DROP_THRESHOLD,
    DRIFTED_FEATURE_SHARE,
    FEATURE_NAMES,
    KS_PVALUE_THRESHOLD,
    PSI_THRESHOLD,
)


def population_stability_index(expected, actual, eps: float = 1e-4) -> float:
    """PSI = sum((actual - expected) * ln(actual / expected)) over bins."""
    e = np.clip(np.asarray(expected, dtype=float), eps, None)
    a = np.clip(np.asarray(actual, dtype=float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def feature_drift(ref_feature: dict, values) -> dict:
    values = np.asarray(values, dtype=float)
    edges = np.asarray(ref_feature["bin_edges"])
    n_bins = len(edges) + 1
    actual = np.bincount(np.digitize(values, edges), minlength=n_bins) / len(values)
    psi = population_stability_index(ref_feature["bin_proportions"], actual)
    ks = stats.ks_2samp(np.asarray(ref_feature["sample"]), values)
    return {
        "psi": round(psi, 4),
        "ks_statistic": round(float(ks.statistic), 4),
        "ks_pvalue": float(ks.pvalue),
        "drifted": bool(psi >= PSI_THRESHOLD and ks.pvalue < KS_PVALUE_THRESHOLD),
    }


def drift_report(df: pd.DataFrame, reference: dict) -> dict:
    features = {name: feature_drift(reference["features"][name], df[name]) for name in FEATURE_NAMES}
    drifted = [name for name, r in features.items() if r["drifted"]]
    return {
        "features": features,
        "drifted_features": drifted,
        "drifted_share": round(len(drifted) / len(FEATURE_NAMES), 4),
        "drift_detected": bool(drifted),
    }


def recommend_retraining(drifted_share: float, observed_accuracy, baseline_accuracy) -> tuple[bool, list[str]]:
    """Return (recommend, reasons). A recommendation means "investigate and evaluate a candidate"."""
    reasons = []
    if drifted_share >= DRIFTED_FEATURE_SHARE:
        reasons.append(f"{drifted_share:.0%} of features drifted")
    if observed_accuracy is not None and baseline_accuracy is not None:
        if baseline_accuracy - observed_accuracy >= ACCURACY_DROP_THRESHOLD:
            reasons.append(
                f"observed accuracy {observed_accuracy:.3f} is below baseline {baseline_accuracy:.3f}"
            )
    return bool(reasons), reasons
