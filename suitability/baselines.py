"""Baselines the paper does not report, used here for contrast.

* Confidence threshold: alarm when mean max-softmax drops below a level.
* KS drift detector: per-feature two-sample Kolmogorov-Smirnov test on the
  *inputs* with a Bonferroni correction. It answers "did the data change?",
  not "did the model get worse?", so it fires on harmless shifts too.
"""

import numpy as np
from scipy import stats


def mean_confidence(model, X) -> float:
    return float(model.predict_proba(X).max(axis=1).mean())


def confidence_alarm(model, X, threshold: float) -> tuple[bool, float]:
    conf = mean_confidence(model, X)
    return conf < threshold, conf


def ks_drift(X_ref, X, alpha: float) -> tuple[bool, float]:
    """Return (alarm, Bonferroni-corrected min p-value) across features."""
    X_ref, X = np.asarray(X_ref), np.asarray(X)
    d = X.shape[1]
    pvals = []
    for j in range(d):
        if np.ptp(X_ref[:, j]) == 0 and np.ptp(X[:, j]) == 0 and X_ref[0, j] == X[0, j]:
            continue  # constant, identical feature (e.g. blank border pixels)
        pvals.append(stats.ks_2samp(X_ref[:, j], X[:, j]).pvalue)
    p = min(1.0, min(pvals) * len(pvals)) if pvals else 1.0
    return p < alpha, float(p)
