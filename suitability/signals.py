"""Per-sample signals computed from a classifier's logits.

The Suitability Filter never looks at labels of user data. Everything it knows
comes from these label-free signals of the model's output. The 12 below follow
the confidence/logit/loss/energy families the paper uses.
"""

import numpy as np
from scipy.special import logsumexp, softmax

SIGNAL_NAMES = (
    "conf_max",         # max softmax probability
    "conf_std",         # spread of the softmax vector
    "conf_entropy",     # predictive entropy
    "conf_ratio",       # p_2nd / p_1st (bounded version of the top-2 ratio)
    "conf_diff_top2",   # p_1st - p_2nd
    "gini",             # 1 - sum p^2
    "logit_mean",
    "logit_max",
    "logit_std",
    "logit_diff_top2",  # logit margin between top two classes
    "pred_loss",        # cross-entropy w.r.t. the *predicted* label
    "energy",           # -logsumexp(logits)
)


def compute_signals(logits: np.ndarray) -> np.ndarray:
    """Return an (n_samples, 12) matrix of signals, columns in SIGNAL_NAMES order."""
    logits = np.asarray(logits, dtype=float)
    probs = softmax(logits, axis=1)
    p = np.sort(probs, axis=1)[:, ::-1]
    z = np.sort(logits, axis=1)[:, ::-1]
    eps = 1e-12
    return np.column_stack(
        [
            p[:, 0],
            probs.std(axis=1),
            -(probs * np.log(probs + eps)).sum(axis=1),
            p[:, 1] / (p[:, 0] + eps),
            p[:, 0] - p[:, 1],
            1.0 - (probs**2).sum(axis=1),
            logits.mean(axis=1),
            z[:, 0],
            logits.std(axis=1),
            z[:, 0] - z[:, 1],
            -np.log(p[:, 0] + eps),
            -logsumexp(logits, axis=1),
        ]
    )


def classifier_logits(model, X: np.ndarray) -> np.ndarray:
    """Logits for any scikit-learn classifier with predict_proba.

    For a binary model we return [0, log-odds], which gives the same softmax as
    the model and keeps the logit signals informative. For multiclass we return
    log-probabilities (logits up to a per-sample constant).
    """
    proba = np.clip(model.predict_proba(X), 1e-7, 1 - 1e-7)
    if proba.shape[1] == 2:
        z = np.log(proba[:, 1]) - np.log(proba[:, 0])
        return np.column_stack([np.zeros_like(z), z])
    return np.log(proba)
