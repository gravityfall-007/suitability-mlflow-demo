"""The Suitability Filter (Pouget, Yaghini, Rabanser, Papernot; ICML 2025).

Pipeline:
  1. signals      : 12 label-free values from the model's output per sample
  2. estimator    : logistic regression P(model is correct | signals), fit on a
                    labelled holdout D_sf that is separate from train and test
  3. estimates    : mean predicted correctness on the labelled test set and on
                    the unlabelled user batch
  4. test         : one-sided Welch t-test (non-inferiority)
                    H0: acc_user <= acc_test - m
                    H1: acc_user >  acc_test - m
                    reject H0 -> SUITABLE, otherwise INCONCLUSIVE
"""

from dataclasses import asdict, dataclass
from functools import partial

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .signals import classifier_logits, compute_signals

SUITABLE = "SUITABLE"
INCONCLUSIVE = "INCONCLUSIVE"


@dataclass(frozen=True)
class SuitabilityResult:
    decision: str
    p_value: float
    t_stat: float
    est_user_acc: float
    est_test_acc: float
    margin: float
    alpha: float
    n_user: int
    n_test: int

    @property
    def suitable(self) -> bool:
        return self.decision == SUITABLE

    def as_dict(self) -> dict:
        return asdict(self)


def welch_noninferiority(
    user_scores: np.ndarray, test_scores: np.ndarray, margin: float, alpha: float
) -> SuitabilityResult:
    """One-sided Welch t-test of H0: mean(user) <= mean(test) - margin."""
    user_scores = np.asarray(user_scores, dtype=float)
    test_scores = np.asarray(test_scores, dtype=float)
    res = stats.ttest_ind(
        user_scores, test_scores - margin, equal_var=False, alternative="greater"
    )
    p = float(res.pvalue)
    return SuitabilityResult(
        decision=SUITABLE if p < alpha else INCONCLUSIVE,
        p_value=p,
        t_stat=float(res.statistic),
        est_user_acc=float(user_scores.mean()),
        est_test_acc=float(test_scores.mean()),
        margin=float(margin),
        alpha=float(alpha),
        n_user=len(user_scores),
        n_test=len(test_scores),
    )


class SuitabilityFilter:
    """Decide whether a classifier's accuracy on unlabelled user data is acceptable."""

    def __init__(self, model, C: float = 1.0):
        self.model = model
        self.C = C
        self.logits_fn = partial(classifier_logits, model)

    def fit(self, X_sf, y_sf, X_test) -> "SuitabilityFilter":
        logits = self.logits_fn(X_sf)
        correct = (logits.argmax(axis=1) == np.asarray(y_sf)).astype(int)
        if correct.min() == correct.max():
            raise ValueError("D_sf must contain both correct and incorrect predictions")
        self.estimator_ = make_pipeline(
            StandardScaler(), LogisticRegression(C=self.C, max_iter=2000)
        )
        self.estimator_.fit(compute_signals(logits), correct)
        self.sf_accuracy_ = float(correct.mean())
        self.test_scores_ = self.correctness(X_test)
        return self

    def correctness(self, X) -> np.ndarray:
        """Estimated probability that the model is correct on each sample of X."""
        return self.estimator_.predict_proba(compute_signals(self.logits_fn(X)))[:, 1]

    def test(self, X_user, margin: float = 0.05, alpha: float = 0.05) -> SuitabilityResult:
        return welch_noninferiority(self.correctness(X_user), self.test_scores_, margin, alpha)
