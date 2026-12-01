import numpy as np
import pytest

from suitability import INCONCLUSIVE, SUITABLE, welch_noninferiority
from suitability.data import DigitsWorld, ToyWorld
from suitability.monitor import MonitorConfig, build_system, simulate, summarize
from suitability.signals import SIGNAL_NAMES, compute_signals


def test_signals_shape_and_finite():
    logits = np.random.default_rng(0).normal(size=(50, 3)) * 5
    s = compute_signals(logits)
    assert s.shape == (50, len(SIGNAL_NAMES))
    assert np.isfinite(s).all()


def test_welch_rejects_when_user_clearly_not_worse():
    rng = np.random.default_rng(0)
    test = rng.uniform(0.85, 1.0, 1000)
    user = rng.uniform(0.85, 1.0, 500)
    assert welch_noninferiority(user, test, margin=0.05, alpha=0.05).decision == SUITABLE


def test_welch_inconclusive_when_user_worse():
    rng = np.random.default_rng(0)
    test = rng.uniform(0.85, 1.0, 1000)
    user = test[:500] - 0.2
    assert welch_noninferiority(user, test, margin=0.05, alpha=0.05).decision == INCONCLUSIVE


@pytest.fixture(scope="module")
def toy_system():
    return build_system(ToyWorld(), seed=0)


def test_no_shift_is_suitable(toy_system):
    s = summarize(simulate(toy_system, MonitorConfig(shift="none")))
    assert s["days_suitable"] >= 28


def test_harmful_shift_is_caught(toy_system):
    df = simulate(toy_system, MonitorConfig(shift="covariate_harmful", strength=1.0, schedule="step"))
    assert (df.loc[df.day > 10, "decision"] == INCONCLUSIVE).all()


def test_benign_shift_passes_but_ks_alarms(toy_system):
    s = summarize(simulate(toy_system, MonitorConfig(shift="covariate_benign")))
    assert s["days_suitable"] >= 28
    assert s["ks_alarms_on_safe_days"] >= 10


def test_extrapolation_breaks_calibration(toy_system):
    """Documented failure mode (paper Remark 4.5): confidently wrong model."""
    s = summarize(simulate(toy_system, MonitorConfig(shift="extrapolation")))
    assert s["sf_false_suitable"] > 0
    assert s["final_est_user_acc"] - s["final_true_acc"] > 0.3


def test_digits_world_runs():
    system = build_system(DigitsWorld(), seed=0)
    assert system.test_acc > 0.9
    s = summarize(simulate(system, MonitorConfig(shift="rotation", strength=1.0)))
    assert s["sf_caught_harm"] > 0
