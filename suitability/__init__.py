"""Suitability Filter demo: a statistical deployment gate tracked with MLflow."""

from .filter import INCONCLUSIVE, SUITABLE, SuitabilityFilter, SuitabilityResult, welch_noninferiority
from .signals import SIGNAL_NAMES, compute_signals

__all__ = [
    "INCONCLUSIVE",
    "SIGNAL_NAMES",
    "SUITABLE",
    "SuitabilityFilter",
    "SuitabilityResult",
    "compute_signals",
    "welch_noninferiority",
]
