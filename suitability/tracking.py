"""MLflow integration.

* log_training   : classifier + correctness estimator + the gate as a pyfunc model,
                   registered in the Model Registry with the alias "champion".
* log_monitoring : one run per monitoring scenario; every daily decision is a
                   step-indexed metric, so the MLflow UI draws the timeline.
"""

import logging
import os
import warnings
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature

from .filter import SuitabilityFilter
from .monitor import MonitorConfig, MonitoredSystem, summarize
from .plots import timeline_figure, toy_scatter_figure
from .signals import SIGNAL_NAMES

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PACKAGE_DIR = Path(__file__).resolve().parent
EXPERIMENT = "suitability-filter-demo"
GATE_ALIAS = "champion"

# Keep demo output readable: these are expected, harmless notices for this project.
warnings.filterwarnings("ignore", message=".*Inferred schema contains integer column.*")
warnings.filterwarnings("ignore", message="X has feature names, but MLPClassifier was fitted without")
logging.getLogger("mlflow").setLevel(logging.WARNING)
logging.getLogger("mlflow.utils.environment").setLevel(logging.ERROR)  # "Failed to resolve pip version"


def setup(experiment: str = EXPERIMENT) -> None:
    uri = os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)


class SuitabilityGate(mlflow.pyfunc.PythonModel):
    """Deployment gate: given an unlabelled user batch, may the model serve it?

    Input : DataFrame, one row per user sample (model features).
    Params: margin, alpha (overridable per call).
    Output: one-row DataFrame with the decision, p-value and accuracy estimates.
    """

    # The gate is logged with an explicit signature, so MLflow's type-hint based
    # validation (and its "add type hints" notice) is not needed.
    _skip_type_hint_validation = True

    def __init__(self, sf: SuitabilityFilter, margin: float = 0.05, alpha: float = 0.05):
        self.sf = sf
        self.margin = margin
        self.alpha = alpha

    def predict(self, context, model_input, params=None):
        params = params or {}
        X = np.asarray(model_input, dtype=float)
        r = self.sf.test(
            X,
            margin=float(params.get("margin", self.margin)),
            alpha=float(params.get("alpha", self.alpha)),
        )
        return pd.DataFrame([r.as_dict()])


def gate_model_name(world_name: str) -> str:
    return f"suitability-gate-{world_name}"


def log_training(system: MonitoredSystem, register: bool = True) -> None:
    """Log classifier, estimator and gate into the active run."""
    world, sf = system.world, system.sf
    X_te, y_te = system.splits["test"]
    mlflow.log_params(
        {
            "world": world.name,
            "seed": system.seed,
            "classifier": "MLPClassifier",
            "hidden_layer_sizes": str(system.model.hidden_layer_sizes),
            "estimator": "StandardScaler+LogisticRegression",
            "n_signals": len(SIGNAL_NAMES),
            **{f"n_{k}": len(v[1]) for k, v in system.splits.items()},
        }
    )
    est_test = float(sf.test_scores_.mean())
    mlflow.log_metrics(
        {
            "test_acc": system.test_acc,
            "sf_holdout_acc": sf.sf_accuracy_,
            "est_test_acc": est_test,
            "test_calibration_gap": est_test - system.test_acc,
            "test_mean_conf": system.test_mean_conf,
        }
    )

    # Which signals does the correctness estimator rely on?
    coefs = sf.estimator_[-1].coef_.ravel()
    coef_df = pd.DataFrame({"signal": SIGNAL_NAMES, "coef_standardized": coefs})
    mlflow.log_table(coef_df, "estimator_coefficients.json")

    feature_df = pd.DataFrame(X_te[:50], columns=list(world.feature_names))
    mlflow.sklearn.log_model(
        system.model,
        name="classifier",
        input_example=feature_df.head(5),
        signature=infer_signature(feature_df, system.model.predict(feature_df.to_numpy())),
        # MLflow saves sklearn models with skops, which must be told the MLP's optimizer is safe
        skops_trusted_types=["sklearn.neural_network._stochastic_optimizers.AdamOptimizer"],
    )

    gate = SuitabilityGate(sf)
    params = {"margin": 0.05, "alpha": 0.05}
    out = gate.predict(None, feature_df, params)
    info = mlflow.pyfunc.log_model(
        name="suitability_gate",
        python_model=gate,
        code_paths=[str(PACKAGE_DIR)],
        signature=infer_signature(feature_df, out, params=params),
        input_example=feature_df,
        registered_model_name=gate_model_name(world.name) if register else None,
    )
    if register and info.registered_model_version is not None:
        mlflow.MlflowClient().set_registered_model_alias(
            gate_model_name(world.name), GATE_ALIAS, info.registered_model_version
        )


def log_monitoring(
    system: MonitoredSystem, cfg: MonitorConfig, df: pd.DataFrame, scenario: str = "", expectation: str = ""
) -> dict:
    """Log one monitoring timeline into the active run and return its summary."""
    mlflow.log_params({"world": system.world.name, **cfg.as_dict()})
    mlflow.set_tags(
        {
            "scenario": scenario,
            "expectation": expectation,
            "final_decision": df["decision"].iloc[-1],
        }
    )
    mlflow.log_metric("test_acc", system.test_acc)
    for row in df.to_dict("records"):
        mlflow.log_metrics(
            {
                k: float(row[k])
                for k in (
                    "shift_strength", "true_acc", "batch_acc", "est_user_acc", "threshold",
                    "p_value", "suitable", "harmful", "false_suitable",
                    "mean_conf", "conf_alarm", "ks_pvalue", "ks_alarm",
                )
            },
            step=int(row["day"]),
        )
    summary = summarize(df)
    mlflow.log_metrics({f"summary_{k}": v for k, v in summary.items()})
    mlflow.log_table(df, "timeline.json")

    fig = timeline_figure(df, system.test_acc, cfg.margin, title=scenario or cfg.shift)
    mlflow.log_figure(fig, "timeline.png")
    if system.world.name == "toy2d":
        rng = np.random.default_rng(cfg.seed + 7)
        X, y = system.world.sample_user(400, cfg.shift, cfg.strength_on(cfg.days), rng)
        mlflow.log_figure(
            toy_scatter_figure(system, X, y, title=f"day {cfg.days}: {cfg.shift}"), "data_last_day.png"
        )
    import matplotlib.pyplot as plt

    plt.close("all")
    return summary
