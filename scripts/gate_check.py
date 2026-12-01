"""Use the registered gate the way a deployment pipeline would.

    uv run python scripts/gate_check.py --shift covariate_harmful --strength 1.0
    uv run python scripts/gate_check.py --world digits --shift rotation --strength 0.8

Loads models:/suitability-gate-<world>@champion from the MLflow Model Registry,
draws one unlabelled user batch and prints whether the classifier may serve it.
The decision is logged as a small "gate-check" run.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import suitability.tracking  # noqa: F401  (configures MLflow logging first)
import mlflow
import numpy as np
import pandas as pd

from suitability import tracking
from suitability.data import WORLDS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world", default="toy2d", choices=list(WORLDS))
    ap.add_argument("--shift", default="none")
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    tracking.setup()
    uri = f"models:/{tracking.gate_model_name(args.world)}@{tracking.GATE_ALIAS}"
    gate = mlflow.pyfunc.load_model(uri)

    world = WORLDS[args.world]()
    X, y = world.sample_user(args.n, args.shift, args.strength, np.random.default_rng(args.seed))
    batch = pd.DataFrame(X, columns=list(world.feature_names))
    result = gate.predict(batch, params={"margin": args.margin, "alpha": args.alpha}).iloc[0]

    print(f"gate         : {uri}")
    print(f"user batch   : n={args.n}, shift={args.shift}, strength={args.strength}")
    print(f"est. acc     : user {result.est_user_acc:.3f} vs test {result.est_test_acc:.3f} (m={args.margin})")
    print(f"p-value      : {result.p_value:.4g}  (alpha={args.alpha})")
    print(f"DECISION     : {result.decision}")

    with mlflow.start_run(run_name=f"gate-check-{args.world}-{args.shift}"):
        mlflow.set_tags({"stage": "gate-check", "decision": result.decision, "gate_uri": uri})
        mlflow.log_params(vars(args))
        mlflow.log_metrics(
            {"p_value": result.p_value, "est_user_acc": result.est_user_acc,
             "est_test_acc": result.est_test_acc, "suitable": float(result.decision == "SUITABLE")}
        )


if __name__ == "__main__":
    main()
