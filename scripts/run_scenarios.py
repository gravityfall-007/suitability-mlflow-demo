"""Run the full scenario sweep and track everything in MLflow.

    uv run python scripts/run_scenarios.py
    uv run mlflow ui --backend-store-uri sqlite:///mlflow.db

Creates one parent run ("sweep") containing:
  * a training run per world (classifier + registered suitability gate)
  * one run per scenario from the seminar plan's "predict, then run" table
"""

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import suitability.tracking  # noqa: F401  (configures MLflow logging first)
import mlflow
import pandas as pd

from suitability import tracking
from suitability.data import WORLDS
from suitability.monitor import MonitorConfig, build_system, simulate

# name, world, config overrides, what the plan predicts
SCENARIOS = [
    ("01_no_shift", "toy2d", dict(shift="none"),
     "SUITABLE every day"),
    ("02_harmful_shift", "toy2d", dict(shift="covariate_harmful"),
     "flips to INCONCLUSIVE once accuracy falls below test acc - m"),
    ("03_harmful_large_margin", "toy2d", dict(shift="covariate_harmful", margin=0.15),
     "more SUITABLE days: a bigger drop is tolerated"),
    ("04_small_batch", "toy2d", dict(shift="none", batch_size=5),
     "INCONCLUSIVE on some days despite no shift: too little evidence"),
    ("05_benign_shift", "toy2d", dict(shift="covariate_benign"),
     "filter stays SUITABLE while the KS drift detector alarms"),
    ("06_label_shift", "toy2d", dict(shift="label"),
     "outside the paper's scope (covariate shift only)"),
    ("07_extrapolation", "toy2d", dict(shift="extrapolation"),
     "calibration failure: confidently wrong model, filter wrongly SUITABLE (Remark 4.5)"),
    ("08_concept_shift", "toy2d", dict(shift="concept"),
     "missed: inputs and outputs unchanged, only P(y|x) moved"),
    ("09_margin_zero", "toy2d", dict(shift="none", margin=0.0),
     "paper's headline m=0: mostly INCONCLUSIVE even with no shift"),
    ("10_repeated_tests", "toy2d",
     dict(shift="covariate_harmful", strength=0.35, schedule="step", onset_day=0, days=60),
     "accuracy just below test acc - m: daily alpha=0.05 tests produce false SUITABLE days"),
    ("11_repeated_tests_bonferroni", "toy2d",
     dict(shift="covariate_harmful", strength=0.35, schedule="step", onset_day=0, days=60, bonferroni=True),
     "same, with alpha/days: fewer false SUITABLE days"),
    ("12_digits_noise", "digits", dict(shift="noise"),
     "real images: pixel noise is harmful and detected"),
    ("13_digits_rotation", "digits", dict(shift="rotation"),
     "real images: rotation is harmful and detected"),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=200)
    ap.add_argument("--only", nargs="*", help="run only scenarios whose name contains one of these strings")
    ap.add_argument("--no-register", action="store_true", help="skip Model Registry")
    args = ap.parse_args()

    tracking.setup()
    base = MonitorConfig(seed=args.seed, batch_size=args.batch_size)
    scenarios = [s for s in SCENARIOS if not args.only or any(o in s[0] for o in args.only)]

    rows = []
    with mlflow.start_run(run_name=f"sweep-{time.strftime('%Y%m%d-%H%M%S')}") as parent:
        mlflow.log_params({"seed": args.seed, "batch_size": args.batch_size, "n_scenarios": len(scenarios)})
        systems = {}
        for world_name in sorted({s[1] for s in scenarios}):
            print(f"[train] {world_name}")
            systems[world_name] = build_system(WORLDS[world_name](), seed=args.seed)
            with mlflow.start_run(run_name=f"train-{world_name}", nested=True):
                mlflow.set_tag("stage", "train")
                tracking.log_training(systems[world_name], register=not args.no_register)

        for name, world_name, overrides, expectation in scenarios:
            system = systems[world_name]
            cfg = replace(base, **overrides)
            df = simulate(system, cfg)
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.set_tag("stage", "monitor")
                summary = tracking.log_monitoring(system, cfg, df, scenario=name, expectation=expectation)
            rows.append({"scenario": name, "expectation": expectation, **summary})
            print(
                f"[run] {name:30s} suitable {summary['days_suitable']:2d}/{len(df):<2d}"
                f" harmful {summary['days_harmful']:2d}  false-SUITABLE {summary['sf_false_suitable']:2d}"
                f"  KS alarms {summary['ks_alarms']:2d} (on safe days {summary['ks_alarms_on_safe_days']:2d})"
                f"  true/est acc {summary['final_true_acc']:.2f}/{summary['final_est_user_acc']:.2f}"
            )

        table = pd.DataFrame(rows)
        mlflow.log_table(table, "sweep_summary.json")
        mlflow.log_text(table.to_markdown(index=False, floatfmt=".3f"), "sweep_summary.md")
        print(f"\nParent run: {parent.info.run_id}")
        print(f"Open the UI:  uv run mlflow ui --backend-store-uri {mlflow.get_tracking_uri()}")


if __name__ == "__main__":
    main()
