"""Simulate a model in production: one user batch arrives per day and is gated."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier

from .baselines import confidence_alarm, ks_drift, mean_confidence
from .filter import SuitabilityFilter


@dataclass
class MonitorConfig:
    shift: str = "none"
    strength: float = 1.0      # final shift strength in [0, 1]
    margin: float = 0.05       # m: tolerated accuracy drop
    alpha: float = 0.05        # significance level of each daily test
    batch_size: int = 200      # n: user samples per day
    days: int = 30
    onset_day: int = 10        # shift starts after this day
    schedule: str = "ramp"     # "ramp" to full strength by the last day, or "step"
    conf_drop: float = 0.05    # confidence baseline alarms below test mean conf - conf_drop
    bonferroni: bool = False   # divide alpha by number of days (repeated-testing fix)
    seed: int = 0

    def strength_on(self, day: int) -> float:
        if day <= self.onset_day or self.shift == "none":
            return 0.0
        if self.schedule == "step":
            return self.strength
        return self.strength * (day - self.onset_day) / max(1, self.days - self.onset_day)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class MonitoredSystem:
    world: object
    model: MLPClassifier
    sf: SuitabilityFilter
    splits: dict
    test_acc: float
    test_mean_conf: float
    seed: int

    @property
    def X_ref(self):
        return self.splits["test"][0]


def build_system(world, seed: int = 0, hidden=(32, 32)) -> MonitoredSystem:
    """Train the classifier M on D_train and the suitability filter on D_sf."""
    splits = world.make_splits(seed=seed)
    X_tr, y_tr = splits["train"]
    model = MLPClassifier(hidden_layer_sizes=hidden, max_iter=1000, random_state=seed)
    model.fit(X_tr, y_tr)
    X_te, y_te = splits["test"]
    sf = SuitabilityFilter(model).fit(*splits["sf"], X_te)
    return MonitoredSystem(
        world=world,
        model=model,
        sf=sf,
        splits=splits,
        test_acc=float((model.predict(X_te) == y_te).mean()),
        test_mean_conf=mean_confidence(model, X_te),
        seed=seed,
    )


def population_accuracy(system, shift, strength, rng, n=5000) -> float:
    X, y = system.world.sample_user(n, shift, strength, rng)
    return float((system.model.predict(X) == y).mean())


def simulate(system: MonitoredSystem, cfg: MonitorConfig) -> pd.DataFrame:
    """Run the daily gate for cfg.days days and return one row per day."""
    rng = np.random.default_rng(cfg.seed + 1000)
    alpha_day = cfg.alpha / cfg.days if cfg.bonferroni else cfg.alpha
    conf_threshold = system.test_mean_conf - cfg.conf_drop
    rows = []
    for day in range(1, cfg.days + 1):
        s = cfg.strength_on(day)
        X, y = system.world.sample_user(cfg.batch_size, cfg.shift, s, rng)
        r = system.sf.test(X, margin=cfg.margin, alpha=alpha_day)
        conf_alarm, conf = confidence_alarm(system.model, X, conf_threshold)
        ks_alarm, ks_p = ks_drift(system.X_ref, X, cfg.alpha)
        pop_acc = population_accuracy(system, cfg.shift, s, rng)
        harmful = pop_acc < system.test_acc - cfg.margin
        rows.append(
            dict(
                day=day,
                shift_strength=s,
                batch_acc=float((system.model.predict(X) == y).mean()),
                true_acc=pop_acc,
                est_user_acc=r.est_user_acc,
                est_test_acc=r.est_test_acc,
                threshold=r.est_test_acc - cfg.margin,
                p_value=r.p_value,
                decision=r.decision,
                suitable=int(r.suitable),
                harmful=int(harmful),
                false_suitable=int(r.suitable and harmful),
                mean_conf=conf,
                conf_alarm=int(conf_alarm),
                ks_pvalue=ks_p,
                ks_alarm=int(ks_alarm),
            )
        )
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> dict:
    """Aggregate a timeline into the numbers worth comparing across runs."""
    safe = df["harmful"] == 0
    harm = ~safe
    return {
        "days_suitable": int(df["suitable"].sum()),
        "days_inconclusive": int((1 - df["suitable"]).sum()),
        "days_harmful": int(harm.sum()),
        "sf_false_suitable": int(df["false_suitable"].sum()),
        "sf_caught_harm": int((harm & (df["suitable"] == 0)).sum()),
        "ks_alarms": int(df["ks_alarm"].sum()),
        "ks_alarms_on_safe_days": int((safe & (df["ks_alarm"] == 1)).sum()),
        "conf_alarms": int(df["conf_alarm"].sum()),
        "conf_alarms_on_safe_days": int((safe & (df["conf_alarm"] == 1)).sum()),
        "final_true_acc": float(df["true_acc"].iloc[-1]),
        "final_est_user_acc": float(df["est_user_acc"].iloc[-1]),
        "mean_abs_est_error": float((df["est_user_acc"] - df["true_acc"]).abs().mean()),
    }
