"""Figures logged to MLflow and shown in the dashboard."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def timeline_figure(df, test_acc: float, margin: float, title: str = ""):
    """True vs. estimated accuracy per day, with filter decisions and baseline alarms."""
    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(10, 5.6), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    d = df["day"]
    ax.plot(d, df["true_acc"], "-", color="#1f77b4", lw=2, label="true accuracy (hidden in prod)")
    ax.plot(d, df["est_user_acc"], ":", color="#ff7f0e", lw=2.2, label="estimated accuracy (filter)")
    ax.axhline(test_acc - margin, color="#7f7f7f", ls="--", lw=1, label=f"test acc − m (m={margin:g})")
    lo = min(df["true_acc"].min(), df["est_user_acc"].min(), test_acc - margin) - 0.05
    ax.set_ylim(max(0.0, lo), 1.0)
    ax.set_ylabel("accuracy")
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title(title)

    # decision strip + baseline alarms
    colors = np.where(df["suitable"] == 1, "#2ca02c", "#e6b800")
    ax2.scatter(d, np.full(len(d), 2), c=colors, marker="s", s=70)
    ax2.scatter(d[df["conf_alarm"] == 1], np.full((df["conf_alarm"] == 1).sum(), 1), marker="^", c="#d62728", s=40)
    ax2.scatter(d[df["ks_alarm"] == 1], np.full((df["ks_alarm"] == 1).sum(), 0), marker="D", c="#9467bd", s=30)
    harm = df["harmful"] == 1
    if harm.any():
        ax2.axvspan(d[harm].min() - 0.5, d[harm].max() + 0.5, color="#d62728", alpha=0.07)
    ax2.set_yticks([0, 1, 2], ["KS alarm", "conf alarm", "filter"])
    ax2.set_ylim(-0.7, 2.7)
    ax2.set_xlabel("day   (green = SUITABLE, yellow = INCONCLUSIVE, red band = truly harmful days)")
    fig.tight_layout()
    return fig


def toy_scatter_figure(system, X_user, y_user, title: str = ""):
    """Toy world: true boundary, model boundary, training data and a user batch."""
    world, model = system.world, system.model
    X_tr, _ = system.splits["train"]
    lo = np.minimum(X_tr.min(0), X_user.min(0)) - 0.5
    hi = np.maximum(X_tr.max(0), X_user.max(0)) + 0.5
    xx, yy = np.meshgrid(np.linspace(lo[0], hi[0], 250), np.linspace(lo[1], hi[1], 250))
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    proba = model.predict_proba(grid)[:, 1].reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.contourf(xx, yy, proba, levels=20, cmap="RdBu_r", alpha=0.25)
    ax.contour(xx, yy, proba, levels=[0.5], colors="k", linewidths=1.5)
    xs = np.linspace(lo[0], hi[0], 300)
    ax.plot(xs, world.true_boundary(xs), "g--", lw=2, label="true boundary")
    ax.plot([], [], "k-", label="model boundary")
    ax.scatter(*X_tr[::8].T, s=6, c="#999999", alpha=0.5, label="train (subsample)")
    wrong = model.predict(X_user) != y_user
    ax.scatter(*X_user[~wrong].T, s=14, c=np.where(y_user[~wrong] == 1, "#d62728", "#1f77b4"), label="user batch")
    ax.scatter(*X_user[wrong].T, s=40, facecolors="none", edgecolors="k", lw=1.2, label="misclassified")
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.legend(loc="lower left", fontsize=7)
    ax.set_title(title)
    fig.tight_layout()
    return fig
