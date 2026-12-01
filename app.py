"""Streamlit monitoring dashboard for the Suitability Filter.

    uv run streamlit run app.py

Simulates 30 days of user batches, shows what the filter decides each day next
to the hidden ground truth and two baselines, and can log the run to MLflow.
"""

import numpy as np
import pandas as pd
import streamlit as st

from suitability import tracking
from suitability.data import WORLDS
from suitability.monitor import MonitorConfig, build_system, simulate, summarize
from suitability.plots import timeline_figure, toy_scatter_figure

st.set_page_config(page_title="Suitability Filter monitor", layout="wide")

SHIFT_HELP = {
    "none": "No shift: user data looks like test data.",
    "covariate_harmful": "Blobs move onto the noisy boundary: accuracy really drops.",
    "covariate_benign": "Blobs slide along the flat boundary: inputs change, accuracy does not.",
    "extrapolation": "Blobs move into a region never seen in training: the model is confidently wrong.",
    "label": "Class balance changes (label shift): outside the paper's scope.",
    "concept": "P(y|x) changes, inputs do not: invisible to any label-free check.",
    "noise": "Gaussian pixel noise on the digits.",
    "rotation": "Rotated digits.",
}


@st.cache_resource(show_spinner="Training classifier and suitability filter…")
def get_system(world_name: str, seed: int):
    return build_system(WORLDS[world_name](), seed=seed)


with st.sidebar:
    st.header("Controls")
    world_name = st.selectbox("World", list(WORLDS), format_func={"toy2d": "Toy 2-D", "digits": "Digits 8×8"}.get)
    system = get_system(world_name, 0)
    shift = st.selectbox("Shift type", system.world.shifts, index=1 if len(system.world.shifts) > 1 else 0)
    st.caption(SHIFT_HELP.get(shift, ""))
    strength = st.slider("Shift strength", 0.0, 1.0, 1.0, 0.05)
    margin = st.slider("Margin m", 0.0, 0.3, 0.05, 0.01)
    batch = st.select_slider("Batch size n", [5, 10, 20, 50, 100, 200, 500], value=200)
    alpha = st.select_slider("α", [0.001, 0.01, 0.05, 0.1], value=0.05)
    with st.expander("More"):
        days = st.slider("Days", 10, 90, 30)
        onset = st.slider("Shift starts after day", 0, days - 1, min(10, days - 1))
        schedule = st.radio("Schedule", ["ramp", "step"], horizontal=True)
        bonferroni = st.checkbox("Bonferroni-correct α over days")
        seed = st.number_input("Seed", 0, 10_000, 0)

cfg = MonitorConfig(
    shift=shift, strength=strength, margin=margin, alpha=alpha, batch_size=batch,
    days=days, onset_day=onset, schedule=schedule, bonferroni=bonferroni, seed=int(seed),
)
df = simulate(system, cfg)
s = summarize(df)

st.title("Suitability Filter: production monitor")
st.caption(
    "Each day an unlabelled user batch arrives. The filter tests H₀: user accuracy ≤ test accuracy − m "
    "with a one-sided Welch t-test on estimated correctness. Rejecting H₀ → SUITABLE; otherwise INCONCLUSIVE."
)

c = st.columns(5)
c[0].metric("Test accuracy", f"{system.test_acc:.3f}")
c[1].metric("SUITABLE days", f"{s['days_suitable']}/{len(df)}")
c[2].metric("Truly harmful days", s["days_harmful"])
c[3].metric("False SUITABLE", s["sf_false_suitable"], help="Filter said SUITABLE on a truly harmful day")
c[4].metric("KS alarms on safe days", s["ks_alarms_on_safe_days"], help="Drift detector fired although accuracy was fine")

left, right = st.columns([3, 2]) if world_name == "toy2d" else (st.container(), None)
with left:
    st.subheader("Monitoring timeline")
    st.pyplot(timeline_figure(df, system.test_acc, margin), clear_figure=True)
if right is not None:
    with right:
        day_view = st.slider("Data view: day", 1, days, days)
        X, y = system.world.sample_user(400, shift, cfg.strength_on(day_view), np.random.default_rng(day_view))
        st.subheader("Train vs. user data")
        st.pyplot(toy_scatter_figure(system, X, y, title=f"day {day_view}"), clear_figure=True)

with st.expander("Daily log"):
    st.dataframe(
        df.style.apply(
            lambda r: ["background-color: rgba(214,39,40,.15)" if r.false_suitable else "" for _ in r], axis=1
        ),
        width="stretch",
    )

st.divider()
name = st.text_input("MLflow run name", value=f"dashboard-{world_name}-{shift}")
if st.button("Log this run to MLflow", type="primary"):
    tracking.setup()
    import mlflow

    with mlflow.start_run(run_name=name) as run:
        mlflow.set_tag("stage", "dashboard")
        tracking.log_monitoring(system, cfg, df, scenario=name)
    st.success(f"Logged run {run.info.run_id}. Open it with `uv run mlflow ui --backend-store-uri {mlflow.get_tracking_uri()}`")
