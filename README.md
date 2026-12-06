# Suitability Filter × MLflow

An independent re-implementation of the **Suitability Filter** used as an MLOps **deployment gate**:
before a classifier may serve a customer's data, test statistically that its accuracy on that
*unlabelled* data is not worse than on the test set by more than a margin *m*. Every training run,
daily decision and gate model is tracked in **MLflow**.

> **Paper:** Pouget, Yaghini, Rabanser, Papernot. *Suitability Filter: A Statistical Framework for
> Classifier Evaluation in Real-World Deployment Settings.* ICML 2025 (PMLR 267).
> [arXiv 2505.22356](https://arxiv.org/abs/2505.22356) · [authors' code](https://github.com/cleverhans-lab/suitability)

Built as the mini experiment for a paper lecture in the **Applied Deep Learning seminar** (course
topic: MLOps). It runs on a laptop CPU in about 10 seconds: no GPU and no downloads (a toy 2-D
world and scikit-learn digits).

![Benign shift: the filter stays SUITABLE while the KS drift test raises 20 false alarms](docs/figures/benign_timeline.png)

*Benign shift (scenario 05): the user data move along the decision boundary, so accuracy stays at
≈ 0.96. The filter says SUITABLE on all 30 days; a KS drift test on the inputs raises 20 false alarms.*

---

## Contents

- [Quick start](#quick-start)
- [What is precomputed](#what-is-precomputed)
- [The method](#the-method)
- [Baselines](#baselines)
- [How MLflow is used](#how-mlflow-is-used)
- [Live demo: predict, then run](#live-demo-predict-then-run)
- [Results](#results)
- [The toy world](#the-toy-world)
- [Project layout](#project-layout)
- [Slides](#slides)
- [Use of AI tools](#use-of-ai-tools)

## Quick start

Requires [uv](https://docs.astral.sh/uv/) (it installs Python 3.12 and all dependencies from `uv.lock`).

```bash
git clone https://github.com/gravityfall-007/suitability-mlflow-demo.git
cd suitability-mlflow-demo

uv sync --all-extras                                          # venv with mlflow, scikit-learn, streamlit
uv run python scripts/run_scenarios.py                        # train, register gates, run 13 scenarios (~10 s)
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db      # browse runs at http://127.0.0.1:5000
uv run streamlit run app.py                                   # interactive monitoring dashboard (live demo)
uv run python scripts/gate_check.py --shift covariate_harmful # load the registered gate and judge one batch
uv run --group dev pytest                                     # 8 sanity tests
```

Dependencies (see `pyproject.toml`): `mlflow`, `scikit-learn`, `scipy`, `numpy`, `pandas`,
`matplotlib`, `tabulate`; `streamlit` for the dashboard; `pytest` for the tests.

## What is precomputed

Nothing needs to be downloaded or trained in advance. The MLflow store (`mlflow.db`, `mlruns/`) is
**not** committed: `scripts/run_scenarios.py` recreates it, with all 13 scenarios, in about 10 seconds
(seed 0 by default; `--seed` changes it). The figures in `docs/figures/` are copies of the
`timeline.png` / `data_last_day.png` artifacts of that sweep.

## The method

`suitability/filter.py` holds the whole filter in about 50 lines.

| Step | Code | What happens |
|---|---|---|
| 1. Model | `monitor.build_system` | MLP classifier *M* trained on `D_train` |
| 2. Signals | `signals.compute_signals` | 12 label-free values per sample: max softmax, entropy, top-2 margin, energy, loss w.r.t. the predicted label, … |
| 3. Correctness estimator | `SuitabilityFilter.fit` | logistic regression *P(M correct \| signals)* on its own labelled holdout `D_sf` |
| 4. Estimate accuracy | `SuitabilityFilter.correctness` | mean predicted correctness on the test set and on the user batch |
| 5. Test | `welch_noninferiority` | one-sided Welch t-test, H₀: acc_user ≤ acc_test − m. Reject → **SUITABLE**, else **INCONCLUSIVE** |

The test is a single SciPy call:

```python
stats.ttest_ind(user_scores, test_scores - margin, equal_var=False, alternative="greater")
```

INCONCLUSIVE means “could not show the model is suitable”, not “unsuitable”: small batches or m = 0
give the same answer.

## Baselines

The paper reports no baselines, so two simple ones are included (`suitability/baselines.py`):

- **Mean-confidence threshold:** alarm when the mean max-softmax on a batch falls below a level.
- **KS drift detector:** per-feature two-sample Kolmogorov–Smirnov test on the *inputs*,
  Bonferroni-corrected. It answers “did the data change?”, not “did the model get worse?”.

## How MLflow is used

| MLflow feature | What is logged |
|---|---|
| Experiment `suitability-filter-demo` | everything below |
| Parent run `sweep-<time>` with nested child runs | one sweep = training runs + one run per scenario; `sweep_summary` table/markdown |
| Params | world, seed, model, split sizes, and the full `MonitorConfig` (shift, m, α, n, …) |
| **Step metrics** (step = day) | `true_acc`, `est_user_acc`, `threshold`, `p_value`, `suitable`, `harmful`, `false_suitable`, `ks_alarm`, `conf_alarm`, … so the MLflow chart view *is* the monitoring timeline |
| Summary metrics | `summary_days_suitable`, `summary_sf_false_suitable`, `summary_ks_alarms_on_safe_days`, … to compare scenarios in the runs table |
| Tags | `scenario`, `expectation` (the prediction written before the run), `final_decision`, `stage` |
| Artifacts | `timeline.png`, `data_last_day.png` (toy world), `timeline.json`, `estimator_coefficients.json` |
| Models | `classifier` (sklearn flavor) and **`suitability_gate`** (pyfunc: takes a feature DataFrame, returns the decision; `margin`/`alpha` are inference params) |
| **Model Registry** | `suitability-gate-toy2d` and `suitability-gate-digits` with alias `@champion`; `gate_check.py` loads `models:/suitability-gate-toy2d@champion` the way a deployment pipeline would |

Tip: in the MLflow UI, select the scenario runs → **Compare** → chart `true_acc` vs `est_user_acc` over steps.

## Live demo: predict, then run

The Streamlit dashboard (`app.py`) reruns 30 simulated days in a few seconds for any setting, and can
log the configuration to MLflow.

| Change | Expected result | Why |
|---|---|---|
| Increase shift strength | flips to INCONCLUSIVE | estimated accuracy drops below test accuracy − m |
| Increase margin m | more SUITABLE | a bigger drop is tolerated |
| Batch size n = 5 | more INCONCLUSIVE, even without shift | too little evidence to reject H₀ |
| Benign shift (along the boundary) | SUITABLE, KS alarms | the filter tests harm, not change |
| Extrapolation | wrongly SUITABLE | the correctness estimator stays confident off-distribution |

## Results

Default sweep: seed 0, n = 200 per day, m = 0.05, α = 0.05, 30 days, shift ramps in from day 11.

| # | Scenario | Prediction | Observed |
|---|---|---|---|
| 01 | no shift | SUITABLE | 30/30 SUITABLE |
| 02 | harmful covariate shift | flips to INCONCLUSIVE | INCONCLUSIVE from day 16, one day before the first harmful day; all 14 harmful days caught |
| 03 | same, m = 0.15 | more SUITABLE | 29/30 SUITABLE (a drop to 0.81 is within tolerance) |
| 04 | no shift, n = 5 | INCONCLUSIVE | 10/30 INCONCLUSIVE: real but weaker than expected, because correctness scores have low variance |
| 05 | benign shift (along boundary) | SUITABLE, KS alarms | 30/30 SUITABLE, **KS: 20 false alarms** |
| 06 | label shift | missed | 30/30 SUITABLE; label shift is *not* harmful in this symmetric world; KS raises 19 false alarms |
| 07 | extrapolation (calibration failure) | wrongly SUITABLE | true acc 0.49, estimated 0.95 → **9 false SUITABLE days** (paper, Remark 4.5) |
| 08 | concept shift (P(y\|x) changes) | missed | true acc 0.73, estimated 0.96 → 16 false SUITABLE days; KS is blind too |
| 09 | no shift, m = 0 (paper's headline setting) | – | only 4/30 SUITABLE: with m = 0, “no worse” can rarely be shown |
| 10 | accuracy just below test − m, 60 daily tests | false SUITABLE from repeated testing | 11 false SUITABLE days (partly because the estimator is ~2 points optimistic) |
| 11 | same + Bonferroni α/60 | – | 1 false SUITABLE day |
| 12 | digits + pixel noise | – | harm caught (0 false SUITABLE), but estimated acc 0.79 vs true 0.44 |
| 13 | digits + rotation | – | harm caught, estimated 0.78 vs true 0.24: the estimator is overconfident under shift |

Numbers come from one seed; rerun with `--seed` to check the variance.

| Harmful shift (02) | Extrapolation (07) |
|---|---|
| ![Harmful shift timeline](docs/figures/harmful_timeline.png) | ![Extrapolation timeline](docs/figures/extrap_timeline.png) |
| Caught one day before accuracy crosses test − m. | Confidently wrong: the estimate stays at 0.95 while true accuracy falls to 0.49. |

**Takeaways.** The experiment confirms the paper's core idea (it tests harm, not change). It
qualifies the headline setting (m = 0 is very conservative) and the snapshot-only evaluation (daily
monitoring needs a multiple-testing correction). It also shows the failure the authors warn about:
when the correctness estimator is not calibrated on the user data, the filter can say SUITABLE
silently.

## The toy world

`suitability/data.py`: two Gaussian blobs at (0, ±2). Labels follow a fixed
P(y = 1 | x) = σ(2.5 · (x₂ − b(x₁))), where the true boundary b is flat for x₁ ≤ 3 and curves up
beyond it, a region with almost no training data.

![Extrapolation, day 30: the user batch sits where the true boundary curves up](docs/figures/extrap_scatter.png)

Because P(y | x) is fixed, every shift except `concept` is a pure covariate shift, and the true
accuracy on each day's population is known exactly (`true_acc`, computed from 5,000 fresh samples
that the filter never sees). A day counts as **harmful** when `true_acc < test_acc − m`.

## Project layout

```
suitability/
  signals.py     12 label-free signals from logits
  filter.py      SuitabilityFilter + one-sided Welch non-inferiority test
  baselines.py   confidence threshold, KS drift detector
  data.py        ToyWorld (6 shift types), DigitsWorld (noise, rotation)
  monitor.py     30-day simulation, ground truth, summary
  plots.py       timeline and data-view figures
  tracking.py    MLflow logging, pyfunc SuitabilityGate, registry alias
scripts/
  run_scenarios.py   the full "predict, then run" sweep → MLflow
  gate_check.py      load the registered gate and judge one user batch
app.py               Streamlit dashboard (can log any configuration to MLflow)
tests/               sanity tests, including the documented failure modes
presentation/        slide sources (HTML/CSS) and speaker notes (Markdown + PDF)
docs/
  figures/           plots from the experiment, used in this README
  AI_Acknowledgement.pdf
```

## Slides

The seminar talk has 18 slides and takes about 15 minutes, including a short live demo. It is
written for students who know the course lectures but not the paper: one idea per slide, each
equation shown next to a plain-language reading. It covers the main equations (suitability
definition, correctness estimator, accuracy estimate, hypotheses, Welch statistic, margin
correction), the paper's experimental setup (WILDS datasets, models, how the ~29k experiments are
formed) and the data and splits of this experiment. Figures 1, 2 and 4 and Table 1 of the paper are
reproduced with a citation on the slide; all other plots come from this experiment.

| File | What it is |
|---|---|
| [`presentation/SPEAKER_NOTES.md`](presentation/SPEAKER_NOTES.md) | Full spoken transcript for each slide, with target times and Q&A preparation |
| [`presentation/Speaker_Notes.pdf`](presentation/Speaker_Notes.pdf) | The same transcript as a printable PDF |
| [`presentation/QA_PREP.md`](presentation/QA_PREP.md) · [`QA_Prep.pdf`](presentation/QA_Prep.pdf) | 63 likely questions from the lecturer and audience, with answers: predict-then-run, method and equation details, code details, decisions, broader questions |
| `presentation/project/` | Slide sources: one HTML file per slide plus `deck.css`; each slide's `<aside>` holds its transcript for presenter view |

## Use of AI tools

AI tools (Claude Code by Anthropic) were used in this project. See
[`docs/AI_Acknowledgement.pdf`](docs/AI_Acknowledgement.pdf) for what they were used for and how the
results were checked.

## Notes

- The gate is stored with CloudPickle (MLflow prints a warning about it). Load gates only from a
  registry you trust.
- This is an independent re-implementation for teaching, not the authors' code.
