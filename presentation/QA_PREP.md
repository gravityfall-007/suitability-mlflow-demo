# Q&A preparation: Suitability Filter

Likely questions from the lecturer and the audience after the talk, with short answers. The
assignment names three kinds of questions: **predict, then run** (a parameter is changed in the
live tool), **details** (any slide, equation, figure or line of code) and **decisions** (why this
paper, experiment and baseline, and the critical assessment). Numbers for my experiment come from
the default sweep (seed 0, n = 200, m = 0.05, α = 0.05, 30 days, shift from day 11). Numbers for the
paper come from the ICML 2025 paper itself.

Answering tip: say the prediction first, then the reason in one sentence, then run it.

---

## 1. Predict, then run (live dashboard)

**Q: What happens if I raise the shift strength of the harmful shift?** It turns INCONCLUSIVE
earlier and stays there. The estimated accuracy falls below test accuracy − m sooner. In the default
run the filter flips on day 16, one day before the first truly harmful day (17), and catches all 14
harmful days.

**Q: What if I switch the schedule from ramp to step?** The full shift arrives at once on day 11, so
the filter is INCONCLUSIVE from day 11 on. My test suite checks exactly this for the harmful shift.

**Q: What if I raise the margin m to 0.15?** More SUITABLE days, because a bigger drop is tolerated.
With the harmful shift it is SUITABLE on 29 of 30 days: the final drop to 0.81 is inside the
tolerance, and by the m = 0.15 definition no day is harmful at all. The KS and confidence alarms do
not change, because they do not use m.

**Q: What if I set m = 0, as in the paper’s main results?** Mostly INCONCLUSIVE, even with no shift:
only 4 of 30 clean days are SUITABLE. With m = 0 you must show the customer accuracy is not lower at
all, and noise alone makes that hard to prove.

**Q: What if I make the batch tiny, n = 5, with no shift?** More INCONCLUSIVE, because there is less
evidence. I got 10 of 30 INCONCLUSIVE days. That is fewer than I predicted: the guessed correctness
scores vary little, so even 5 samples can be enough.

**Q: And with a large batch, n = 500?** More power: clean days stay SUITABLE and a real drop is
detected at least as early. The confidence alarm and the KS test also become more sensitive. KS in
particular flags even tiny, harmless differences with large batches. (Not in the precomputed sweep:
say it is a prediction, then run it.)

**Q: What if I lower α from 0.05 to 0.001?** Fewer SUITABLE decisions and fewer wrong SUITABLE
decisions: stronger evidence is needed to reject H0. In my code the KS test uses the same α, so it
also raises fewer alarms. The confidence alarm does not depend on α.

**Q: What does the Bonferroni checkbox do?** It divides α by the number of days (α / 30 by default),
to control false SUITABLE decisions over the whole monitoring period. In the 60-day scenario where
accuracy sits just below the line, wrong SUITABLE days fell from 11 to 1, but the filter was then
INCONCLUSIVE on 59 of 60 days.

**Q: Switch to the harmless (benign) shift. What do you expect?** SUITABLE every day, KS alarms. The
data move along the flat part of the boundary, so accuracy stays at about 0.96. Default run: 30 of 30
SUITABLE, 20 KS alarms, all false.

**Q: Switch to extrapolation. What happens?** The filter wrongly stays SUITABLE. The data move to
x1 > 3, where the true boundary curves up but the model keeps its flat boundary and is confidently
wrong. True accuracy falls to 0.49 while the estimate stays at 0.95: 9 harmful days called SUITABLE.
The confidence alarm is fooled too; KS notices that the inputs changed.

**Q: And with extrapolation at half strength?** The blobs only move to x1 ≈ 2.75, where the true
boundary is still almost flat, so I expect little or no harm and SUITABLE decisions that are correct.
(A prediction: run it to check.)

**Q: Label shift?** SUITABLE every day, KS raises 19 false alarms. The class mix moves from 50/50 to
95/5, but my two classes are symmetric, so accuracy does not change. The filter is right, but for the
wrong reason: the paper does not claim to handle label shift.

**Q: Concept shift?** Missed: 16 harmful days called SUITABLE. Labels change for x1 > 0, but the
inputs and the model’s outputs do not, so neither the filter nor KS (1 alarm) can see it. True
accuracy 0.73, estimate 0.96.

**Q: Digits with rotation?** The harm is caught, but the estimate is far too optimistic: about 0.78
estimated vs 0.24 true. The drop is so big that even the inflated estimate falls below the line.
Pixel noise is similar: 0.79 estimated vs 0.44 true.

---

## 2. Details: the method and its equations

**Q: In one sentence, what does the filter do?** It estimates the model’s accuracy on unlabelled
customer data from the model’s own confidence signals and tests whether that accuracy is at most m
below the test accuracy.

**Q: Explain Definition 3.1.** Acc(M, D_u) ≥ Acc(M, D_test) − m: the model is suitable for the
customer’s data if its accuracy there is at most m lower than on our test set. The left side needs
the customer’s labels, which we do not have.

**Q: What is p_c(x)?** The estimated probability that the model is right on sample x:
p_c(x) = σ(wᵀ s(x; M) + b), a logistic regression on the signal vector s(x; M), trained with binary
cross-entropy against “was the model correct”.

**Q: What are the signals?** Label-free values from the model’s output: maximum softmax probability,
entropy, the gap between the top two logits or probabilities, logit statistics, the loss with respect
to the predicted class, and the energy (−logsumexp of the logits). The paper uses 12; its ANOVA ranks
logit max, energy, margin loss and logit difference of the top two highest (Table 7).

**Q: Why does averaging p_c estimate accuracy?** If p_c is calibrated, then among samples with
p_c = 0.8, 80 % are classified correctly. The average of calibrated probabilities is then the
expected fraction correct, which is the accuracy.

**Q: Why is the null hypothesis “the model got worse”?** It is a non-inferiority test, as used in
clinical trials. The burden of proof is on suitability: SUITABLE only with enough evidence, and the
error we control at α is wrongly calling a bad model SUITABLE. A drift test does the opposite: its
null is “no change”, so failing to reject looks like safety even with very little data.

**Q: Why INCONCLUSIVE and not UNSUITABLE?** Failing to reject H0 does not prove H0. It can mean
the model is worse, or that there is too little data to tell.

**Q: Why Welch’s t-test and not Student’s?** The test set and the customer batch differ in size
(2,000 vs 200 in my experiment) and possibly in variance. Welch does not assume equal variances. Its
degrees of freedom come from the Welch–Satterthwaite formula (paper Eq. 14).

**Q: Why is your t different from the paper’s Eq. 13?** The paper writes
t = (mean_test − mean_u) / SE with mean_u already including + m. I flip the sign so that a large t
means SUITABLE. It is the same one-sided test.

**Q: What does Theorem 4.2 assume, and does it hold?** Independent, normally distributed samples.
The p_c values are not normal (they lie between 0 and 1), but the test is about means, and by the central
limit theorem the means are close to normal for batches of a few hundred. For tiny batches the
assumption is weak.

**Q: What is δ-calibration?** The average calibration error of p_c over the distribution of its
values. If C is δ-calibrated, the expected p_c differs from the true accuracy by δ (Lemma 4.3). Corollary 4.4:
testing with m′ = m + δ_source − δ_target keeps wrong SUITABLE decisions at rate ≤ α.

**Q: What does Remark 4.5 say?** If δ_source and δ_target are unknown, or not much smaller than 1,
the margin cannot be corrected, so there is no guarantee on false positives. My extrapolation and
concept-shift scenarios show this happening.

**Q: Explain the margin correction (Eq. 11–12).** Label a few customer samples and measure
Δ_u = mean(p_c − correct) there, and Δ_test on the test set. Then use m′ = m + Δ_test − Δ_u. If the
guesses are optimistic on the customer’s data (large Δ_u), m′ shrinks and the test becomes stricter.

**Q: Did the paper use the margin correction in its experiments?** No. They set m′ = m. Appendix
A.4.1 calibrates C on all of D_u, which they call “mainly a theoretical experiment”.

**Q: Why must D_sf be separate from D_train and D_test?** On D_train the model is overconfident, so
C would learn the wrong relation between signals and correctness. If C were trained on D_test, its
estimate on D_test would be optimistic, which biases the comparison.

**Q: Why logistic regression and not a bigger model?** The paper tried gradient boosting and small
neural networks; they were not better (Table 8: 77.2 % vs 77.1 % vs 75.7 % correctness accuracy on
FMoW). A simple, well-calibrated C matters more than a flexible one.

**Q: Does one signal suffice?** Almost. In Table 5, energy alone reaches 80.6 % decision accuracy vs
81.8 % for all signals on FMoW ID data. That is also an argument that a simple baseline was missing.

**Q: What is FPR in Table 1?** The fraction of truly unsuitable cases that the filter called
SUITABLE, at α = 0.05. It stays between 0.000 and 0.031.

**Q: Read Figure 4 for me.** The x-axis is customer accuracy minus test accuracy, the y-axis how
often the filter said SUITABLE. For drops larger than 3 % it is never SUITABLE (8.4k experiments).
Just below 0 there are a few wrong SUITABLE decisions (red). Above 0 the SUITABLE rate rises and
reaches 100 % above 6 %. Ideally it would be a step at 0; it is smoother because the estimate is
noisy.

**Q: What is the difference between ID and OOD folds?** ID (in-distribution) folds come from the
same distribution as the training data, e.g. the same years and regions for FMoW. OOD folds are
shifted, e.g. later years or new lab batches. Both are used as customer data.

**Q: How did the paper get to 29k experiments?** Each fold plays the customer’s data. The rest of the
ID data is cut into 15 parts, and every ordered pair gives a D_test and a D_sf, e.g. 16 × 15 × 14
experiments for the FMoW ID folds. Summed over datasets and fold types, about 29k.

---

## 3. Details: my code

**Q: Show me the test in your code.** `filter.py`, `welch_noninferiority`:
`stats.ttest_ind(user_scores, test_scores - margin, equal_var=False, alternative="greater")`.
Shifting the test scores down by m and asking whether the user mean is greater is exactly
H1: μ_u > μ_test − m. SUITABLE if p < α.

**Q: Your slides say p ≤ α, your code says p < α. Which is it?** The code uses a strict p < α. With a
continuous p-value the two differ only on a set of probability zero, so it does not change any
decision.

**Q: Are your 12 signals the paper’s 12?** Not exactly. Ten match (max confidence, its spread,
entropy, top-2 ratio, logit mean, max, spread and top-2 difference, loss on the predicted class,
energy). I added the top-2 probability difference and the Gini impurity instead of the paper’s
top-k confidence sum and margin loss. The toy world has only two classes, where a top-10 % sum is
meaningless.

**Q: Your model is binary. How do you get logits?** From `predict_proba`: for two classes I use the pair
(0, log-odds), which gives exactly the model’s probabilities through a softmax and keeps the logit
signals informative (`signals.py`, `classifier_logits`).

**Q: Why the StandardScaler before the logistic regression?** The signals live on very different
scales (probabilities vs logits vs energy). Scaling makes the default L2 regularisation treat them
fairly and helps the optimiser converge.

**Q: How do you know the true accuracy?** My toy world has a known label rule P(y | x). Each day I
draw 5,000 fresh labelled samples from that day’s shifted distribution and measure the model’s
accuracy on them. The filter never sees these labels.

**Q: How is a day counted as harmful?** If that true accuracy is below the true test accuracy minus
m. The filter’s own line is the estimated test accuracy minus m, so the two lines can differ slightly.

**Q: How does the confidence baseline work?** It alarms when the mean maximum softmax probability of
the batch drops more than 0.05 below its mean on the test set. It ignores α and m.

**Q: How does the KS baseline work?** One two-sample Kolmogorov–Smirnov test per input feature
between the test inputs and the batch, Bonferroni-corrected over features. It alarms if the
corrected p-value is below α. It answers “did the inputs change?”, not “did the model get worse?”.

**Q: Why is the estimate 1–2 points above the true accuracy even without a shift?** Partly sampling
noise of a 200-sample batch, partly a small calibration error of C. On clean days the mean absolute
error is about 0.01. In the 60-day scenario that optimism is one reason 11 bad days slipped through.

**Q: What exactly does MLflow store?** Parameters (world, seed, model, the whole monitoring config),
one metric step per day (true and estimated accuracy, p-value, decisions, alarms), summary metrics,
plots and the timeline table. The classifier and the gate are logged as models; the gate is
registered with alias `@champion`, and `gate_check.py` loads it the way a deployment pipeline would.

**Q: How many seeds did you use?** One (seed 0) for the reported numbers. The scripts take `--seed`
to check the variance; I would report several seeds in a fuller study.

---

## 4. Decisions

**Q: Why did you choose this paper?** It is a real MLOps question (should this model serve this
customer?), the idea is simple enough to teach in 15 minutes, it is an ICML 2025 main-track paper,
and it can be rebuilt and shown on a laptop.

**Q: Why a toy 2-D world and not a real dataset?** Three reasons: I know the true accuracy every
day, so every decision can be checked; you can see the shift and the boundaries; and I can build
specific failure cases, like the bending boundary for extrapolation. The digits world adds a small
real-image check.

**Q: Why these two baselines?** The paper has none. The confidence threshold is the simplest
label-free accuracy proxy. The KS test is the standard drift detector from the MLOps lecture. Together
they separate “the model got worse” from “the data changed”.

**Q: Which result convinces you most?** The benign shift: 20 false KS alarms vs 30 correct SUITABLE
decisions. It shows the core claim, testing harm instead of change.

**Q: Did your experiment contradict the paper?** No. It confirms the main idea, qualifies two things
(m = 0 is very conservative; daily monitoring needs a multiple-testing correction), and shows the
limit the paper itself admits in Remark 4.5.

**Q: What is the paper’s weakest assumption?** That the correctness estimator stays calibrated on the
customer’s data. It breaks when the model is confidently wrong: data far from training, concept
shift, heavy corruption.

**Q: Which experiment is the paper missing?** A comparison with a simple baseline, such as a
confidence threshold or ATC (Garg et al., 2022), which the paper cites. Also: the margin correction
tested end to end with a small labelled sample, more than 3 seeds, and a controlled sweep of shift
severity to find where calibration breaks.

**Q: Would you use it in practice?** Yes, as a cheap gate for classifiers with batch traffic and
covariate shift, if I can label a few customer samples now and then to check the estimator. Not as
the only safeguard where single errors are dangerous, or when labels themselves change. In practice
next to a drift detector: drift + SUITABLE → keep serving; INCONCLUSIVE → label a sample and check.

**Q: What would you do next with more time?** Implement the Eq. 12 margin correction with a small
labelled sample; add ATC as a baseline; run several seeds; try Benjamini–Hochberg or a sequential
test for daily monitoring; and test on one WILDS dataset.

---

## 5. Broader and tricky questions

**Q: How is this different from drift detection?** A drift detector tests whether the input
distribution changed. The filter tests whether the model’s accuracy dropped by more than m. Many
changes are harmless, and some harmful changes (concept shift) leave the inputs unchanged.

**Q: How is it different from unsupervised accuracy estimation such as ATC?** ATC gives a number, an
estimated accuracy. The filter turns such an estimate into a decision with a controlled
false-positive rate, using the variance of the per-sample estimates and a margin.

**Q: Can a user cheat the filter?** Yes. The paper assumes non-adversarial users who send
representative data. A user who sends only easy samples gets SUITABLE. The paper lists this as a
limitation.

**Q: Does it work for regression or LLMs?** Not as published: the signals are for classifiers, and
the evaluated metric is accuracy. The framework is general, but other tasks need their own signals
and metric.

**Q: What about fairness across groups?** The paper suggests an equivalence test instead of
non-inferiority (Appendix A.3.1), to check that accuracy differences between groups stay within a
margin. It is not evaluated.

**Q: Why not just label a small sample of customer data and measure accuracy directly?** If you can,
you should, and the paper’s margin correction does exactly that. The filter helps when labels are
too expensive, unobservable or late, and it uses every unlabelled sample, so its estimate has much
lower variance than a handful of labels.

**Q: What is the KS drift test in one sentence?** For each input feature it compares the empirical
cumulative distribution of the reference data and the new batch; the largest gap D gives a p-value
for “same distribution”. It detects change, not harm.
