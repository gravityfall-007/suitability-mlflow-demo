# Speaker notes: Suitability Filter

Seminar talk, Applied Deep Learning (course topic: MLOps). Paper: Pouget, Yaghini, Rabanser,
Papernot, *Suitability Filter: A Statistical Framework for Classifier Evaluation in Real-World
Deployment Settings*, ICML 2025.

18 slides, about 14 minutes 55 seconds in total, including the live demo and the
takeaway. The times next to each slide are targets; the transcript is written to be spoken at a
relaxed pace (about 130 words per minute). Text in [square brackets] is a stage direction, not
something to say. Slides 4, 5, 6, 7, 8, 9 show equations, figures and results from the paper
(Def. 3.1, Eq. 6–7 and 11–13, Figures 1, 2 and 4, Table 1); all other plots come from my own experiment.

| Part | Slides | Time |
|---|---|---|
| Problem, idea, method and equations | 1–7 | 5:35 |
| The paper’s setup and results | 8–9 | 1:45 |
| My experiment and live demo | 10–14 | 4:45 |
| Critical assessment | 15–17 | 2:05 |
| Takeaway and quiz | 18 | 0:45 |

---

## 1. Is my model still good on your data? · 0:20

Hi everyone. Imagine you trained a classifier, it scored 96 percent on your test set, and now a customer wants to use it on their own data. Is it still good there? That is the question of today’s paper: the Suitability Filter, from ICML 2025. The coloured squares at the bottom come from my own experiment: thirty days of a model in production. Green means “safe to use”, amber means “I can’t confirm it is safe”. By the end you will know why it turned amber exactly when it did.

## 2. We can grade the model on our data, not on theirs · 1:00

Here is the problem. On our own test set we have labels, so we can measure accuracy: 96 percent. On the customer’s data we have no labels, so accuracy is a question mark. And often we cannot just get labels. Labelling can be too expensive. The true outcome may never be observed, for example what would have happened with a different treatment in healthcare. Or it only shows up years later, like whether someone reoffends. So we need to decide whether the model is good enough on data we cannot grade. Why did I choose this paper? It is a real MLOps question that every deployment team faces, the idea is simple, a logistic regression and a t-test, and it is small enough that I could rebuild it myself on a laptop.

## 3. Ask a different question · 0:50

The key idea is to ask a different question. In the MLOps lecture we saw drift detectors, like the KS test. They ask: did the data change? The trouble is that data change all the time, and often it does not matter. The suitability filter asks: did my model get worse? It only raises a flag when accuracy has probably dropped by more than an amount m that you are willing to accept. In one sentence: estimate the accuracy without labels, then test whether it dropped by more than m.

## 4. Three steps, no customer labels · 0:55

This is the paper’s own overview, in three steps. Step one, the bottom box: for every sample, guess whether the model is right, using signals that need no labels, like the model’s top probability or the entropy of its output. A small logistic regression learns this once, on spare labelled data called D_sf. Step two, the middle curves: collect these guesses on our test data and on the customer’s data; the average guess estimates accuracy. Step three, on the right: a one-sided t-test checks whether the customer’s average is at least the test average minus m. If yes, SUITABLE; otherwise INCONCLUSIVE. We never need a label from the customer.

## 5. Two piles of guesses, one line · 0:45

Here is what the test compares, again the paper’s figure. Each curve shows the guessed chance of being right over one dataset; the dashed lines are the averages, so the estimated accuracies. Blue is our test data, green a customer batch that is fine, red one that is not. The orange band is the allowed drop m. The test assumes the model got worse until the data prove otherwise, so INCONCLUSIVE means “I can’t prove it is safe”, not “it is broken”. A small batch gives INCONCLUSIVE simply because there is too little evidence.

## 6. Five equations, one idea · 1:00

Now the same idea in five equations. One, the goal, from Definition 3.1: the model is suitable if its accuracy on the customer’s data is at least the test accuracy minus m. We can’t compute the left side, because it needs labels. Two, the estimator: p_c of x is a logistic regression, a weighted sum of the signals passed through a sigmoid. Three: averaging p_c over a dataset gives mu-hat, the estimated accuracy. Four, the hypotheses: the null hypothesis is the bad case, that the customer’s mean is more than m below the test mean. Five, Welch’s t statistic: the customer mean plus m minus the test mean, divided by the standard error. If the one-sided p-value is at most alpha, we reject H0 and say SUITABLE. Welch’s version allows the two datasets to have different sizes and variances.

## 7. The guesses must be honest · 0:45

There is a catch. Everything depends on the guesses being honest. If the model is confidently wrong, all its signals say “easy sample”, the guessed accuracy stays high, and the filter can say SUITABLE when it should not. The paper is open about this. Its guarantee, that wrong SUITABLE decisions happen at most at the rate alpha, only holds if the guesses are calibrated on the customer’s data. Without that, Remark 4.5 says there is no guarantee at all. Their fix, Equations 11 and 12: label a few customer samples, and measure delta, the average gap between the guess and whether the model was really right. Do the same on the test set. Then correct the margin: m-prime equals m plus delta-test minus delta-u. If the guesses are too optimistic on the customer’s data, delta-u is large and the margin gets stricter.

## 8. Three real datasets with natural shifts · 0:50

Before the results, the paper’s setup. They use three datasets from the WILDS benchmark, which collects real distribution shifts. FMoW: satellite images, 62 land-use classes, and the shift comes from different years and regions; the model is a DenseNet-121. RxRx1: microscope images of cells, 1,139 genetic treatments to recognise, and the shift comes from different lab batches; the model is a ResNet-50. CivilComments: online comments labelled toxic or not, split by which demographic group the comment mentions; the model is DistilBERT. How is one experiment built? One fold plays the customer’s data, for example one region in one time span. The rest of the in-distribution data is cut into 15 parts, and every pair of parts gives a test set and a D_sf. That adds up to about 29 thousand decisions, with three training seeds, m = 0 and alpha = 0.05. Because these datasets have labels, they can check each decision against the real accuracy.

## 9. SUITABLE only when accuracy really held up · 0:55

Now the results. The chart is the paper’s Figure 4, on the satellite data. On the x-axis: how much the customer’s accuracy differs from the test accuracy. On the y-axis: how often the filter said SUITABLE. On the left, where accuracy dropped by more than 3 percent, it almost never says SUITABLE: those are about 8 thousand experiments, all caught. Just below zero there are a few red bars: small drops that slipped through. On the right, the more the accuracy held up, the more often it says SUITABLE, up to 100 percent. The table is their Table 1: how often the decision was right, and the false-positive rate, so how often an unsuitable batch was called SUITABLE. That stays at or below about 3 percent everywhere. But look at the bottom line: they compare against nothing. They write that there are no existing baselines. So in my experiment I added two simple ones.

## 10. A toy world I can see, plus digits · 0:55

Now my own experiment, starting with the data. The main data is a 2-D toy world, so we can see what happens: two blobs of points, labels from a fixed rule, and a true boundary that bends on the right, where there is no training data. That will matter later. 4,000 points train the model, 2,000 are D_sf, 2,000 the test set. The second world is scikit-learn’s handwritten digits: 700 to train, 400 for D_sf, 350 to test, and the other 347 are the customer pool, shifted with pixel noise or rotation. Every simulated day, 200 customer samples arrive for 30 days, shifting from day 11. I know the true accuracy; the filter does not. I compare it with a low-confidence alarm and a KS drift test, all logged in MLflow.

## 11. Harmful shift: caught in time · 0:45

First result: a shift that really hurts. How to read the plot: blue is the true accuracy, which a real operator would not see. Orange dotted is the filter’s estimate. The dashed line is test accuracy minus m. Below, each square is one day’s decision. The filter switches to INCONCLUSIVE on day 16, one day before the accuracy really crosses the line, and it catches all 14 harmful days. To be fair, the simple confidence alarm caught them too, so this case alone does not prove much.

## 12. Harmless shift: no false alarm · 0:45

This is the result I find most convincing. Here the data move a lot, but along the decision boundary, so the model stays right. On the left you can see that the customer data are far away from the training data. Accuracy stays at about 0.96. The KS drift test sees that the inputs changed and raises an alarm on 20 days: all false alarms. The suitability filter correctly says SUITABLE on all 30 days. That is the paper’s idea made visible: test for harm, not for change.

## 13. Fooled: a confidently wrong model · 0:50

And here is where it fails, on purpose. The data move into a region where the model never saw training data, and where the true boundary curves away. The model keeps its flat boundary and is confidently wrong. True accuracy falls to 0.49, but the estimate stays at 0.95, because every signal still says “easy”. The filter says SUITABLE on 9 harmful days, and the confidence alarm is fooled too. This is the catch from slide 7, the paper’s Remark 4.5, happening in practice.

## 14. Predict, then run · 1:30 (live)

Now let’s try it live. [Switch to the Streamlit dashboard: uv run streamlit run app.py.] Before I press run, think about what will happen. First, I increase the shift strength. The timeline should turn amber, because the estimate falls below the line. [Run, point at the day it flips.] Second, I make the batch tiny: five samples, no shift. We should see more INCONCLUSIVE days, because there is too little evidence. [Run. In my sweep this gave 10 of 30 INCONCLUSIVE days.] Third, the harmless shift. The filter should stay green while the KS markers fire. [Run.] [Backup if the demo fails: the MLflow UI holds all precomputed runs, and slides 11–13 show the same plots.]

## 15. What my experiment says about the paper · 0:40

So what does my experiment say about the paper? It confirms the main idea: harmful shifts are caught, and harmless ones do not cause false alarms. It qualifies two things. With m = 0, the paper’s main setting, even clean data are SUITABLE on only 4 of 30 days, because proving “not worse at all” is very hard. And when I test every day for 60 days, 11 bad days slip through; a Bonferroni correction cuts that to 1. Finally, it shows the limit: when the model is confidently wrong, the filter is fooled.

## 16. What the paper doesn’t show · 0:45

What does the paper not show? First, no baselines. A simple confidence alarm, or ATC from Garg et al., which the paper even cites, was never compared, and in my harmful-shift test the confidence alarm did just as well. Second, the main results use m = 0, and the margin fix that the guarantee needs is never tested with a few labelled customer samples. Third, only three random seeds, so the uncertainty is large: one false-positive rate is 0.031 plus or minus 0.088. The weakest assumption is that the guesses stay calibrated on the customer’s data. It breaks exactly when data move to where the model never trained.

## 17. Would I use it? · 0:40

Would I use it? Yes, as a cheap gate before a classifier serves a customer: when batches have a few hundred samples, when the shift is in the inputs, and when I can afford to label a few samples now and then. No, when a single wrong prediction is dangerous, when the meaning of the labels changes, or with tiny batches. It connects two lectures: it extends drift detection from the MLOps lecture, and it depends on calibration from the trustworthiness lecture. In practice I would run it next to a drift detector. Drift plus SUITABLE: keep serving. INCONCLUSIVE: label a sample and check.

## 18. Ask “did my model get worse?”, not “did the data change?” · 0:45

If you remember one thing: ask “did my model get worse?”, not “did the data change?”, and remember that the answer is only as honest as the model’s confidence. Quick quiz. A customer’s data shift along the decision boundary, and accuracy stays the same. What do the filter and the KS test say? [Wait a few seconds, ask for a show of hands, then click to reveal.] The answer is B: the filter says SUITABLE and the KS test raises an alarm, just like my scenario on slide 12. Thank you, I am happy to take questions.

---

## Q&A preparation

**Why a Welch t-test and not a normal t-test?** The test set and the customer batch can have very
different sizes and spreads. Welch’s version does not assume equal variances.

**What happens with m = 0?** You must show the customer accuracy is not lower *at all*. That almost
never succeeds, so you mostly get INCONCLUSIVE (my scenario 09: SUITABLE on 4 of 30 clean days).

**Why train the correctness estimator on separate data (D_sf)?** The test set is the reference in the
comparison. Training on it would make its estimate optimistic and bias the test.

**Why a logistic regression and not something bigger?** The paper tried gradient boosting and small
neural networks; they were not better (Table 8: 77.2 % vs 77.1 % vs 75.7 % correctness accuracy).

**Can it detect label shift?** Not in general: it only sees inputs and model outputs. In my toy world
label shift was not harmful, so the filter was right, but for the wrong reason.

**What if the batch is tiny?** Less evidence, so more INCONCLUSIVE. In my n = 5 run, 10 of 30 clean
days were INCONCLUSIVE, fewer than I predicted, because the guessed correctness scores vary little.

**How would you monitor every day?** Correct for multiple testing. Bonferroni (α / number of tests)
cut false SUITABLE days from 11 to 1 in my 60-day run. The paper suggests Benjamini–Hochberg or
sequential tests (O’Brien–Fleming, Pocock) in its appendix but does not run them.

**Why did the digits experiments still catch the harm, even though the estimate was far off?** The
drop was so large (true accuracy 0.24–0.44) that even an estimate of about 0.78 fell below the line.

**Why do the paper’s headline numbers use m = 0?** It is the strictest setting: SUITABLE only if the
customer accuracy is not lower at all. It makes the false-positive rate easy to read, but in practice
you would choose a positive margin.

**What are ID and OOD folds?** ID (in-distribution) folds come from the same distribution as the
training data, e.g. the same years for FMoW. OOD folds are shifted, e.g. later years or other lab
batches.

**Why does your t look different from the paper’s Eq. 13?** The paper writes t = (mean_test − mean_u) / SE with mean_u already including + m. I flip the sign so that a large t means SUITABLE. It is the same one-sided test; only the direction of the rejection region changes.

**What are the degrees of freedom of the Welch test?** The Welch–Satterthwaite approximation, computed from both sample variances and sizes (paper Eq. 14). SciPy does this when `equal_var=False`.

**Why does the margin correction subtract Δ_u?** Δ measures how optimistic the guesses are. If they are optimistic on the customer’s data (large Δ_u), m′ = m + Δ_test − Δ_u gets smaller, so the test becomes stricter and an inflated estimate cannot buy a SUITABLE.
