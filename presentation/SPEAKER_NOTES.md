# Speaker notes: Suitability Filter

Seminar talk, Applied Deep Learning (course topic: MLOps). Paper: Pouget, Yaghini, Rabanser,
Papernot, *Suitability Filter: A Statistical Framework for Classifier Evaluation in Real-World
Deployment Settings*, ICML 2025.

17 slides, about 14½ minutes in total, including the live demo and the takeaway. The times next to each slide are targets;
the transcript is written to be spoken at a relaxed pace (about 130 words per minute). Text in
[square brackets] is a stage direction, not something to say.

| Part | Slides | Time |
|---|---|---|
| Problem and idea | 1–7 | 5:30 |
| Paper results | 8 | 0:50 |
| My experiment and live demo | 9–13 | 5:05 |
| Critical assessment | 14–16 | 2:20 |
| Takeaway and quiz | 17 | 0:45 |

---

## 1. Is my model still good on your data? (cover) · 0:20

Hi everyone. Imagine you trained a classifier, it scored 96 percent on your test set, and now a
customer wants to use it on their own data. Is it still good there? That is the question of
today’s paper: the Suitability Filter, from ICML 2025. The coloured squares at the bottom come from
my own experiment: thirty days of a model in production. Green means “safe to use”, amber means “I
can’t confirm it is safe”. By the end you will know why it turned amber exactly when it did.

## 2. We can grade the model on our data, not on theirs · 0:50

Here is the problem. On our own test set we have labels, so we can measure accuracy: 96 percent.
On the customer’s data we have no labels, so accuracy is a question mark. And often we cannot just
get labels. Labelling can be too expensive. The true outcome may never be observed, for example what
would have happened with a different treatment in healthcare. Or it only shows up years later, like
whether someone reoffends. So we need to decide whether the model is good enough on data we cannot
grade.

## 3. Why I picked it · 0:30

Why this paper? First, it is a real MLOps problem: every team that deploys a model has to decide
whether it should serve a new customer. Second, the idea is simple, a logistic regression and a
t-test, so I can explain it in fifteen minutes. Third, it is small enough to rebuild myself: my whole
demo runs in about ten seconds on a laptop.

## 4. Ask a different question · 0:50

The key idea is to ask a different question. In the MLOps lecture we saw drift detectors, like the
KS test. They ask: did the data change? The trouble is that data change all the time, and often it
does not matter. The suitability filter asks: did my model get worse? It only raises a flag when
accuracy has probably dropped by more than an amount m that you are willing to accept. In one
sentence: estimate the accuracy without labels, then test whether it dropped by more than m.

## 5. Three steps, no customer labels · 1:10

It works in three steps. Step one: for every single sample, guess whether the model is right. We use
signals that need no labels, like the model’s highest probability, the entropy of its output, or the
gap between the top two classes. A small logistic regression learns to turn these signals into a
probability of being correct. It is trained once, on some spare labelled data from our side.

Step two: average those guesses. The average guess is an estimate of accuracy. We do that on our
test set and on the customer’s batch.

Step three: compare the two averages with a one-sided t-test. If the customer’s accuracy is clearly
at least the test accuracy minus m, we say SUITABLE. Otherwise we say INCONCLUSIVE. Notice that we
never need a single label from the customer.

## 6. Where is the line? (worked example) · 1:00

Let’s make it concrete. Test accuracy is 0.96 and we accept a drop of m = 0.05, so the line is at
0.91. Batch A: the estimate is 0.95 from 200 samples, clearly above the line, so SUITABLE. Batch B:
the estimate is 0.92, just above the line, but from only 10 samples. That is too little evidence, so
INCONCLUSIVE. Batch C: the estimate is 0.85, below the line: INCONCLUSIVE.

The important part: the test starts from the assumption that the model got worse, and it needs
evidence to say SUITABLE. That is why INCONCLUSIVE means “I can’t prove it is safe”, not “it is
broken”. These three batches are an illustration to explain the idea, not real runs.

## 7. The guesses must be honest (the catch) · 0:50

There is a catch. Everything depends on the guesses being honest. If the model is confidently
wrong, all its signals say “easy sample”, the guessed accuracy stays high, and the filter can say
SUITABLE when it should not.

The paper is open about this. Its guarantee, that wrong SUITABLE decisions happen at most at the
rate alpha, only holds if the guesses are calibrated on the customer’s data. Without that, Remark 4.5
says there is no guarantee at all. Their fix: label a few customer samples now and then, measure how
wrong the guesses are, and widen the margin by that amount.

## 8. Strong numbers, but nothing to compare with · 0:50

What does the paper report? About 29 thousand experiments on three real datasets from the WILDS
benchmark: satellite images, cell microscopy images and online comments. In the main setting, with
m = 0 and alpha = 0.05, at most about 3 percent of unsuitable batches were wrongly called SUITABLE.
On the satellite data, every batch whose accuracy dropped by more than 3 percent was caught.

But look at the bottom line: they compare against nothing. They write that there are no existing
baselines. So in my experiment I added two simple ones.

## 9. 30 days of a model in production · 0:45

My experiment simulates thirty days of a model in production. Every day, 200 new customer samples
arrive, and from day 11 the data start to shift. Because I generate the data myself, I know the true
accuracy every day; the filter does not. I compare it with two simple alarms: one fires when the
model’s average confidence drops, the other is the KS drift test on the inputs. Everything is logged
in MLflow. I use toy 2-D data, so we can actually see the shift, plus handwritten digits. This is my
own code, not the authors’.

## 10. Harmful shift: caught in time · 0:45

First result: a shift that really hurts. How to read the plot: blue is the true accuracy, which a
real operator would not see. Orange dotted is the filter’s estimate. The dashed line is test accuracy
minus m. Below, each square is one day’s decision. The filter switches to INCONCLUSIVE on day 16, one
day before the accuracy really crosses the line, and it catches all 14 harmful days. To be fair, the
simple confidence alarm caught them too, so this case alone does not prove much.

## 11. Harmless shift: no false alarm · 0:45

This is the result I find most convincing. Here the data move a lot, but along the decision
boundary, so the model stays right. On the left you can see that the customer data are far away from
the training data. Accuracy stays at about 0.96. The KS drift test sees that the inputs changed and
raises an alarm on 20 days: all false alarms. The suitability filter correctly says SUITABLE on all
30 days. That is the paper’s idea made visible: test for harm, not for change.

## 12. Fooled: a confidently wrong model · 0:50

And here is where it fails, on purpose. The data move into a region where the model never saw
training data, and where the true boundary curves away. The model keeps its flat boundary and is
confidently wrong. True accuracy falls to 0.49, but the estimate stays at 0.95, because every signal
still says “easy”. The filter says SUITABLE on 9 harmful days, and the confidence alarm is fooled
too. This is the catch from slide 7, the paper’s Remark 4.5, happening in practice.

## 13. Predict, then run (live demo) · 2:00

Now let’s try it live. [Switch to the Streamlit dashboard: `uv run streamlit run app.py`.] Before I
press run, think about what will happen.

First, I increase the shift strength. The timeline should turn amber, because the estimate falls
below the line. [Run, point at the day it flips.]

Second, I make the batch tiny: five samples, no shift. We should see more INCONCLUSIVE days, because
there is too little evidence. [Run. In my sweep this gave 10 of 30 INCONCLUSIVE days.]

Third, the harmless shift. The filter should stay green while the KS markers fire. [Run.]

[Backup if the demo fails: the MLflow UI holds all precomputed runs, and slides 10–12 show the same
plots.]

## 14. What my experiment says about the paper · 0:45

So what does my experiment say about the paper? It confirms the main idea: harmful shifts are
caught, and harmless ones do not cause false alarms. It qualifies two things. With m = 0, the paper’s
main setting, even clean data are SUITABLE on only 4 of 30 days, because proving “not worse at all”
is very hard. And when I test every day for 60 days, 11 bad days slip through; a Bonferroni
correction cuts that to 1. Finally, it shows the limit: when the model is confidently wrong, the
filter is fooled.

## 15. What the paper doesn’t show · 0:50

What does the paper not show? First, no baselines. A simple confidence alarm, or ATC from Garg et
al., which the paper even cites, was never compared, and in my harmful-shift test the confidence
alarm did just as well. Second, the main results use m = 0, and the margin fix that the guarantee
needs is never tested with a few labelled customer samples. Third, only three random seeds, so the
uncertainty is large: one false-positive rate is 0.031 plus or minus 0.088.

The weakest assumption is that the guesses stay calibrated on the customer’s data. It breaks exactly
when data move to where the model never trained.

## 16. Would I use it? · 0:45

Would I use it? Yes, as a cheap gate before a classifier serves a customer: when batches have a few
hundred samples, when the shift is in the inputs, and when I can afford to label a few samples now
and then. No, when a single wrong prediction is dangerous, when the meaning of the labels changes, or
with tiny batches.

It connects two lectures: it extends drift detection from the MLOps lecture, and it depends on
calibration from the trustworthiness lecture. In practice I would run it next to a drift detector.
Drift plus SUITABLE: keep serving. INCONCLUSIVE: label a sample and check.

## 17. Ask “did my model get worse?” (takeaway and quiz) · 0:45

If you remember one thing: ask “did my model get worse?”, not “did the data change?”, and remember
that the answer is only as honest as the model’s confidence.

Quick quiz. A customer’s data shift along the decision boundary, and accuracy stays the same. What
do the filter and the KS test say? [Wait a few seconds, ask for a show of hands, then click to reveal.]
The answer is B: the filter says SUITABLE and the KS test raises an alarm, just like my scenario on
slide 11. Thank you, I am happy to take questions.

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
