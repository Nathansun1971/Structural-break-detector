# ADIA Structural Break Project Study Guide

Nathan, this is the document for learning the project from the ground up.

The goal is not to sound fancy. The goal is that tomorrow, when we keep upgrading the model, you can understand what each part is doing, why we built it, and how to explain it in an interview.

Current best local validation score as of this guide:

```text
Original submitted model:              0.543043 TS-AUC
Monotone-only upgrade:                 0.554911 TS-AUC
Distribution feature blend:            0.563337 TS-AUC
Distribution + dependence/variance:    0.573744 TS-AUC
Tuned top-2 blend:                     0.574185 TS-AUC
```

Important warning:

```text
Local validation score is not the same thing as public leaderboard score.
```

It is our best local estimate. It helps us choose experiments. It does not guarantee the cloud score.

---

## 1. The Big Picture

### What the competition asks

We are given many time series.

A time series is just a sequence of numbers over time:

```text
time 1:  0.2
time 2: -0.1
time 3:  0.4
time 4:  2.1
time 5:  2.3
```

Each series has two parts:

```text
historical segment
online segment
```

The historical segment is known to be break-free. That means it is our clean reference period.

The online segment arrives one point at a time. After each new online point, we must output a score:

```text
How confident are we that a permanent structural break has already happened?
```

The score must be between 0 and 1.

```text
0.00 = I think no break has happened
0.50 = I am unsure
1.00 = I am very confident a break has happened
```

### What a structural break means

A structural break means the data-generating behavior changed.

It does not have to mean the average changed. The competition says breaks can be:

```text
mean breaks
variance breaks
distribution-shape breaks
dependence-structure breaks
```

### Mean break

Before:

```text
-0.2, 0.1, -0.1, 0.2, 0.0
```

After:

```text
1.2, 0.9, 1.1, 1.3, 1.0
```

The average moved upward.

### Variance break

Before:

```text
-0.5, 0.2, -0.1, 0.4, -0.3
```

After:

```text
-3.0, 2.8, -2.5, 3.4, -3.2
```

The average may still be near 0, but the data became much more wild.

### Distribution-shape break

Before:

```text
Most values are small and normal-looking.
```

After:

```text
More extreme values, more skew, weird tails, or changed quantiles.
```

The mean and variance might not fully reveal this.

### Dependence-structure break

Before:

```text
0.1, -0.7, 0.3, -0.2, 0.9
```

Random bouncing.

After:

```text
0.1, 0.2, 0.4, 0.5, 0.7
```

Values become more smooth or sticky. That is a dependence change.

---

## 2. Why This Is Hard

The break might happen early or late.

At step 10, a positive series might have broken at step 9. That means we have only one point after the break. That is almost impossible to detect confidently.

At step 200, a positive series might have broken at step 20. That means we have 180 post-break points. That is much easier.

The metric averages over time steps, so early detection matters a lot.

---

## 3. The Metric: TS-AUC

### AUC in plain English

AUC measures ranking.

It asks:

```text
Do broken examples get higher scores than unbroken examples?
```

It does not mainly care whether the probabilities are perfectly calibrated.

Example:

| Series | True label | Model score |
|---|---:|---:|
| A | 1 | 0.80 |
| B | 1 | 0.60 |
| C | 0 | 0.40 |
| D | 0 | 0.20 |

The positives have higher scores than the negatives, so the ranking is good.

### Why constant score gives 0.5

If every series gets the same score:

```text
0.5, 0.5, 0.5, 0.5
```

Then the model is not ranking anything. It is equivalent to random guessing.

So AUC is:

```text
0.5
```

### TS-AUC

TS-AUC means Time-Stratified AUC.

At each relative online step:

```text
n_seen = 1
n_seen = 2
n_seen = 3
...
```

the competition computes AUC across all series that are alive at that step.

Then it averages those per-step AUCs.

The key detail:

```text
Ranking happens within the same n_seen step.
```

At step 50, all rows being compared have:

```text
n_seen = 50
```

So `n_seen` by itself cannot directly rank series within that step.

But `n_seen` can still help the model interpret other features.

Example:

```text
scan_max_t = 3.0 at n_seen = 8
```

is different from:

```text
scan_max_t = 3.0 at n_seen = 800
```

At 800 steps, you had many more chances to see a random spike.

---

## 4. The Files and Folders

There are three important locations.

### Research folder

```text
/Users/nathansun/Desktop/adia-structural-break
```

This is where the original research project lives.

Important files:

```text
data/X_train.parquet
data/y_train.parquet
data/train_features.parquet
data/split_ids.parquet
src/features.py
src/scoring.py
model.joblib
notebooks/01_explore.ipynb
```

### Crunch submission folder

```text
/Users/nathansun/Desktop/structural-break-real-time-guessing-guy
```

This is what CrunchDAO uses for submission.

Important files:

```text
main.py
features.py
requirements.txt
resources/model.joblib
```

We do not randomly experiment here. We only put tested versions here.

### New experiment folder

```text
/Users/nathansun/Documents/Structural Break Proj
```

This is where the later experiment scripts were created.

Important files:

```text
experiments_current_features.py
experiment_v2_features.py
experiment_v2_groups.py
experiment_distribution_features.py
experiment_combo_features.py
experiment_combo_blend_weights.py
experiment_combo_tuning.py
experiment_recent_distribution_features.py
v2_extra_features.parquet
distribution_features.parquet
recent_distribution_features.parquet
```

---

## 5. Data Layout

### X_train.parquet

This contains the actual series values.

Shape:

```text
35,036,464 rows x 2 columns
```

Columns:

```text
value
period
```

Index:

```text
id
time
```

`id` tells us which series.

`time` tells us the time position inside that series.

`period` tells us whether the row is historical or online.

```text
period = 1 means historical
period = 2 means online
```

### y_train.parquet

This contains the target labels for the online segment.

Each row says:

```text
0 = break has not happened yet
1 = break has already happened
```

The label can flip from 0 to 1 inside a series.

Example:

```text
time 1: 0
time 2: 0
time 3: 0
time 4: 1
time 5: 1
time 6: 1
```

Once it becomes 1, it stays 1.

### train_features.parquet

This is the feature table we built from the raw time series.

Shape:

```text
5,036,517 rows x 23 columns
```

It has one row per:

```text
series id + online time step
```

The columns include:

```text
20 model features
id
time
target
```

---

## 6. The Train/Validation/Test Split

We split by series id.

That means all rows from a series go into the same split.

Correct:

```text
series 123 -> train only
series 456 -> validation only
series 789 -> test only
```

Wrong:

```text
series 123 early rows -> train
series 123 later rows -> validation
```

That would leak information because the model could see part of the same series during training and validation.

The split sizes:

```text
6,000 train series
2,000 validation series
2,000 held-out test series
```

The validation set is what we use to choose experiments.

The held-out test set should not be used casually. It is for final sanity checks.

---

## 7. The Original Feature System

The original feature system has two parts:

```text
summarize_historical(x_hist)
OnlineDetector(hist_summary)
```

### summarize_historical

This function reads the historical segment and calculates reference statistics.

It produces:

```text
hist_mean
hist_std
hist_var
hist_skew
hist_kurt
hist_acf1
hist_median
hist_q05
hist_q95
```

These are the yardstick.

The online segment gets compared against this yardstick.

### OnlineDetector

This is a stateful object.

Stateful means it remembers what it has seen so far.

Example:

```text
point 1 arrives -> detector remembers [point 1]
point 2 arrives -> detector remembers [point 1, point 2]
point 3 arrives -> detector remembers [point 1, point 2, point 3]
```

For each new point, it outputs feature values.

Important:

```text
Each series must get a fresh OnlineDetector.
```

If we reused the same detector across series, the model would accidentally mix data from different series. That would be wrong.

---

## 8. Original 20 Features

### n_seen

How many online points we have seen so far.

```text
point 1 -> n_seen = 1
point 2 -> n_seen = 2
point 3 -> n_seen = 3
```

### log_n

Compressed version of `n_seen`.

```text
log_n = log(n_seen + 1)
```

It grows slower than `n_seen`.

### mean_diff

Current online mean minus historical mean.

```text
mean_diff = online_mean_so_far - historical_mean
```

Detects mean shifts.

### std_ratio

Current online standard deviation divided by historical standard deviation.

```text
std_ratio = online_std_so_far / historical_std
```

Detects variance/volatility changes.

### skew_diff

Online skew minus historical skew.

Skew means asymmetry.

Positive skew means the right tail is bigger.

Negative skew means the left tail is bigger.

### kurt_diff

Online kurtosis minus historical kurtosis.

Kurtosis roughly measures tail heaviness.

High kurtosis can mean more extreme values.

### cusum_max

CUSUM means cumulative sum of deviations from historical mean.

If values keep being slightly above historical mean, the cumulative sum grows.

This catches persistent mean shifts.

### cusum_last

The final cumulative sum value at the current time.

`cusum_max` asks:

```text
How extreme did the cumulative evidence ever get?
```

`cusum_last` asks:

```text
Where is the cumulative evidence right now?
```

### mosum_20 and mosum_50

MOSUM means moving sum / moving average style feature.

It looks at recent windows:

```text
last 20 points
last 50 points
```

This helps because CUSUM can dilute late breaks.

If a break happens late, the whole online average may still look normal. A recent window can catch it faster.

### std_ratio_w20 and std_ratio_w50

Recent-window volatility compared to historical volatility.

```text
std of last 20 / historical std
std of last 50 / historical std
```

### acf1_diff

Autocorrelation lag 1 difference.

Lag 1 means:

```text
How related is x_t to x_{t-1}?
```

If the series becomes smoother or more alternating, this may change.

### frac_tail_2 and frac_tail_3

Fraction of online points that are more than 2 or 3 historical standard deviations away.

Example:

```text
abs(z) > 2
abs(z) > 3
```

These detect unusual tails/outliers.

### max_abs_z

Largest absolute z-score seen so far.

It asks:

```text
What is the most extreme point we have seen?
```

### t_stat

A standardized mean difference.

```text
t_stat = (online_mean - historical_mean) / (historical_std / sqrt(n_seen))
```

The `sqrt(n_seen)` matters because an average over many points is more reliable than an average over two points.

### scan_max_t

This scans multiple recent window sizes:

```text
5, 10, 20, 40, 80, 160, 320, 640
```

For each window, it computes a mean-shift test.

Then it keeps the largest one.

This helps catch breaks at different time scales.

### scan_max_logvar

Same idea as `scan_max_t`, but for variance changes.

It scans recent windows and asks:

```text
Did recent variance differ from historical variance?
```

### scan_argmax_frac

This records which window length produced the strongest scan signal, divided by `n_seen`.

It gives the model context about whether the strongest evidence came from a short or long window.

---

## 9. The Original Model

The original model was:

```python
HistGradientBoostingClassifier(
    max_iter=200,
    learning_rate=0.1,
    early_stopping=False,
    random_state=42
)
```

This is a gradient boosted decision tree model.

Plain English:

```text
It builds many small decision trees.
Each new tree tries to fix mistakes from the previous trees.
```

Example rule a tree might learn:

```text
if scan_max_t > 4.0 and n_seen > 30:
    score higher
else if std_ratio_w50 > 1.8:
    score higher
else:
    score lower
```

### Why this model is reasonable

It is good for tabular features.

It can learn nonlinear relationships.

It can learn interactions.

Example interaction:

```text
scan_max_t = 3.0 means different things at n_seen = 8 vs n_seen = 800
```

### Why early_stopping=False

Sklearn early stopping would create its own internal validation split.

That split could randomly split rows from the same series.

That would create leakage.

So we turned it off.

---

## 10. The Submission Interface

Crunch expects two functions:

```python
train(...)
infer(...)
```

### train

Our `train()` does nothing.

Why?

Because we train locally and ship the trained model file:

```text
resources/model.joblib
```

### infer

`infer()` is a generator.

A generator is a function that can pause and resume using `yield`.

Crunch requires:

```python
yield
```

once at the beginning to say:

```text
I am ready.
```

Then for each online point:

```python
yield score
```

Important:

```text
The online data arrives one point at a time.
```

We cannot look ahead.

---

## 11. Monotone Postprocessing

This was our first big upgrade.

The model might output:

```text
0.12, 0.18, 0.09, 0.25
```

But the competition asks for confidence that a break has already happened.

If a permanent break has already happened, it stays happened.

So it is conceptually weird for confidence to drop sharply.

Monotone postprocessing changes:

```text
0.12, 0.18, 0.09, 0.25
```

into:

```text
0.12, 0.18, 0.18, 0.25
```

Code idea:

```python
best_score_so_far = max(best_score_so_far, current_score)
```

Validation result:

```text
Original model:      0.543043
With monotone:       0.554911
```

This was a huge improvement for such a small change.

---

## 12. Experiment: Removing n_seen and log_n

Hypothesis:

```text
n_seen is constant within a TS-AUC slice, so maybe it hurts.
```

Result:

```text
With n_seen/log_n:       about 0.543
Without n_seen/log_n:    0.534811
```

Conclusion:

```text
Keep n_seen and log_n.
```

They help the model interpret other features.

---

## 13. Experiment: Break-Age Diagnostic

We checked whether older breaks are easier to detect.

Results:

```text
Overall:              0.543043
Age >= 10:            0.545277
Age >= 50:            0.550641
Age >= 100:           0.553533
Age >= 200:           0.550143
```

Interpretation:

Older breaks are a little easier, but not massively easier.

This means:

```text
The problem is not only fresh breaks.
The feature set itself was incomplete.
```

That pushed us toward better features.

---

## 14. Experiment: Current-Feature Hyperparameters and Weights

We tried different model settings on the original 20 features.

We tested:

```text
more trees
smaller leaves
l2 regularization
shallower trees
sample weights
monotone postprocessing
simple blends
```

Best result from this phase:

```text
monotone postprocessing: 0.554911
```

Sample weighting did not help in the first pass.

---

## 15. V2 Feature Table

We created:

```text
v2_extra_features.parquet
```

It added 55 extra features.

Feature groups included:

```text
variance
autocorrelation
sign change
tails/distribution
recent-vs-previous
hist_n
mean windows
```

Dumping all 55 features into the model did not help enough.

Why?

Because more features can add noise.

Tree models can get distracted if weak features create fake splits.

---

## 16. V2 Group Testing

Instead of adding all features, we tested feature groups separately.

Results:

```text
all_dependence:          0.555863
autocorrelation:         0.555853
variance:                0.555413
sign_change:             0.552950
recent_vs_previous:      0.550961
tails/distribution:      0.547966
hist_n:                  0.533831
all_extra_features:      0.551519
```

Conclusion:

```text
Dependence/autocorrelation helped.
Variance helped a little.
hist_n hurt.
Dumping everything hurt.
```

Best blend from this phase:

```text
0.557787
```

---

## 17. Better Distribution Features

The first tail features were too crude.

They only asked:

```text
How many points are past 2 or 3 sigma?
```

So we built stronger distribution features.

File:

```text
distribution_features.parquet
```

### KS/CDF features

CDF means cumulative distribution function.

Plain English:

```text
At this threshold, what fraction of values are below it?
```

KS-style features compare the recent online distribution to the historical distribution at many quantiles.

Example:

Historical:

```text
10% of values are below -1.2
50% of values are below 0.0
90% of values are below 1.2
```

Recent window:

```text
25% below -1.2
60% below 0.0
85% below 1.2
```

That means the shape changed.

### Decile imbalance

The historical distribution is split into 10 bins.

If the recent data is from the same distribution, each bin should get about 10%.

If some bins get too many or too few points, the distribution changed.

### Quantile features

We computed rolling:

```text
median
IQR
wide spread
quantile asymmetry
quantile distance
```

These catch shape changes beyond mean and variance.

Results:

```text
all_distribution_l2:       0.562859
all_distribution_shallow:  0.561960
top-2 distribution blend:  0.563337
```

This was a real jump.

---

## 18. Combining Distribution with Dependence and Variance

Distribution features helped.

Autocorrelation/dependence features helped.

Variance features helped a little.

So we tested combinations.

The best single models:

```text
dist_plus_depvar_l2:             0.571592
dist_plus_depvar_conservative:   0.571578
dist_plus_autocorr_l2:           0.570980
```

Best equal blend:

```text
0.573714
```

Why blending helps:

Different models make different mistakes.

If model A catches distribution breaks and model B catches dependence breaks, averaging them can produce a better ranking.

---

## 19. Blend Weight Tuning

Equal blending means:

```text
33.3% model A
33.3% model B
33.3% model C
```

We tried different weights.

Best weighted blend:

```text
25% depvar_l2
40% depvar_conservative
35% autocorr_l2
```

Score:

```text
0.573744
```

This was only slightly better than equal blending.

---

## 20. Hyperparameter Tuning on the Winning Combo

We then tuned the winning feature set more.

The best new models:

```text
depvar_leaf100:          0.573293
depvar_shallow_l2_03:    0.572741
```

Best top-2 blend:

```text
0.574185
```

This is the current best local score.

What this means:

```text
Tuning still helps, but gains are slowing.
```

---

## 21. Recent-vs-Previous Distribution Features

We tried a small upgrade aimed at early breaks.

Idea:

```text
Compare the last W online points to the previous W online points.
```

For example:

```text
last 20 vs previous 20
```

We tested:

```text
mean shift
variance shift
quantile distance
median shift
IQR shift
```

Result:

```text
Did not improve.
```

Best score stayed:

```text
0.574185
```

Conclusion:

```text
This cheap recent-vs-previous distribution branch added noise.
Discard for now.
```

---

## 22. Current Best Local System

The current best local system is:

```text
base features
+ distribution features
+ dependence/autocorrelation features
+ variance features
+ two tuned HistGradientBoosting models
+ monotone postprocessing
+ blend monotone score curves
```

Best score:

```text
0.574185
```

The two models in the best blend are:

```text
depvar_leaf100
depvar_shallow_l2_03
```

Blend:

```text
50% depvar_leaf100 monotone curve
50% depvar_shallow_l2_03 monotone curve
```

---

## 23. What Still Needs to Happen Before Submission

The current best score is an experiment result.

It is not yet fully packaged as a Crunch submission.

To submit it, we must:

1. Train the final models.
2. Save them into the submission folder.
3. Implement the new features inside submission `features.py`.
4. Update `main.py` to load both models.
5. Compute the full feature row online.
6. Predict with both models.
7. Apply monotone postprocessing.
8. Blend the two monotone curves.
9. Run `crunch test`.
10. Only then push.

Important:

```text
Do not push until local crunch test passes.
```

---

## 24. Why We Are Not Touching the Held-Out Test Set Yet

Validation is for iteration.

Test is for final confirmation.

If we keep checking the test set after every idea, the test set stops being honest.

It becomes another validation set.

So we leave it alone until later.

---

## 25. Common Bugs and Why They Matter

### Wrong folder

There are multiple project folders.

Before running commands, always know which folder you are in.

### Wrong Python environment

The research folder has a `.venv`.

Crunch CLI may run from Anaconda base.

Different environments can have different packages.

### Kernel restart

If a notebook kernel restarts, variables vanish.

Files on disk remain.

### Feature order mismatch

The model expects features in the same order used during training.

Wrong order can silently produce garbage predictions.

That is why we use:

```python
model.feature_names_in_
```

### Reusing detector state across series

Each series needs a fresh detector.

Otherwise series contaminate each other.

### Accidentally splitting rows instead of series

That creates leakage.

Always split by series id.

---

## 26. Glossary

### Feature

A number we calculate from the data and give to the model.

Example:

```text
recent mean shift
rolling variance ratio
autocorrelation difference
```

### Model

The algorithm that turns features into a score.

In this project:

```text
HistGradientBoostingClassifier
```

### Validation

The local data split we use to decide whether an experiment helped.

### Test

The held-out split we save for later.

### Leakage

When information from validation/test accidentally gets into training.

Leakage makes scores look better than they really are.

### CUSUM

Cumulative sum of deviations from the historical mean.

Good for persistent mean shifts.

### MOSUM

Moving-window version of CUSUM logic.

Good for recent changes.

### Quantile

A cutoff point in a distribution.

Example:

```text
50th percentile = median
90th percentile = value that 90% of points are below
```

### CDF

For a threshold, the fraction of values below that threshold.

### KS-style feature

A feature that compares two distributions by checking how different their CDFs are.

### Autocorrelation

How related a value is to previous values in the same series.

### Monotone postprocessing

Never letting the score go down within a series.

### Blend

Averaging predictions from multiple models.

---

## 27. The Project Story So Far

The project evolved like this:

1. Build a legal pipeline and get a first submission.
2. Score locally around `0.543`.
3. Add monotone postprocessing and jump to `0.555`.
4. Test broader feature groups.
5. Discover dependence and variance help a little.
6. Build stronger distribution features.
7. Jump to `0.563`.
8. Combine distribution with dependence/variance.
9. Jump to `0.573+`.
10. Tune the best combo.
11. Reach `0.574185`.
12. Test recent-vs-previous distribution features.
13. Discard that branch because it did not help.

The main lesson:

```text
The biggest gains came from features that directly target allowed break types.
```

Specifically:

```text
distribution-shape changes
dependence changes
variance changes
```

---

## 28. What to Learn Tomorrow

Study in this order:

1. What the competition is asking.
2. What TS-AUC measures.
3. Why splitting by series matters.
4. What the original 20 features mean.
5. What HistGradientBoostingClassifier does.
6. Why monotone postprocessing helped.
7. Why distribution features helped.
8. Why blending helped.
9. What still needs to happen before submission.

Do not try to memorize everything first.

Your goal should be:

```text
Can I explain what each part is for?
```

Then:

```text
Can I explain why we changed it?
```

Then:

```text
Can I explain how the validation score responded?
```

That is the interview-ready version.

