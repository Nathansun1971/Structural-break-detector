# ADIA Structural Break Handout: Everything After The First 20 Features

This handout starts after the original 20 features.

I am assuming you already understand the first model's basic idea:

- compare the online period to the historical period
- build one row per online point
- predict whether a break has happened by that point
- use TS-AUC to judge how well we rank broken series above unbroken series at each time step

So this guide is about everything we added after that.

The whole story is:

1. The first 20 features gave the model basic break evidence.
2. We added distribution features because breaks can change the shape of the data, not just the mean.
3. We added variance and dependence features because breaks can change the wobble or the relationship between nearby points.
4. We learned the game changes by time step, so we stopped using one model for every moment.
5. We added postprocessing because once a break happens, the answer should usually stay high.
6. We added calibration because the raw scores from different models were not on the same useful scale.
7. We added specialist models because early, middle, and late situations are different.
8. We cleaned up runtime because Crunch runs the model one point at a time and quota matters.

Current local best:

```text
0.584388 TS-AUC
58.4388%
```

Uploaded submission #4 is slightly behind that:

```text
0.584377 local estimate
58.4377%
```

The tiny difference is from a local-only postprocessing upgrade that has not been uploaded yet.

---

## 1. The Big Picture After The 20 Features

The original 20 features mostly ask:

```text
Does the online data look different from the historical data?
```

That is good, but it is not enough.

A break can hide in different ways:

- the average moves
- the variance changes
- the tails get fatter
- the distribution shape changes
- the autocorrelation changes
- the sign pattern changes
- the break is very fresh and there are only a few online points
- the break is old and obvious

So after the first 20 features, we did three big upgrades:

```text
20 base features
+ 48 distribution features
+ 25 variance/dependence features
= 93 total features for the newer models
```

The first model still uses the original 20.

The newer models use all 93.

---

## 2. The 48 Distribution Features

File:

```text
/Users/nathansun/Desktop/structural-break-real-time-guessing-guy/features.py
```

Function:

```python
OnlineDetector._distribution_features(...)
```

These features ask:

```text
Did the shape of the online values change?
```

Not just:

```text
Did the mean move?
```

That distinction matters a lot.

Example:

Historical data:

```text
mostly normal values around 0
```

Online data after break:

```text
still average around 0, but way more extreme values
```

The original mean features might miss that.

Distribution features can catch it.

### The Windows

We compute distribution features over four recent windows:

```text
20, 50, 100, 200
```

For each online point, the model looks at the most recent online values.

If we are at step 37 and the feature wants window 100, it just uses the 37 points available so far.

The reason for multiple windows:

- 20 catches fresh changes quickly
- 50 is a middle view
- 100 is more stable
- 200 catches slower, older changes

Small window:

```text
fast but noisy
```

Large window:

```text
slower but more trustworthy
```

The model gets all of them and learns which one matters.

### The Historical Yardstick

Before the online period starts, we summarize the historical period.

Important historical values:

```text
hist_dist_quantiles = historical 10%, 20%, ..., 90% quantiles
hist_q = historical 10%, 25%, 50%, 75%, 90% quantiles
hist_iqr = historical 75% quantile - historical 25% quantile
hist_wide = historical 90% quantile - historical 10% quantile
```

Plain English:

```text
The historical period tells us what normal looked like before the break.
```

The online window tells us what recent values look like now.

Distribution features compare those two.

### Feature Group 1: KS-Style Features

Names:

```text
dist__ks_w20
dist__ks_w50
dist__ks_w100
dist__ks_w200
```

Also:

```text
dist__ks_raw_w20
dist__ks_raw_w50
dist__ks_raw_w100
dist__ks_raw_w200
```

KS means Kolmogorov-Smirnov style.

Do not stress about the name.

Simple version:

```text
It checks how different the recent online distribution is from the historical distribution.
```

Historical 50% quantile means:

```text
Half of historical points were below this value.
```

If suddenly 80% of recent online points are below that same value, something changed.

That would be a distribution shift.

`ks_raw` is the raw biggest difference.

`ks_w` multiplies by the square root of the window length.

Why multiply by square root?

Because the same raw difference is more believable when it happened across many points.

Example:

```text
3 out of 5 points look weird: maybe noise
60 out of 100 points look weird: much stronger evidence
```

### Feature Group 2: CDF Shift Features

Names:

```text
dist__cdf_low_shift_w20
dist__cdf_mid_shift_w20
dist__cdf_high_shift_w20
```

And the same for:

```text
w50, w100, w200
```

CDF means:

```text
What fraction of points are below a threshold?
```

We use three simple checkpoints:

- low part of the distribution
- middle part
- high part

Plain English:

```text
Did the bottom, middle, or top of the recent online data move compared with history?
```

Example:

If `cdf_high_shift` is large:

```text
The upper side of the distribution is behaving differently.
```

If `cdf_low_shift` is large:

```text
The lower side is behaving differently.
```

This helps detect asymmetric breaks.

### Feature Group 3: CDF L2

Names:

```text
dist__cdf_l2_w20
dist__cdf_l2_w50
dist__cdf_l2_w100
dist__cdf_l2_w200
```

This is like asking:

```text
Across all the quantile checkpoints, how much total distribution mismatch is there?
```

KS asks:

```text
What is the single biggest mismatch?
```

CDF L2 asks:

```text
What is the overall mismatch across the distribution?
```

Both can matter.

A break might cause one huge mismatch.

Or it might cause many small mismatches.

### Feature Group 4: Median Z

Names:

```text
dist__median_z_w20
dist__median_z_w50
dist__median_z_w100
dist__median_z_w200
```

This asks:

```text
How far did the recent median move from the historical median?
```

Median is the middle value.

Why use median if we already have mean?

Because median is more robust.

One crazy outlier can drag the mean.

The median does not move as easily.

So this helps answer:

```text
Did the center really move, or did one weird point fool us?
```

### Feature Group 5: IQR Ratio

Names:

```text
dist__iqr_ratio_w20
dist__iqr_ratio_w50
dist__iqr_ratio_w100
dist__iqr_ratio_w200
```

IQR means:

```text
75th percentile - 25th percentile
```

It measures the middle spread of the data.

Plain English:

```text
Did the normal middle chunk of the online data get wider or tighter?
```

If `iqr_ratio` is bigger than 1:

```text
The recent online values are more spread out than historical values.
```

If it is smaller than 1:

```text
The recent online values are tighter than historical values.
```

This catches variance-like breaks in a robust way.

### Feature Group 6: Wide Ratio

Names:

```text
dist__wide_ratio_w20
dist__wide_ratio_w50
dist__wide_ratio_w100
dist__wide_ratio_w200
```

Wide ratio uses:

```text
90th percentile - 10th percentile
```

That is a wider spread than IQR.

IQR watches the middle.

Wide ratio watches more of the tails.

Plain English:

```text
Did the broad range of recent values get wider or narrower?
```

### Feature Group 7: Quantile Asymmetry

Names:

```text
dist__q_asym_w20
dist__q_asym_w50
dist__q_asym_w100
dist__q_asym_w200
```

This asks:

```text
Is the top side stretching differently than the bottom side?
```

Imagine historical data is balanced.

After a break, maybe only high values get more extreme.

That would be asymmetric.

This feature helps catch:

```text
The shape changed in one direction more than the other.
```

### Feature Group 8: Quantile L1

Names:

```text
dist__quantile_l1_w20
dist__quantile_l1_w50
dist__quantile_l1_w100
dist__quantile_l1_w200
```

This compares several online quantiles to historical quantiles:

```text
10%, 25%, 50%, 75%, 90%
```

Then it averages the absolute differences.

Plain English:

```text
How far did the whole set of important distribution landmarks move?
```

It is a broad shape-change feature.

### Feature Group 9: Decile Chi

Names:

```text
dist__decile_chi_w20
dist__decile_chi_w50
dist__decile_chi_w100
dist__decile_chi_w200
```

This splits historical data into 10 buckets.

In normal historical behavior, each bucket should contain about 10% of points.

Then it asks:

```text
Are recent online points falling into those buckets in the same proportions?
```

Example:

If too many online points land in the highest bucket:

```text
The online data is unusually high.
```

If too many land in both extreme buckets:

```text
The online data has fatter tails.
```

This is another way to catch distribution changes.

### Distribution Feature Summary

There are 12 distribution features per window.

There are 4 windows.

```text
12 * 4 = 48 distribution features
```

Mental model:

```text
The first 20 features asked, "Did basic stats move?"
The 48 distribution features ask, "Did the whole shape of the data move?"
```

---

## 3. The 25 Variance And Dependence Features

File:

```text
/Users/nathansun/Desktop/structural-break-real-time-guessing-guy/features.py
```

Function:

```python
OnlineDetector._depvar_features(...)
```

These are called `v2__...` features in the model.

The name `depvar` means:

```text
dependence + variance
```

They focus on two questions:

```text
Did the wobble change?
Did nearby points start relating differently?
```

There are 25 of these features used by the current 93-feature models.

### Feature Team 1: Autocorrelation Differences

Names:

```text
v2__acf1_diff_w50
v2__acf1_diff_w100
v2__acf2_diff_w50
v2__acf2_diff_w100
v2__acf5_diff_w50
v2__acf5_diff_w100
```

ACF means autocorrelation.

Plain English:

```text
Do nearby points move together?
```

Lag 1:

```text
Does today's value relate to the previous value?
```

Lag 2:

```text
Does today's value relate to the value two steps ago?
```

Lag 5:

```text
Does today's value relate to the value five steps ago?
```

Why this matters:

The average might stay the same, but the pattern can change.

Example:

Before break:

```text
up, down, up, down, random-ish
```

After break:

```text
high values tend to follow high values
low values tend to follow low values
```

The mean may not scream.

Autocorrelation can.

The feature is:

```text
recent online autocorrelation - historical autocorrelation
```

So if it is far from zero:

```text
The connection pattern changed.
```

### Feature Team 2: Sign-Change Differences

Names:

```text
v2__sign_change_diff_w20
v2__sign_change_diff_w50
v2__sign_change_diff_w100
```

This asks:

```text
How often does the sign flip from positive to negative or negative to positive?
```

Example:

```text
+, -, +, -, +, -
```

That flips a lot.

Another example:

```text
+, +, +, +, -
```

That barely flips.

Why this matters:

Some breaks change the rhythm of the series.

The values might not get bigger.

The pattern might just get smoother or choppier.

Sign-change features catch that.

### Feature Team 3: Window Variance Z

Names:

```text
v2__var_z_w5
v2__var_z_w10
v2__var_z_w20
v2__var_z_w40
v2__var_z_w80
v2__var_z_w160
```

These ask:

```text
How weird is the recent variance compared with historical variance?
```

Variance means:

```text
How much the values wobble around.
```

Low variance:

```text
values are tightly packed
```

High variance:

```text
values bounce around more
```

The model uses multiple windows:

```text
5, 10, 20, 40, 80, 160
```

Why:

- 5 catches very fresh variance changes
- 160 catches stable long-term variance changes

`var_z` uses a log variance ratio.

Simple meaning:

```text
How strongly did the recent variance change?
```

It does not care much whether variance went up or down.

It cares that it changed.

### Feature Team 4: Standard Deviation Ratio

Names:

```text
v2__std_ratio_w5_v2
v2__std_ratio_w10_v2
v2__std_ratio_w20_v2
v2__std_ratio_w40_v2
v2__std_ratio_w80_v2
v2__std_ratio_w160_v2
```

This is similar to variance, but using standard deviation.

Plain English:

```text
How big is the recent wobble compared with normal historical wobble?
```

If the ratio is 1:

```text
wobble looks normal
```

If it is 2:

```text
wobble is about twice as large
```

If it is 0.5:

```text
wobble is about half as large
```

This gives the model a more direct "up or down" scale than `var_z`.

### Feature Team 5: Recent Vs Previous Variance

Names:

```text
v2__var_recent_vs_prev_w10
v2__var_recent_vs_prev_w20
v2__var_recent_vs_prev_w50
v2__var_recent_vs_prev_w100
```

This is different from comparing online to historical.

It compares:

```text
the most recent online window
vs
the online window right before it
```

Example for window 20:

```text
last 20 points vs previous 20 points
```

Why this matters:

Sometimes historical comparison gets diluted.

Suppose the online period was normal for 300 steps, then breaks at step 301.

If you compare all online data to history, those 300 normal online points can hide the new break.

Recent-vs-previous asks:

```text
Did something just change recently?
```

This is supposed to help fresh break detection.

It helped as part of the feature set, but later broader recent-distribution experiments did not help.

### V2 Feature Summary

The 25 used V2 features are:

```text
6 autocorrelation features
3 sign-change features
6 variance-z features
6 std-ratio features
4 recent-vs-previous variance features
= 25
```

Mental model:

```text
Distribution features watch the shape.
V2 features watch the wobble and the time pattern.
```

---

## 4. The 93-Feature Models

The first model used 20 features.

The newer models use:

```text
20 base features
+ 48 distribution features
+ 25 V2 features
= 93 features
```

Current active 93-feature models:

```text
model_depvar_shallow_l2_03.joblib
model_fresh_mid60_fast120.joblib
model_break_age_zone_tau10_amp4.joblib
model_targeted_zone_l2_03.joblib
```

The original 20-feature model is still active too:

```text
model.joblib
```

So current active model files are:

```text
resources/model.joblib
resources/model_depvar_shallow_l2_03.joblib
resources/model_fresh_mid60_fast120.joblib
resources/model_break_age_zone_tau10_amp4.joblib
resources/model_targeted_zone_l2_03.joblib
```

Unused older model files were moved here:

```text
/Users/nathansun/Documents/Structural Break Proj/submission_unused_models_backup
```

They are backed up, not deleted.

---

## 5. Why We Stopped Using One Model Everywhere

At first, the system was basically:

```text
build features
use one model
apply monotone
submit
```

But then diagnostics showed:

```text
early steps are hard
middle steps are recoverable
late steps are different
fresh breaks are hard
old breaks are easier
```

This matters because a score at step 5 and a score at step 300 mean very different things.

At step 5:

```text
There are only 5 online points.
A weird pattern could just be noise.
```

At step 300:

```text
There is a lot of online evidence.
If the data looks weird, it is more believable.
```

So one model has to solve several different games at once.

That is why we moved to a step-aware system.

Step-aware means:

```text
Use different models or blends depending on n_seen.
```

---

## 6. Current Final Prediction Recipe

File:

```text
/Users/nathansun/Desktop/structural-break-real-time-guessing-guy/main.py
```

Function:

```python
infer(...)
```

This is what happens during Crunch inference.

For each series:

1. Summarize historical data.
2. Create an `OnlineDetector`.
3. Read online points one by one.
4. For each new point, build features from all online points seen so far.
5. Pick the correct model or model blend based on `n_seen`.
6. Calibrate the score.
7. Apply postprocessing.
8. Yield one score.

### Zone 1: n_seen <= 30

Model:

```text
original_base
```

File:

```text
model.joblib
```

Feature count:

```text
20
```

Why use the old model here?

Because the fancy 93-feature model is not always better early.

Early in the online period, distribution windows are tiny and noisy.

At step 7, asking for a 100-point distribution window is silly because only 7 points exist.

So early on, the simple original model can be safer.

Calibration:

```text
shift = +0.5
temperature = 1.0
```

Plain English:

```text
For early steps, we push the original model's score upward a bit.
```

### Zone 2: 31 <= n_seen <= 60

Models:

```text
shallow_l2_03
fresh_mid60_fast120
```

Blend:

```text
60% shallow_l2_03
40% fresh_mid60_fast120
```

Code:

```python
score = 0.6 * shallow_score + 0.4 * fresh_mid_score
```

Why blend here?

This zone is no longer super early.

There is enough evidence for the 93 features to start helping.

But breaks are still fresh enough that a specialist can help.

The `fresh_mid60_fast120` model was trained to care more about this early-middle area.

Calibration:

```text
shift = -0.85
temperature = 1.85
```

Plain English:

```text
We damp this zone down so it does not throw too many false high scores too early.
```

### Zone 3: 61 <= n_seen <= 115

Model:

```text
shallow_l2_03
```

Feature count:

```text
93
```

Why use this model here?

This zone has enough online evidence that the full feature set is useful.

But it is not late enough for the late-specialist models to dominate.

Calibration:

```text
shift = -0.85
temperature = 1.85
```

Same damping as the previous zone.

### Zone 4: n_seen > 115

Models:

```text
break_age_zone_tau10_amp4
targeted_zone_l2_03
```

Blend:

```text
60% break_age_zone_tau10_amp4
40% targeted_zone_l2_03
```

Code:

```python
score = 0.6 * age_zone_score + 0.4 * targeted_late_score
```

Why this works:

Late rows are where we had the most recoverable weighted loss.

The `break_age_zone_tau10_amp4` model learned to care about fresh breaks and a painful late zone.

The `targeted_zone_l2_03` model learned a slightly different late-zone version.

Their errors are not identical.

Blending them helps.

Calibration:

```text
shift = 0.0
temperature = 0.9
```

Temperature below 1 makes the score sharper.

Plain English:

```text
Late evidence is more believable, so we let the score be more confident.
```

---

## 7. Calibration, Plain And Simple

Calibration changes the score scale.

It does not create new evidence.

It says:

```text
Given this model's raw probability, should we make it louder or quieter?
```

The code:

```python
log_odds = log(score / (1 - score))
new_score = sigmoid(log_odds / temperature + shift)
```

You do not need to memorize the formula.

Think of two knobs.

### Shift

Shift moves scores up or down.

Positive shift:

```text
make scores higher
```

Negative shift:

```text
make scores lower
```

Example:

```text
shift = +0.5
```

Means:

```text
be more willing to say break
```

Example:

```text
shift = -0.85
```

Means:

```text
be more cautious
```

### Temperature

Temperature changes how extreme the scores are.

Temperature above 1:

```text
soften the scores
pull them toward the middle
```

Temperature below 1:

```text
sharpen the scores
push confident scores farther from the middle
```

In our model:

```text
mid temp = 1.85
```

This softens the mid scores.

Why:

The middle zone produced useful signal, but also false spikes.

So we made it calmer.

```text
late temp = 0.9
```

This sharpens the late scores slightly.

Why:

Late evidence is usually more reliable.

---

## 8. Monotone Postprocessing

This was one of the biggest simple wins.

The idea:

```text
Once the model believes a break has happened, do not let the score fall back down too easily.
```

Because the target is:

```text
Has a break happened by now?
```

Not:

```text
Did a break happen exactly at this point?
```

If a break happened at step 100, then step 101 is still broken.

Step 200 is still broken.

So the score should usually be allowed to stay high.

### Full Monotone

Full monotone means:

```python
best_score_so_far = max(best_score_so_far, current_score)
yield best_score_so_far
```

This helped a lot.

It changed the system from:

```text
score can jump up and down randomly
```

to:

```text
score remembers the strongest evidence so far
```

### The Problem With Full Monotone

Full monotone can lock in a false spike.

Example:

Step 3:

```text
model gets fooled and outputs 0.80
```

Step 4 to 100:

```text
model realizes it was probably noise
```

But full monotone says:

```text
too late, we already locked 0.80
```

That can hurt early ranking.

This is why we tested monotone variants.

### Current Best Local Postprocessing

Current local best:

```text
Use raw scores for n_seen 1 to 5.
Start monotone from n_seen 6.
```

Code idea:

```python
if n_seen <= 5:
    yield score
else:
    best_score_so_far = max(best_score_so_far, score)
    yield best_score_so_far
```

Score effect:

```text
full monotone:       0.584377
fresh after 5:       0.584388
```

Tiny improvement, but important lesson.

It proved:

```text
Very early false locks were real.
```

---

## 9. Break Age

Break age means:

```text
How long has it been since the break first happened?
```

Example:

Break starts at step 100.

At step 100:

```text
break_age = 0
```

At step 105:

```text
break_age = 5
```

At step 180:

```text
break_age = 80
```

Why this matters:

Fresh breaks are hard.

Old breaks are easier.

Fresh break:

```text
only a few post-break points exist
hard to tell signal from noise
```

Old break:

```text
many post-break points exist
more evidence has piled up
```

So we trained models that cared more about fresh break examples.

---

## 10. Break-Age Weighted Training

Model:

```text
break_age_zone_tau10_amp4
```

File:

```text
model_break_age_zone_tau10_amp4.joblib
```

Training idea:

```text
Give extra training weight to broken rows when the break is fresh.
```

Weight shape:

```text
1 + 4 * exp(-break_age / 10)
```

Do not panic about the formula.

Plain English:

```text
Fresh break rows get much more attention.
Older break rows get less extra attention.
```

At break age 0:

```text
weight is high
```

At break age 50:

```text
extra weight is much smaller
```

Why use this:

The model was too comfortable learning obvious old breaks.

We wanted it to learn the harder fresh-break boundary.

### Zone Weighting

This model also weighted a painful step zone:

```text
n_seen 140 to 220
```

Why:

Diagnostics showed a lot of weighted loss there.

Weighted loss means:

```text
This slice contributes a lot to the score damage.
```

So we told training:

```text
Pay extra attention to this zone.
```

That became one of our helpful late models.

---

## 11. Targeted Late Zone Model

Current active model:

```text
targeted_zone_l2_03
```

File:

```text
model_targeted_zone_l2_03.joblib
```

This model was another late-zone specialist.

It focused on:

```text
n_seen 140 to 220
```

But unlike the break-age model, it was more about the step zone itself.

The best current version used:

```text
l2_regularization = 0.03
```

Simple meaning:

```text
The model is slightly more regularized, so it is less twitchy.
```

This model barely beat the older targeted late model in our blend.

Score jump was tiny:

```text
0.584344 -> 0.584377
```

Tiny, but still real on our validation.

---

## 12. Fresh-Mid Specialist

Model:

```text
fresh_mid60_fast120
```

File:

```text
model_fresh_mid60_fast120.joblib
```

Where it is used:

```text
31 <= n_seen <= 60
```

Blend:

```text
60% shallow model
40% fresh-mid model
```

Why it exists:

The early-middle zone is awkward.

There are enough online points that the 93 features start mattering.

But not enough that breaks are easy.

So this specialist tries to help detect:

```text
new-ish breaks with moderate evidence
```

Important lesson:

The specialist alone was not amazing.

But blended with the shallow model, it helped.

This is common.

A specialist can be too narrow by itself, but useful as part of a blend.

---

## 13. The Shallow 93-Feature Model

Model:

```text
shallow_l2_03
```

File:

```text
model_depvar_shallow_l2_03.joblib
```

Where it is used:

```text
31 <= n_seen <= 115
```

Feature count:

```text
93
```

Why shallow?

Shallow means:

```text
less complex trees
```

Less complex trees can be better when:

```text
features are noisy
you want general patterns
you want less overfitting
```

This model became the stable middle backbone.

It is not flashy.

It is the dependable middle piece.

---

## 14. Step-Aware Blending

Step-aware blending means:

```text
Different time ranges use different models.
```

Current ranges:

```text
1-30:       original 20-feature model
31-60:      shallow + fresh-mid blend
61-115:     shallow model
116+:       break-age-zone + targeted-zone blend
```

Why these boundaries?

We tested many boundaries.

The model improved when we stopped treating every time step the same.

The final boundaries are not magic.

They are validation-tested choices.

They roughly mean:

```text
1-30: very little evidence
31-60: enough evidence for more features, still fresh
61-115: middle evidence
116+: late enough for late specialists
```

---

## 15. TS-AUC And Why Calibration Can Matter

TS-AUC ranks series within the same time step.

At step 50, it asks:

```text
Do broken series at step 50 have higher scores than unbroken series at step 50?
```

It does that across many time steps.

Then it averages.

Very important:

Inside one time step, calibration does not matter much if it preserves ranking.

But calibration matters after monotone.

Why?

Because monotone connects scores across time inside each series.

If a model gives an overly high score at step 20, monotone can carry that score into step 100.

So calibration changes future rankings indirectly.

That is why we tuned:

```text
shift
temperature
step boundaries
blend weights
postprocessing
```

The model is not just:

```text
rank at the current step
```

It is:

```text
rank now, after previous scores may have been locked in
```

---

## 16. Raw Logit Prediction Speed Cleanup

In `main.py`, we added:

```python
predict_score(model, row)
```

It uses:

```python
model._raw_predict(row)
```

then applies sigmoid manually.

Why:

It gives the same probability as:

```python
model.predict_proba(row)[0, 1]
```

But with slightly less overhead.

This does not change score.

It is a runtime cleanup.

The measured speed gain was small.

Main lesson:

```text
Runtime is mostly from feature generation and multiple model calls, not just predict_proba.
```

---

## 17. Resource Cleanup

Crunch uploads model files from the `resources` folder.

Before cleanup, we had extra unused models sitting there.

That made uploads bigger and messier.

Active resources now:

```text
model.joblib
model_depvar_shallow_l2_03.joblib
model_fresh_mid60_fast120.joblib
model_break_age_zone_tau10_amp4.joblib
model_targeted_zone_l2_03.joblib
```

Moved to backup:

```text
model_depvar_leaf100.joblib
model_early_base_80.joblib
model_fast_200.joblib
model_targeted_late_zone_w3.joblib
```

This does not change predictions.

It just keeps the submission package cleaner.

---

## 18. The Score Timeline

Here is the rough improvement story.

The exact numbers are local validation estimates.

They are not guaranteed cloud leaderboard numbers.

```text
Original base model:                         ~0.543
Monotone postprocessing:                     ~0.555
Distribution + V2 features:                  ~0.574
Step-aware blending:                         ~0.577
Calibration and safe switching:              ~0.578
Targeted late weighting:                     ~0.582
Break-age + late zone model:                 ~0.583
Fresh-mid blend polish:                      ~0.58334
Existing specialist late blend:              ~0.58401
Calibration/gate search:                     ~0.58434
Targeted zone l2 late model:                 ~0.584377
Fresh-after-5 monotone local patch:           0.584388
```

Biggest lesson:

```text
The easy gains came from monotone and better features.
The later gains became tiny because the system is now more optimized.
```

---

## 19. Experiments That Helped

### Monotone Postprocessing

Helped a lot.

Reason:

The target is "break has happened by now."

Once evidence appears, remembering it makes sense.

### Distribution Features

Helped.

Reason:

Breaks can change shape, tails, spread, and quantiles, not just the mean.

### V2 Variance And Dependence Features

Helped.

Reason:

They catch wobble changes and pattern changes.

### Step-Aware Blending

Helped.

Reason:

Early, middle, and late steps are different games.

### Calibration

Helped.

Reason:

Different models and time zones needed different score loudness.

### Break-Age Weighting

Helped.

Reason:

Fresh breaks were weak, so training needed to pay more attention to them.

### Targeted Late Zone Weighting

Helped.

Reason:

Diagnostics showed a painful weighted-loss area around `n_seen 140-220`.

### Fresh-Mid Specialist Blend

Helped a little.

Reason:

The early-middle zone needed a model that cared about fresh-ish breaks.

### Fresh-After-5 Monotone

Helped a tiny bit.

Reason:

The first 5 points can create fake spikes, so we stopped those first 5 from locking the whole future.

---

## 20. Experiments That Did Not Help

This part matters.

Failed experiments are not useless.

They tell us what not to waste time on.

### Dropping n_seen And log_n

Did not help.

Hypothesis:

Since TS-AUC ranks within each step, maybe `n_seen` does not directly help ranking.

Reality:

It still helped the model understand context and feature reliability.

Lesson:

```text
n_seen and log_n are context features, not direct break detectors.
Keep them.
```

### Broad CUSUM / LR Restart Features

Did not help.

Hypothesis:

Self-resetting CUSUM or likelihood-ratio windows might catch fresh breaks.

Reality:

The implementation did not improve validation.

Lesson:

```text
Not every theoretically nice detector helps this model.
```

### Recent Distribution Features

Did not help.

Hypothesis:

Recent-vs-previous distribution changes might catch fresh breaks.

Reality:

The version tested was worse and slow.

Lesson:

```text
Fresh-break features must be very careful not to add noise.
```

### Sequential Detector Features

Did not help.

Hypothesis:

Page-Hinkley or EWMA-style detectors might help.

Reality:

They were weaker than the existing feature set.

Lesson:

```text
The tree models already learned some of this from existing features.
```

### Late-Only Retraining

Mostly did not help.

Hypothesis:

If a model is only used late, train it only on late rows.

Reality:

It usually lost.

Lesson:

```text
Late models still benefit from seeing the full training distribution.
```

### Many Late Specialist Variants

Most did not help.

Some came very close.

Best tiny improvement was:

```text
targeted_zone_l2_03
```

Lesson:

```text
The late model is already near a local optimum.
Small regularization changes can matter, but huge changes usually hurt.
```

---

## 21. Why Runtime Became A Real Problem

Crunch runs inference one online point at a time.

For every point, our code:

1. Updates the detector.
2. Rebuilds features.
3. Builds a model input row.
4. Calls one or two models.
5. Calibrates.
6. Applies postprocessing.

Feature generation is expensive because it repeatedly computes things like:

```text
quantiles
autocorrelations
window stats
distribution counts
scans
sign changes
```

Local `crunch test` runtime:

```text
about 8 minutes 39 seconds for current local package
```

This passes locally.

But cloud runtime can be slower.

So runtime is now a real constraint.

This is why future upgrades should be careful.

A model that improves local TS-AUC but takes too long is not useful.

---

## 22. Current Cloud / Submission Situation

Uploaded:

```text
Submission #4
```

Message:

```text
v4 calibrated late l2 blend local 58.4377
```

Local-only after that:

```text
fresh-after-5 monotone
raw-logit prediction helper
resource cleanup
```

So:

```text
Submission #4 local estimate:      0.584377
Current local package estimate:    0.584388
```

The current local package has not been uploaded yet.

---

## 23. How The Current System Thinks At Inference Time

Imagine one series.

Historical period:

```text
This is the baseline normal world.
```

Online point 1 arrives.

The model asks:

```text
Only 1 point exists. Use original model. Do not monotone lock yet.
```

Online point 20 arrives.

The model asks:

```text
Still early. Use original model. Still raw if within first 5 only; otherwise monotone has started.
```

Online point 45 arrives.

The model asks:

```text
Now there is enough evidence for 93 features.
Use shallow + fresh-mid blend.
Calm the score down with mid calibration.
```

Online point 90 arrives.

The model asks:

```text
Use shallow 93-feature model.
Still calm the score down.
```

Online point 180 arrives.

The model asks:

```text
Late zone.
Use late specialists.
Blend break-age-zone model and targeted-zone-l2 model.
Sharpen score slightly.
Apply monotone memory.
```

That is the whole final machine.

---

## 24. The Most Important Mental Models

### Mental Model 1: Features Are Evidence

Each feature is a little witness.

It says something like:

```text
mean moved
variance changed
tails changed
pattern changed
enough data exists
```

The model combines those witnesses.

### Mental Model 2: n_seen Controls Trust

Same feature value can mean different things at different steps.

At step 5:

```text
weird value might be noise
```

At step 300:

```text
weird value is more believable
```

That is why `n_seen` and `log_n` stayed useful.

### Mental Model 3: TS-AUC Is Ranking, But Monotone Makes Time Matter

TS-AUC ranks within each step.

But monotone carries old scores forward.

So earlier score choices can affect later rankings.

That is why calibration and postprocessing matter.

### Mental Model 4: Specialists Help When The Game Changes

Early detection and late detection are not the same.

Fresh breaks and old breaks are not the same.

So specialists can help.

But too many specialists can overfit or slow down inference.

### Mental Model 5: Runtime Is Part Of The Model

In a competition like this, a model is not just:

```text
high score
```

It must also:

```text
finish before timeout
fit quota
run deterministically
upload cleanly
```

---

## 25. What To Learn Next

If you want to understand this project deeply, learn in this order:

1. Distribution features.
2. V2 variance/dependence features.
3. TS-AUC and why per-step ranking matters.
4. Monotone postprocessing.
5. Calibration with shift and temperature.
6. Step-aware model routing.
7. Break age and sample weighting.
8. Why some experiments failed.
9. Runtime and Crunch submission mechanics.

Do not try to memorize every file first.

Learn the story:

```text
What weakness did we find?
What change did we try?
Did it help?
Why did it help or fail?
```

That is how the project becomes understandable.

---

## 26. File Map

Current submission code:

```text
/Users/nathansun/Desktop/structural-break-real-time-guessing-guy/main.py
/Users/nathansun/Desktop/structural-break-real-time-guessing-guy/features.py
```

Current active model resources:

```text
/Users/nathansun/Desktop/structural-break-real-time-guessing-guy/resources
```

Experiment workspace:

```text
/Users/nathansun/Documents/Structural Break Proj
```

Important experiment scripts:

```text
experiment_distribution_features.py
experiment_fast_submission_models.py
experiment_feature_pruning_speed.py
experiment_step_aware_blending.py
experiment_step_boundary_search.py
experiment_step_calibration.py
experiment_targeted_late_weights.py
experiment_break_age_weights.py
experiment_fresh_mid_specialist.py
experiment_final_combo_polish.py
experiment_existing_specialist_blend_search.py
experiment_calibration_gate_search.py
experiment_late_specialist_variants.py
experiment_monotone_lock_variants_current.py
```

Diagnostics:

```text
diagnose_current_model_failures.py
diagnostics_current_model/
```

Local-only current handout:

```text
/Users/nathansun/Documents/Structural Break Proj/ADIA_After_20_Features_Handout.md
```

---

## 27. One-Sentence Version Of The Whole Post-20 System

We started with 20 basic features, added 48 distribution-shape features and 25 variance/dependence features, then built a step-aware ensemble that uses simple early logic, stronger 93-feature middle logic, late break-age specialists, calibration, and monotone memory so the model can rank broken series above unbroken series at each time step without timing out.

