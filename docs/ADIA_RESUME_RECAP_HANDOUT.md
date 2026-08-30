# ADIA Structural Break Competition: Resume Recap Handout

This handout is for turning the ADIA / CrunchDAO project into a strong resume story.

It is not meant to explain every tiny experiment.

It is meant to answer:

```text
What was the project?
What did I build?
Why was it hard?
What technical skills did it show?
What should I put on my resume?
How do I talk about it in interviews?
```

---

## 1. One-Sentence Summary

Built and deployed a real-time machine learning pipeline for detecting structural breaks in streaming time series, using online statistical features, custom TS-AUC validation, gradient-boosting models, step-aware ensembling, calibration, and CrunchDAO cloud submission.

---

## 2. Plain-English Project Summary

The competition gave many time series.

Each time series had two parts:

```text
historical data = normal/reference period
online data = new points arriving one at a time
```

At every new online point, the model had to answer:

```text
Has a permanent structural break already happened?
```

A structural break means the behavior of the time series changed.

That change could be:

- the average moved
- the variance changed
- the data became more or less noisy
- the distribution shape changed
- the tails became weird
- nearby points started relating differently
- the pattern changed in some other persistent way

The model had to output one score per online point:

```text
0 = probably no break
1 = probably break already happened
```

The hard part was that the model had to work in real time.

At step 50, it could only use:

```text
historical data
online points 1 through 50
```

It could not look at:

```text
online point 51 or later
```

That is called avoiding future leakage.

---

## 3. What You Personally Built

You built the full pipeline around the competition problem.

Main pieces:

1. Streaming feature generator.
2. Custom local validation metric.
3. Baseline gradient-boosting classifier.
4. Expanded feature set for different break types.
5. Multiple model variants and experiments.
6. Step-aware model routing.
7. Score calibration.
8. Monotone postprocessing.
9. Runtime-aware CrunchDAO submission package.
10. Cloud deployment and result analysis.

This was not just training a model in a notebook.

It was closer to a real ML system:

```text
data -> streaming features -> model -> postprocessing -> validation -> deployment -> cloud score
```

---

## 4. Scale Of The Project

The dataset involved:

```text
10,000 time series
5.0M+ observations
one prediction per online observation
```

This scale matters for a resume because it shows the project was not a tiny toy example.

You had to think about:

- speed
- memory
- generated feature tables
- parquet data
- repeatable validation
- deployment runtime
- cloud constraints

---

## 5. The Metric You Implemented: TS-AUC

The competition used Time-Stratified AUC.

Regular AUC asks:

```text
Do positive examples get higher scores than negative examples?
```

TS-AUC does that separately at each online step.

Example:

```text
At step 10:
    compare broken vs unbroken series at step 10

At step 50:
    compare broken vs unbroken series at step 50

At step 200:
    compare broken vs unbroken series at step 200
```

Then it averages those step-level AUCs.

Why this mattered:

```text
The model was judged by ranking quality at each time step, not just one final prediction.
```

You implemented local TS-AUC scoring so experiments could be tested before submission.

Resume translation:

```text
Implemented custom Time-Stratified AUC validation to evaluate per-step ranking quality for streaming predictions.
```

---

## 6. Why The Problem Was Hard

The hard part was not just classification.

It was classification under real-time constraints.

The model had to detect breaks when:

- maybe only 1-5 post-break points existed
- the break might not affect the mean
- the change might be hidden in variance or distribution shape
- the model could not use future data
- the metric cared about ranking at every time step
- cloud runtime could timeout

This is why the project was more interesting than a normal tabular Kaggle model.

---

## 7. The First Model

The first real model used about 20 streaming features.

These features compared the online data seen so far against the historical baseline.

Examples:

- `n_seen`: how many online points have arrived
- `mean_diff`: how much the online mean differs from history
- `std_ratio`: whether online data is more or less noisy
- `cusum_max`: whether small mean shifts accumulate over time
- `mosum_20` / `mosum_50`: recent-window mean shifts
- `acf1_diff`: whether point-to-point dependence changed
- `frac_tail_2` / `frac_tail_3`: whether extreme values appeared
- `scan_max_t`: strongest rolling mean-shift evidence
- `scan_max_logvar`: strongest rolling variance-shift evidence

This first model reached about:

```text
0.543 local TS-AUC
```

Resume translation:

```text
Engineered 20 streaming statistical features using historical baselines, rolling windows, CUSUM/MOSUM statistics, tail frequencies, and variance scans.
```

---

## 8. Feature Expansion

After the first model, you expanded the feature set.

The stronger models used:

```text
20 base features
+ 48 distribution features
+ 25 variance/dependence features
= 93 total features
```

The goal was to detect more kinds of structural breaks.

The first features mostly asked:

```text
Did basic statistics move?
```

The expanded features asked:

```text
Did the whole shape or behavior of the data change?
```

---

## 9. Distribution Features

Distribution means the full pattern of values.

Not just:

```text
What is the average?
```

But also:

```text
Are values spread differently?
Are more points unusually high?
Are more points unusually low?
Did the middle move?
Did the tails change?
Did the quantiles shift?
```

You added distribution features over multiple windows:

```text
20, 50, 100, 200
```

These included:

- KS-style distribution mismatch
- CDF shifts
- median shift
- IQR ratio
- wide-range ratio
- quantile asymmetry
- quantile distance
- decile bucket mismatch

Resume translation:

```text
Expanded the feature set with quantile, CDF, KS-style, IQR, and tail-distribution features to detect non-mean structural breaks.
```

---

## 10. Variance And Dependence Features

Some breaks do not move the average.

Instead, they change:

```text
how noisy the series is
how points relate to previous points
how often signs flip
how variance changes across recent windows
```

You added features for:

- variance shifts
- standard deviation ratios
- autocorrelation changes
- sign-change rates
- recent-vs-previous window comparisons

Resume translation:

```text
Added variance and dependence features including rolling variance statistics, autocorrelation shifts, sign-change rates, and recent-vs-previous window comparisons.
```

---

## 11. Model Family

The main model family was:

```text
HistGradientBoostingClassifier
```

This is a tree-based gradient boosting model from scikit-learn.

Why it made sense:

- handles tabular features well
- works with nonlinear feature interactions
- trains reasonably fast
- can be saved with `joblib`
- can run inside a CrunchDAO submission

You trained multiple variants with different:

- feature sets
- max iterations
- learning rates
- tree depth / leaf constraints
- regularization
- sample weights
- step zones

Resume translation:

```text
Trained gradient-boosting classifiers over streaming statistical features and tuned model capacity, regularization, and sample weighting for time-series break detection.
```

---

## 12. Step-Aware Modeling

A major lesson was that the same model should not necessarily handle every online step.

Early steps are different from late steps.

At step 5:

```text
very little evidence exists
```

At step 500:

```text
lots of evidence exists
```

So you built a step-aware system.

The final approach used different behavior for:

```text
early steps
middle steps
late steps
```

This mattered because the model needed to treat fresh breaks and old breaks differently.

Resume translation:

```text
Built a step-aware ensemble that routed predictions across early, middle, and late online regimes to account for changing evidence availability.
```

---

## 13. Calibration

Different models produced scores on different scales.

One model might be too confident.

Another might be too quiet.

You used calibration with:

```text
shift
temperature
```

Plain-English meaning:

```text
shift = move scores louder or quieter
temperature = make scores sharper or smoother
```

This was important because postprocessing could carry high scores forward.

Resume translation:

```text
Applied logit-based score calibration across model regimes to stabilize ranking behavior under monotone postprocessing.
```

---

## 14. Monotone Postprocessing

The target was:

```text
Has a break happened by now?
```

Once a break has happened, it remains true.

So you added monotone postprocessing:

```text
score at current step = max(score so far, current score)
```

This helped because the model remembered strong past evidence.

You later adjusted it so the first few noisy points did not permanently lock in bad scores.

Resume translation:

```text
Designed monotone score postprocessing to preserve accumulated break evidence while avoiding early false-positive lock-in.
```

---

## 15. Deployment

You packaged the model for CrunchDAO.

The submission had:

```text
main.py
features.py
requirements.txt
resources/*.joblib
```

The deployed code had to:

1. Load trained models.
2. Receive online data streams.
3. Update features one point at a time.
4. Generate one score per observation.
5. Finish within cloud runtime limits.

This is important because it shows deployment, not just experimentation.

Resume translation:

```text
Packaged and deployed the model as a CrunchDAO streaming inference pipeline using pre-trained joblib artifacts and O(1)-style online feature updates.
```

---

## 16. Results

Honest result summary:

```text
First strong local model:      ~0.543 TS-AUC
Best local validation model:   ~0.584 TS-AUC
Cloud evaluation result:       57.04%
Approximate placement:         around top 2% if ranked near 158 / 8000 submissions
```

Important wording:

```text
Use "local TS-AUC" for local validation results.
Use "cloud evaluation" for actual platform score.
Do not imply the 0.584 local score was the cloud score.
```

Best honest resume phrasing:

```text
improving local TS-AUC from 0.543 to 0.584 and achieving 57.04% in CrunchDAO cloud evaluation
```

If you want to mention rank:

```text
placing roughly top 2% among 8,000+ submissions
```

Only use the rank if you are confident it was accurate for the final leaderboard/snapshot.

---

## 17. Strong Resume Bullet Version

Use this if you want a polished resume entry:

```text
ADIA Lab Structural Break Competition (CrunchDAO) | Python, NumPy, scikit-learn, pandas, joblib, Parquet
• Built a real-time structural-break detection pipeline across 10,000 time series and 5.0M+ observations, producing one streaming prediction per online data point without future leakage
• Engineered 90+ online statistical features covering mean shifts, variance changes, distribution-shape drift, tail behavior, autocorrelation, and rolling change-point evidence
• Implemented custom Time-Stratified AUC validation and series-level diagnostics to evaluate per-step ranking quality across early, middle, and late break regimes
• Trained and deployed a step-aware gradient-boosting ensemble with calibrated score routing and monotone postprocessing, improving local TS-AUC from 0.543 to 0.584 and achieving 57.04% in cloud evaluation
```

---

## 18. More Conservative Resume Version

Use this if you want to avoid sounding too competition-score-heavy:

```text
ADIA Lab Structural Break Competition (CrunchDAO) | Python, NumPy, scikit-learn, pandas, joblib, Parquet
• Developed a streaming ML pipeline for real-time structural break detection across 10,000 time series and 5.0M+ observations
• Engineered 90+ leakage-safe online features spanning rolling change-point statistics, quantile shifts, variance changes, tail behavior, and autocorrelation drift
• Implemented Time-Stratified AUC scoring and validation diagnostics to analyze ranking performance by online step and break age
• Deployed a calibrated gradient-boosting ensemble to CrunchDAO cloud infrastructure, achieving 57.04% TS-AUC in live evaluation
```

---

## 19. More Technical Resume Version

Use this for quant/ML roles:

```text
ADIA Lab Structural Break Competition (CrunchDAO) | Python, NumPy, scikit-learn, pandas, joblib, Parquet
• Built leakage-safe online feature generation for 10,000 streaming time series, using historical reference windows and prefix-only updates for one-score-per-observation inference
• Engineered 90+ statistical features including CUSUM/MOSUM scans, rolling t-statistics, variance log-ratio scans, empirical CDF shifts, quantile distances, tail frequencies, autocorrelation shifts, and sign-change rates
• Implemented Time-Stratified AUC validation with per-step and break-age diagnostics to identify weak regimes and guide model routing
• Trained a calibrated, step-aware HistGradientBoosting ensemble with monotone score memory, improving local TS-AUC from 0.543 to 0.584 and deploying successfully to CrunchDAO cloud evaluation
```

---

## 20. One-Line Resume Version

Use this if you only have one line:

```text
Built and deployed a real-time structural-break detection system for 10,000 time series, engineering 90+ leakage-safe streaming features and a calibrated gradient-boosting ensemble that reached 57.04% TS-AUC in CrunchDAO cloud evaluation.
```

---

## 21. Interview Explanation

If someone asks:

```text
Tell me about this project.
```

Say:

```text
This was a real-time time-series classification challenge. Each series had a historical reference period and then an online period arriving one point at a time. At each online point, I had to predict whether a permanent structural break had already occurred, without using any future online data.

I started with a basic set of streaming statistical features, then expanded the model to detect more subtle break types like variance shifts, distribution-shape changes, tail changes, and autocorrelation shifts. I implemented the competition's Time-Stratified AUC metric locally, which scores ranking quality at each online step, and used that to guide experiments.

The final system used a step-aware gradient-boosting ensemble with calibration and monotone postprocessing, because early, middle, and late detection behave differently. I packaged the solution for CrunchDAO cloud inference and improved local validation from about 0.543 to 0.584 TS-AUC, with a 57.04% cloud score.
```

---

## 22. If They Ask Why Not Deep Learning

Say:

```text
I considered neural sequence models, but for this competition the strongest practical baseline was a tabular system built on leakage-safe online statistical features. The challenge had strict streaming constraints, limited runtime, and a ranking metric, so feature-engineered gradient boosting was a strong fit. I would treat deep learning as a challenger approach, not automatically assume it would beat the statistical pipeline.
```

This answer sounds mature because it shows you understand model choice.

You are not just picking deep learning because it sounds cool.

---

## 23. If They Ask What You Learned

Good answer:

```text
I learned that validation design matters as much as modeling. Locally, the model reached around 0.584 TS-AUC, but the cloud score was lower, around 57.04%, which showed that my validation split was somewhat optimistic. That taught me to build more robust series-level validation and to be careful with small local improvements.
```

This is a strong answer because it shows honesty and real ML maturity.

---

## 24. Skills This Project Shows

Technical skills:

- Python
- NumPy
- pandas
- scikit-learn
- parquet data workflows
- joblib model serialization
- time-series feature engineering
- online/streaming inference
- change-point detection ideas
- custom metric implementation
- gradient boosting
- model calibration
- ensembling
- validation diagnostics
- cloud submission/deployment

ML judgment skills:

- preventing future leakage
- building series-level validation
- diagnosing weak slices
- balancing score vs runtime
- distinguishing local validation from hidden test performance
- knowing when added complexity is not worth it

---

## 25. Best Final Resume Entry

This is the version I recommend using:

```text
ADIA Lab Structural Break Competition (CrunchDAO) | Python, NumPy, scikit-learn, pandas, joblib, Parquet
• Built a real-time structural-break detection pipeline across 10,000 time series and 5.0M+ observations, producing one streaming prediction per online data point without future leakage
• Engineered 90+ leakage-safe online features covering CUSUM/MOSUM statistics, rolling scans, quantile shifts, variance changes, tail behavior, and autocorrelation drift
• Implemented Time-Stratified AUC validation and diagnostic slicing by online step and break age to measure ranking quality across detection regimes
• Trained and deployed a calibrated step-aware gradient-boosting ensemble with monotone score memory, improving local TS-AUC from 0.543 to 0.584 and achieving 57.04% in CrunchDAO cloud evaluation
```

If space is tight, remove the third bullet first.

If you want to emphasize placement, change the final bullet to:

```text
• Trained and deployed a calibrated step-aware gradient-boosting ensemble with monotone score memory, achieving 57.04% cloud TS-AUC and placing roughly top 2% among 8,000+ submissions
```

Only use that version if you are comfortable defending the rank.

