# Real-Time Structural Break Detection

This repository contains a CrunchDAO competition project for detecting structural breaks in streaming time series.

The project was built for the ADIA Lab Structural Break Challenge. Each series contains a historical reference period and an online period. The model must produce one score per online observation indicating whether a persistent structural break has occurred, without using future online points.

## Highlights

- Built leakage-safe streaming feature generation for 10,000 time series and 5.0M+ observations.
- Engineered 90+ online statistical features covering mean shifts, variance changes, distribution-shape drift, tail behavior, autocorrelation, and rolling change-point evidence.
- Implemented Time-Stratified AUC validation to evaluate per-step ranking quality.
- Trained a step-aware gradient-boosting ensemble with calibration and monotone score postprocessing.
- Deployed the model through CrunchDAO cloud inference.

## Results

- Initial local validation model: about `0.543` TS-AUC.
- Best local validation estimate: about `0.584` TS-AUC.
- CrunchDAO cloud evaluation: `57.04%`.

Local validation and cloud evaluation are intentionally reported separately because the hidden cloud distribution differed from the local validation split.

## Repository Structure

```text
submission/
    main.py                 # CrunchDAO train/infer entrypoints
    features.py             # Online feature generation
    requirements.txt        # Submission dependencies
    resources/              # Trained joblib model artifacts

experiments/
    *.py                    # Local experiment and diagnostic scripts

docs/
    *.md                    # Study notes, project handouts, resume recap
```

## Notes

The original competition data is not included in this repository.

Some experiment scripts contain local path constants from the original development machine. To rerun them, update the path constants near the top of each script:

```python
RESEARCH = Path("...")
WORK = Path("...")
RESOURCES = Path("...")
```

The submission folder is the cleanest starting point for understanding the final deployed pipeline.

## Main Techniques

- Online feature engineering
- Change-point statistics
- CUSUM and MOSUM-style features
- Quantile and empirical CDF features
- Variance and dependence features
- Gradient boosting
- Step-aware ensembling
- Score calibration
- Monotone postprocessing
- Runtime-aware cloud deployment

