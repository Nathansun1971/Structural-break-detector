import itertools
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score


RESEARCH = Path("/Users/nathansun/Desktop/adia-structural-break")
WORK = Path("/Users/nathansun/Documents/Structural Break Proj")
SUBMISSION_RESOURCES = Path("/Users/nathansun/Desktop/structural-break-real-time-guessing-guy/resources")
SPECIALISTS = WORK / "specialist_models"


def ts_auc(step, y_true, y_score):
    df = pd.DataFrame({"step": np.asarray(step), "y": np.asarray(y_true), "s": np.asarray(y_score)})
    aucs = []
    weights = []
    for _, g in df.groupby("step", sort=False):
        n_pos = int(g["y"].sum())
        n_neg = len(g) - n_pos
        if n_pos == 0 or n_neg == 0:
            continue
        aucs.append(roc_auc_score(g["y"], g["s"]))
        weights.append(n_pos * n_neg)
    return float(np.average(aucs, weights=weights))


def make_fast_ts_auc(step, y_true):
    groups = []
    step = np.asarray(step)
    y_true = np.asarray(y_true)
    for value in np.unique(step):
        idx = np.flatnonzero(step == value)
        y = y_true[idx].astype(bool)
        n_pos = int(y.sum())
        n_neg = len(y) - n_pos
        if n_pos and n_neg:
            groups.append((idx, y, n_pos, n_neg, n_pos * n_neg))
    total_weight = sum(item[4] for item in groups)

    def score(y_score):
        weighted = 0.0
        for idx, y, n_pos, n_neg, weight in groups:
            ranks = rankdata(y_score[idx], method="average")
            pos_rank_sum = ranks[y].sum()
            auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
            weighted += auc * weight
        return float(weighted / total_weight)

    return score


def make_fast_monotone(frame):
    order_frame = frame[["id", "n_seen"]].copy()
    order_frame["_pos"] = np.arange(len(frame))
    order_frame = order_frame.sort_values(["id", "n_seen"])
    order = order_frame["_pos"].to_numpy()
    ids_sorted = order_frame["id"].to_numpy()
    starts = np.r_[0, np.flatnonzero(ids_sorted[1:] != ids_sorted[:-1]) + 1]
    ends = np.r_[starts[1:], len(order)]

    def transform(score):
        sorted_score = np.asarray(score)[order].copy()
        for start, end in zip(starts, ends):
            sorted_score[start:end] = np.maximum.accumulate(sorted_score[start:end])
        out = np.empty_like(sorted_score)
        out[order] = sorted_score
        return out

    return transform


def get_depvar_cols(columns):
    variance = [c for c in columns if c.startswith(("var_", "std_ratio_"))]
    autocorr = [c for c in columns if c.startswith("acf")]
    sign_change = [c for c in columns if c.startswith("sign_change")]
    return sorted(set(variance + autocorr + sign_change))


def apply_logit_shift(pred, shift=0.0, temp=1.0):
    p = np.clip(pred, 1e-6, 1.0 - 1e-6)
    return expit(logit(p) / temp + shift)


def main():
    started = time.time()
    base = pd.read_parquet(RESEARCH / "data/train_features.parquet")
    dist = pd.read_parquet(WORK / "distribution_features.parquet")
    v2 = pd.read_parquet(WORK / "v2_extra_features.parquet")
    splits = pd.read_parquet(RESEARCH / "data/split_ids.parquet")

    old_model = joblib.load(RESEARCH / "model.joblib")
    base_cols = list(old_model.feature_names_in_)
    dist_cols = [f"dist__{c}" for c in dist.columns]
    depvar_cols = [f"v2__{c}" for c in get_depvar_cols(v2.columns)]
    full_cols = base_cols + dist_cols + depvar_cols

    df = pd.concat(
        [
            base.reset_index(drop=True),
            dist.add_prefix("dist__").reset_index(drop=True),
            v2.add_prefix("v2__").reset_index(drop=True),
        ],
        axis=1,
    ).merge(splits, on="id", how="inner")
    val = df[df["split"] == "val"].copy()
    y_val = val["target"].to_numpy()
    step_val = val["n_seen"].to_numpy()
    fast_score = make_fast_ts_auc(step_val, y_val)
    mono = make_fast_monotone(val)

    models = {
        "original_base": (joblib.load(RESEARCH / "model.joblib"), base_cols),
        "early_base_80": (joblib.load(SPECIALISTS / "early_base_80.joblib"), base_cols),
        "shallow": (joblib.load(SUBMISSION_RESOURCES / "model_depvar_shallow_l2_03.joblib"), full_cols),
        "fast": (joblib.load(SUBMISSION_RESOURCES / "model_fast_200.joblib"), full_cols),
        "leaf": (joblib.load(SUBMISSION_RESOURCES / "model_depvar_leaf100.joblib"), full_cols),
    }
    preds = {}
    for name, (model, cols) in models.items():
        t0 = time.time()
        preds[name] = model.predict_proba(val[cols])[:, 1]
        print(
            f"model {name} raw={ts_auc(step_val, y_val, preds[name]):.6f} "
            f"mono={ts_auc(step_val, y_val, mono(preds[name])):.6f} seconds={time.time() - t0:.1f}",
            flush=True,
        )

    recipes = {
        "safe_specialist": ((30, 115, None), ("early_base_80", "shallow", "fast")),
        "safe_original": ((30, 115, None), ("original_base", "shallow", "fast")),
        "leaf_best": ((30, 115, 350), ("original_base", "shallow", "fast", "leaf")),
        "leaf_specialist": ((30, 115, 350), ("early_base_80", "shallow", "fast", "leaf")),
    }
    shift_grid = [-1.5, -1.0, -0.5, 0.0, 0.5]
    temp_grid = [0.8, 1.0, 1.25, 1.5]
    results = []
    for label, (edges, choices) in recipes.items():
        a, b, c = edges
        if c is None:
            masks = [
                step_val <= a,
                (step_val > a) & (step_val <= b),
                step_val > b,
            ]
        else:
            masks = [
                step_val <= a,
                (step_val > a) & (step_val <= b),
                (step_val > b) & (step_val <= c),
                step_val > c,
            ]

        base_switched = np.empty(len(val), dtype=np.float64)
        for mask, choice in zip(masks, choices):
            base_switched[mask] = preds[choice][mask]
        base_score = fast_score(mono(base_switched))
        print(f"recipe {label} base_score={base_score:.6f}", flush=True)
        results.append((base_score, label, "base", None))

        # Calibrate early and mid only; late is the anchor. Positive monotonic
        # transforms preserve within-step ranking before monotone, but change
        # how much earlier scores can dominate later scores after cummax.
        for early_shift, mid_shift, early_temp, mid_temp in itertools.product(
            shift_grid, shift_grid, temp_grid, temp_grid
        ):
            switched = np.empty(len(val), dtype=np.float64)
            switched[masks[0]] = apply_logit_shift(preds[choices[0]][masks[0]], early_shift, early_temp)
            switched[masks[1]] = apply_logit_shift(preds[choices[1]][masks[1]], mid_shift, mid_temp)
            for mask, choice in zip(masks[2:], choices[2:]):
                switched[mask] = preds[choice][mask]
            score = fast_score(mono(switched))
            results.append((score, label, "shift_temp", (early_shift, mid_shift, early_temp, mid_temp)))

    results.sort(reverse=True, key=lambda item: item[0])
    print("top_calibrations")
    for score, label, kind, params in results[:30]:
        print(f"score={score:.6f} label={label} kind={kind} params={params}", flush=True)
    print(f"elapsed_total {time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
