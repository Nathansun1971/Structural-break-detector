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


def transform(pred, shift, temp):
    p = np.clip(pred, 1e-6, 1.0 - 1e-6)
    return expit(logit(p) / temp + shift)


def main():
    started = time.time()
    base = pd.read_parquet(RESEARCH / "data/train_features.parquet")
    dist = pd.read_parquet(WORK / "distribution_features.parquet")
    v2 = pd.read_parquet(WORK / "v2_extra_features.parquet")
    splits = pd.read_parquet(RESEARCH / "data/split_ids.parquet")

    original_model = joblib.load(RESEARCH / "model.joblib")
    base_cols = list(original_model.feature_names_in_)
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
    step = val["n_seen"].to_numpy()
    score_fn = make_fast_ts_auc(step, y_val)
    mono = make_fast_monotone(val)

    models = {
        "original": (original_model, base_cols),
        "early80": (joblib.load(SPECIALISTS / "early_base_80.joblib"), base_cols),
        "shallow": (joblib.load(SUBMISSION_RESOURCES / "model_depvar_shallow_l2_03.joblib"), full_cols),
        "fast": (joblib.load(SUBMISSION_RESOURCES / "model_fast_200.joblib"), full_cols),
    }
    preds = {}
    for name, (model, cols) in models.items():
        t0 = time.time()
        preds[name] = model.predict_proba(val[cols])[:, 1]
        print(f"pred {name} seconds={time.time() - t0:.1f}", flush=True)

    edge_grid = list(itertools.product([30, 35], [115, 130]))
    recipes = [
        ("specialist", "early80", "shallow", "fast"),
        ("original", "original", "shallow", "fast"),
        ("all_fast_mid", "early80", "fast", "fast"),
    ]
    shift_grid = [-0.5, 0.0, 0.5]
    temp_grid = [0.8, 1.0, 1.5]
    results = []

    for label, early_name, mid_name, late_name in recipes:
        for a, b in edge_grid:
            if a >= b:
                continue
            early_mask = step <= a
            mid_mask = (step > a) & (step <= b)
            late_mask = step > b

            raw = np.empty(len(val), dtype=np.float64)
            raw[early_mask] = preds[early_name][early_mask]
            raw[mid_mask] = preds[mid_name][mid_mask]
            raw[late_mask] = preds[late_name][late_mask]
            base_score = score_fn(mono(raw))
            results.append((base_score, label, a, b, "base", None))

            for es, ms, et, mt in itertools.product(shift_grid, shift_grid, temp_grid, temp_grid):
                switched = np.empty(len(val), dtype=np.float64)
                switched[early_mask] = transform(preds[early_name][early_mask], es, et)
                switched[mid_mask] = transform(preds[mid_name][mid_mask], ms, mt)
                switched[late_mask] = preds[late_name][late_mask]
                results.append((score_fn(mono(switched)), label, a, b, "cal", (es, ms, et, mt)))

    results.sort(reverse=True, key=lambda item: item[0])
    print("top_safe")
    for score, label, a, b, kind, params in results[:40]:
        print(f"score={score:.6f} label={label} edges=({a},{b}) kind={kind} params={params}", flush=True)
    print(f"elapsed_total {time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
