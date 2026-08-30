import itertools
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata


RESEARCH = Path("/Users/nathansun/Desktop/adia-structural-break")
WORK = Path("/Users/nathansun/Documents/Structural Break Proj")
RESOURCES = Path("/Users/nathansun/Desktop/structural-break-real-time-guessing-guy/resources")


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
    ids = order_frame["id"].to_numpy()
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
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


def calibrate(pred, shift, temperature):
    p = np.clip(pred, 1e-6, 1.0 - 1e-6)
    return expit(logit(p) / temperature + shift)


def main():
    started = time.time()
    base = pd.read_parquet(RESEARCH / "data/train_features.parquet")
    dist = pd.read_parquet(WORK / "distribution_features.parquet")
    v2 = pd.read_parquet(WORK / "v2_extra_features.parquet")
    splits = pd.read_parquet(RESEARCH / "data/split_ids.parquet")

    original = joblib.load(RESEARCH / "model.joblib")
    base_cols = list(original.feature_names_in_)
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
    step = val["n_seen"].to_numpy()
    y = val["target"].to_numpy()
    score_fn = make_fast_ts_auc(step, y)
    mono = make_fast_monotone(val)

    models = {
        "original": (joblib.load(RESEARCH / "model.joblib"), base_cols),
        "shallow": (joblib.load(RESOURCES / "model_depvar_shallow_l2_03.joblib"), full_cols),
        "fresh_mid": (joblib.load(WORK / "fresh_mid60_fast120.joblib"), full_cols),
        "fast": (joblib.load(RESOURCES / "model_fast_200.joblib"), full_cols),
        "age_zone": (joblib.load(WORK / "break_age_age_zone_tau10_amp4.joblib"), full_cols),
        "zone_w3": (joblib.load(WORK / "targeted_late_zone_w3.joblib"), full_cols),
        "leaf": (joblib.load(RESOURCES / "model_depvar_leaf100.joblib"), full_cols),
    }
    preds = {}
    for name, (model, cols) in models.items():
        t0 = time.time()
        preds[name] = model.predict_proba(val[cols])[:, 1]
        print(f"predicted {name} seconds={time.time() - t0:.1f}", flush=True)

    late_weight_sets = []
    # Coarse simplex among fast, age_zone, and old zone_w3.
    for fast_w in np.arange(0.0, 0.51, 0.1):
        for age_w in np.arange(0.0, 1.01, 0.1):
            zone_w = 1.0 - fast_w - age_w
            if zone_w >= -1e-9:
                late_weight_sets.append((round(fast_w, 2), round(age_w, 2), round(zone_w, 2), 0.0))
    # A few leaf probes, because leaf was strong in far tail but slow.
    late_weight_sets.extend(
        [
            (0.2, 0.6, 0.0, 0.2),
            (0.2, 0.4, 0.2, 0.2),
            (0.1, 0.6, 0.1, 0.2),
            (0.0, 0.7, 0.0, 0.3),
            (0.0, 0.5, 0.2, 0.3),
        ]
    )

    results = []
    for upper in (55, 60, 65, 70):
        early_mid = (step > 30) & (step <= upper)
        late_mid = (step > upper) & (step <= 115)
        for mid_w in (0.35, 0.45, 0.55):
            raw_template = np.empty(len(val), dtype=np.float64)
            raw_template[step <= 30] = calibrate(preds["original"][step <= 30], 0.5, 1.0)
            mid_blend = (1.0 - mid_w) * preds["shallow"] + mid_w * preds["fresh_mid"]
            raw_template[early_mid] = calibrate(mid_blend[early_mid], -0.5, 1.5)
            raw_template[late_mid] = calibrate(preds["shallow"][late_mid], -0.5, 1.5)
            for weights in late_weight_sets:
                fast_w, age_w, zone_w, leaf_w = weights
                late = (
                    fast_w * preds["fast"]
                    + age_w * preds["age_zone"]
                    + zone_w * preds["zone_w3"]
                    + leaf_w * preds["leaf"]
                )
                raw = raw_template.copy()
                raw[step > 115] = late[step > 115]
                results.append((score_fn(mono(raw)), upper, mid_w, weights))

    results.sort(reverse=True, key=lambda item: item[0])
    print("top_existing_specialist_blends")
    for score, upper, mid_w, weights in results[:40]:
        print(f"score={score:.6f} upper={upper} mid_w={mid_w} late_weights={weights}", flush=True)
    print(f"elapsed_total={time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
