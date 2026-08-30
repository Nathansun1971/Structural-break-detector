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


def build_raw(step, preds, config):
    upper, mid_w, mid_shift, mid_temp = config["mid"]
    age_w, old_w, l2_w, late_shift, late_temp = config["late"]
    early_shift, early_temp = config["early"]

    raw = np.empty(len(step), dtype=np.float64)
    early = step <= 30
    mid_early = (step > 30) & (step <= upper)
    mid_late = (step > upper) & (step <= 115)
    late = step > 115

    raw[early] = calibrate(preds["original"][early], early_shift, early_temp)
    mid_blend = (1.0 - mid_w) * preds["shallow"] + mid_w * preds["fresh_mid"]
    raw[mid_early] = calibrate(mid_blend[mid_early], mid_shift, mid_temp)
    raw[mid_late] = calibrate(preds["shallow"][mid_late], mid_shift, mid_temp)
    late_blend = (
        age_w * preds["age_zone"]
        + old_w * preds["targeted_old"]
        + l2_w * preds["targeted_l2"]
    )
    raw[late] = calibrate(late_blend[late], late_shift, late_temp)
    return raw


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
        "original": (original, base_cols),
        "shallow": (joblib.load(RESOURCES / "model_depvar_shallow_l2_03.joblib"), full_cols),
        "fresh_mid": (joblib.load(WORK / "fresh_mid60_fast120.joblib"), full_cols),
        "age_zone": (joblib.load(WORK / "break_age_age_zone_tau10_amp4.joblib"), full_cols),
        "targeted_old": (joblib.load(WORK / "targeted_late_zone_w3.joblib"), full_cols),
        "targeted_l2": (joblib.load(WORK / "late_variant_targeted_zone_l2_03.joblib"), full_cols),
    }
    preds = {}
    for name, (model, cols) in models.items():
        t0 = time.time()
        preds[name] = model.predict_proba(val[cols])[:, 1]
        print(f"predicted {name} seconds={time.time() - t0:.1f}", flush=True)

    submitted = {
        "early": (0.5, 1.0),
        "mid": (60, 0.4, -0.85, 1.85),
        "late": (0.6, 0.0, 0.4, 0.0, 0.9),
    }
    print(f"baseline_submitted={score_fn(mono(build_raw(step, preds, submitted))):.6f}", flush=True)

    late_weight_sets = []
    for age_w in np.arange(0.35, 0.81, 0.05):
        for old_w in np.arange(0.0, 0.46, 0.05):
            l2_w = 1.0 - age_w - old_w
            if l2_w >= -1e-9:
                late_weight_sets.append((round(float(age_w), 2), round(float(old_w), 2), round(float(l2_w), 2)))

    results = []
    for upper in (55, 60, 65):
        for mid_w in (0.3, 0.35, 0.4, 0.45, 0.5):
            for mid_shift in (-0.95, -0.85, -0.75):
                for mid_temp in (1.75, 1.85, 1.95):
                    for age_w, old_w, l2_w in late_weight_sets:
                        for late_shift in (-0.1, 0.0, 0.1):
                            for late_temp in (0.8, 0.9, 1.0):
                                config = {
                                    "early": (0.5, 1.0),
                                    "mid": (upper, mid_w, mid_shift, mid_temp),
                                    "late": (age_w, old_w, l2_w, late_shift, late_temp),
                                }
                                score = score_fn(mono(build_raw(step, preds, config)))
                                results.append((score, config))

    results.sort(reverse=True, key=lambda item: item[0])
    print("top_submitted_stack_blends", flush=True)
    for score, config in results[:40]:
        print(f"score={score:.6f} config={config}", flush=True)
    print(f"best={results[0]}", flush=True)
    print(f"elapsed_total={time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
