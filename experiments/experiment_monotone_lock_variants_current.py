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


def get_depvar_cols(columns):
    variance = [c for c in columns if c.startswith(("var_", "std_ratio_"))]
    autocorr = [c for c in columns if c.startswith("acf")]
    sign_change = [c for c in columns if c.startswith("sign_change")]
    return sorted(set(variance + autocorr + sign_change))


def calibrate(pred, shift, temperature):
    p = np.clip(pred, 1e-6, 1.0 - 1e-6)
    return expit(logit(p) / temperature + shift)


def monotone_variant(frame, raw, mode, threshold=0, decay=1.0):
    order_frame = frame[["id", "n_seen"]].copy()
    order_frame["_pos"] = np.arange(len(frame))
    order_frame = order_frame.sort_values(["id", "n_seen"])
    out = np.empty(len(frame), dtype=np.float64)

    for _, group in order_frame.groupby("id", sort=False):
        pos = group["_pos"].to_numpy()
        steps = group["n_seen"].to_numpy()
        values = raw[pos]
        current = 0.0
        local = np.empty(len(values), dtype=np.float64)
        for i, (step, value) in enumerate(zip(steps, values)):
            value = float(value)
            if mode == "full":
                current = max(value, current * decay)
                local[i] = current
            elif mode == "raw_until_then_carry":
                current = max(value, current * decay)
                local[i] = value if step <= threshold else current
            elif mode == "raw_until_then_fresh":
                if step <= threshold:
                    local[i] = value
                else:
                    if i == 0 or steps[i - 1] <= threshold:
                        current = 0.0
                    current = max(value, current * decay)
                    local[i] = current
            elif mode == "raw_until_then_max_raw_threshold":
                if step <= threshold:
                    local[i] = value
                    current = max(current, value)
                else:
                    current = max(value, current * decay)
                    local[i] = current
            else:
                raise ValueError(mode)
        out[pos] = local
    return out


def slice_score(score_fn_factory, frame, score, mask):
    sub = frame.loc[mask]
    if sub.empty or sub["target"].nunique() < 2:
        return np.nan
    return score_fn_factory(sub["n_seen"].to_numpy(), sub["target"].to_numpy())(score[mask])


def make_current_raw(val, preds, step):
    raw = np.empty(len(val), dtype=np.float64)
    early = step <= 30
    mid_early = (step > 30) & (step <= 60)
    mid_late = (step > 60) & (step <= 115)
    late = step > 115

    raw[early] = calibrate(preds["original"][early], 0.5, 1.0)
    mid_blend = 0.6 * preds["shallow"] + 0.4 * preds["fresh_mid"]
    raw[mid_early] = calibrate(mid_blend[mid_early], -0.85, 1.85)
    raw[mid_late] = calibrate(preds["shallow"][mid_late], -0.85, 1.85)
    late_blend = 0.6 * preds["age_zone"] + 0.4 * preds["targeted_l2"]
    raw[late] = calibrate(late_blend[late], 0.0, 0.9)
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

    models = {
        "original": (original, base_cols),
        "shallow": (joblib.load(RESOURCES / "model_depvar_shallow_l2_03.joblib"), full_cols),
        "fresh_mid": (joblib.load(WORK / "fresh_mid60_fast120.joblib"), full_cols),
        "age_zone": (joblib.load(WORK / "break_age_age_zone_tau10_amp4.joblib"), full_cols),
        "targeted_l2": (joblib.load(WORK / "late_variant_targeted_zone_l2_03.joblib"), full_cols),
    }
    preds = {name: model.predict_proba(val[cols])[:, 1] for name, (model, cols) in models.items()}
    raw = make_current_raw(val, preds, step)

    first_break = (
        val.loc[val["target"] == 1]
        .groupby("id")["n_seen"]
        .min()
        .rename("break_step")
    )
    diag = val[["id", "n_seen", "target"]].merge(first_break, on="id", how="left")
    diag["break_age"] = diag["n_seen"] - diag["break_step"]
    diag.loc[diag["target"] == 0, "break_age"] = np.nan
    age = diag["break_age"].to_numpy()
    target = diag["target"].to_numpy()

    rows = []
    variants = [("raw", "raw", 0, 1.0)]
    for decay in (1.0, 0.9995, 0.999):
        variants.append((f"full_decay{decay}", "full", 0, decay))
    for threshold in (5, 10, 15, 20, 30, 45, 60):
        variants.append((f"carry_after_{threshold}", "raw_until_then_carry", threshold, 1.0))
        variants.append((f"fresh_after_{threshold}", "raw_until_then_fresh", threshold, 1.0))
        variants.append((f"thresholdmax_after_{threshold}", "raw_until_then_max_raw_threshold", threshold, 1.0))

    for name, mode, threshold, decay in variants:
        if mode == "raw":
            score = raw
        else:
            score = monotone_variant(val, raw, mode, threshold, decay)
        overall = score_fn(score)
        age_0_5 = slice_score(
            make_fast_ts_auc,
            diag,
            score,
            ((target == 1) & (age >= 0) & (age <= 5)) | (target == 0),
        )
        age_6_20 = slice_score(
            make_fast_ts_auc,
            diag,
            score,
            ((target == 1) & (age > 5) & (age <= 20)) | (target == 0),
        )
        step_1_30 = slice_score(make_fast_ts_auc, diag, score, step <= 30)
        step_31_60 = slice_score(make_fast_ts_auc, diag, score, (step > 30) & (step <= 60))
        rows.append((overall, name, age_0_5, age_6_20, step_1_30, step_31_60))

    rows.sort(reverse=True, key=lambda item: item[0])
    print("top_monotone_lock_variants_current", flush=True)
    for overall, name, age_0_5, age_6_20, step_1_30, step_31_60 in rows:
        print(
            f"score={overall:.6f} variant={name} age_0_5={age_0_5:.6f} "
            f"age_6_20={age_6_20:.6f} step_1_30={step_1_30:.6f} step_31_60={step_31_60:.6f}",
            flush=True,
        )
    print(f"elapsed_total={time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
