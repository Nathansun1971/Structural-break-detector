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


def make_monotone(frame, fresh_after=5):
    order_frame = frame[["id", "n_seen"]].copy()
    order_frame["_pos"] = np.arange(len(frame))
    order_frame = order_frame.sort_values(["id", "n_seen"])
    order = order_frame["_pos"].to_numpy()
    ids = order_frame["id"].to_numpy()
    steps = order_frame["n_seen"].to_numpy()
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    ends = np.r_[starts[1:], len(order)]

    def transform(score):
        sorted_score = np.asarray(score)[order]
        sorted_out = np.empty_like(sorted_score)
        for start, end in zip(starts, ends):
            current = 0.0
            for pos in range(start, end):
                value = float(sorted_score[pos])
                if steps[pos] <= fresh_after:
                    sorted_out[pos] = value
                    continue
                current = max(current, value)
                sorted_out[pos] = current
        out = np.empty_like(sorted_out)
        out[order] = sorted_out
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


def build_current_raw(step, preds):
    raw = np.empty(len(step), dtype=np.float64)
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


def slice_score(frame, score, mask):
    sub = frame.loc[mask]
    if sub.empty or sub["target"].nunique() < 2:
        return np.nan
    return make_fast_ts_auc(sub["n_seen"].to_numpy(), sub["target"].to_numpy())(score[mask])


def add_break_age(frame):
    first_break = (
        frame.loc[frame["target"] == 1]
        .groupby("id")["n_seen"]
        .min()
        .rename("break_step")
    )
    out = frame[["id", "n_seen", "target"]].merge(first_break, on="id", how="left")
    out["break_age"] = out["n_seen"] - out["break_step"]
    out.loc[out["target"] == 0, "break_age"] = np.nan
    return out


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
    preds = {}
    for name, (model, cols) in models.items():
        t0 = time.time()
        preds[name] = model.predict_proba(val[cols])[:, 1]
        print(f"predicted {name} seconds={time.time() - t0:.1f}", flush=True)

    raw = build_current_raw(step, preds)
    diag = add_break_age(val)
    age = diag["break_age"].to_numpy()
    target = diag["target"].to_numpy()

    rows = []
    variants = []

    variants.append(("current_fresh_after_5", raw.copy(), 5))

    for threshold in (5, 10, 15, 20, 30):
        variants.append((f"neutral_zero_le_{threshold}", np.where(step <= threshold, 0.0, raw), threshold))
        variants.append((f"neutral_mean_le_{threshold}", np.where(step <= threshold, 0.5, raw), threshold))
        variants.append((f"invert_le_{threshold}", np.where(step <= threshold, 1.0 - raw, raw), threshold))
        variants.append((f"shrink_10pct_le_{threshold}", np.where(step <= threshold, 0.1 * raw, raw), threshold))
        variants.append((f"shrink_25pct_le_{threshold}", np.where(step <= threshold, 0.25 * raw, raw), threshold))

    # Validation-only oracle diagnostic: tells us how much early damage is theoretically removable.
    oracle = raw.copy()
    for s in range(1, 31):
        mask = step == s
        if mask.sum() == 0 or len(np.unique(y[mask])) < 2:
            continue
        auc = make_fast_ts_auc(step[mask], y[mask])(raw[mask])
        if auc < 0.495:
            oracle[mask] = 1.0 - oracle[mask]
        elif auc < 0.505:
            oracle[mask] = 0.0
    variants.append(("diagnostic_oracle_fix_bad_early_steps", oracle, 30))

    for name, raw_variant, fresh_after in variants:
        score = make_monotone(val, fresh_after=fresh_after)(raw_variant)
        rows.append(
            (
                score_fn(score),
                name,
                slice_score(diag, score, step <= 15),
                slice_score(diag, score, (step > 15) & (step <= 30)),
                slice_score(diag, score, (step > 30) & (step <= 60)),
                slice_score(diag, score, (step > 60) & (step <= 115)),
                slice_score(diag, score, ((target == 1) & (age >= 0) & (age <= 5)) | (target == 0)),
                slice_score(diag, score, ((target == 1) & (age > 5) & (age <= 20)) | (target == 0)),
            )
        )

    rows.sort(reverse=True, key=lambda item: item[0])
    print("top_early_score_surgery", flush=True)
    for overall, name, s1, s2, s3, s4, a1, a2 in rows:
        print(
            f"score={overall:.6f} variant={name} "
            f"step1_15={s1:.6f} step16_30={s2:.6f} step31_60={s3:.6f} step61_115={s4:.6f} "
            f"age0_5={a1:.6f} age6_20={a2:.6f}",
            flush=True,
        )
    print(f"elapsed_total={time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
