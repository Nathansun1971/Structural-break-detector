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


def make_decayed_monotone(frame, decay):
    order_frame = frame[["id", "n_seen"]].copy()
    order_frame["_pos"] = np.arange(len(frame))
    order_frame = order_frame.sort_values(["id", "n_seen"])
    order = order_frame["_pos"].to_numpy()
    ids = order_frame["id"].to_numpy()
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    ends = np.r_[starts[1:], len(order)]

    def transform(score):
        sorted_score = np.asarray(score)[order]
        decayed = np.empty_like(sorted_score)
        for start, end in zip(starts, ends):
            cur = 0.0
            for pos in range(start, end):
                cur = max(float(sorted_score[pos]), cur * decay)
                decayed[pos] = cur
        out = np.empty_like(decayed)
        out[order] = decayed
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


def build_raw(step, preds, params):
    early_shift, early_temp = params["early"]
    upper, mid_w, mid_shift, mid_temp = params["mid"]
    age_w, late_shift, late_temp = params["late"]

    raw = np.empty(len(step), dtype=np.float64)
    early = step <= 30
    early_mid = (step > 30) & (step <= upper)
    late_mid = (step > upper) & (step <= 115)
    late = step > 115

    raw[early] = calibrate(preds["original"][early], early_shift, early_temp)

    mid_blend = (1.0 - mid_w) * preds["shallow"] + mid_w * preds["fresh_mid"]
    raw[early_mid] = calibrate(mid_blend[early_mid], mid_shift, mid_temp)
    raw[late_mid] = calibrate(preds["shallow"][late_mid], mid_shift, mid_temp)

    late_blend = age_w * preds["age_zone"] + (1.0 - age_w) * preds["targeted_late"]
    raw[late] = calibrate(late_blend[late], late_shift, late_temp)
    return raw


def score_params(step, preds, score_fn, mono, params):
    return score_fn(mono(build_raw(step, preds, params)))


def print_top(label, results, n=12):
    print(label, flush=True)
    for score, params in sorted(results, reverse=True, key=lambda item: item[0])[:n]:
        print(
            "score={:.6f} early={} mid={} late={}".format(
                score, params["early"], params["mid"], params["late"]
            ),
            flush=True,
        )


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
    step = val["n_seen"].to_numpy()
    y = val["target"].to_numpy()
    score_fn = make_fast_ts_auc(step, y)
    mono = make_fast_monotone(val)

    models = {
        "original": (original_model, base_cols),
        "shallow": (joblib.load(RESOURCES / "model_depvar_shallow_l2_03.joblib"), full_cols),
        "fresh_mid": (joblib.load(WORK / "fresh_mid60_fast120.joblib"), full_cols),
        "age_zone": (joblib.load(WORK / "break_age_age_zone_tau10_amp4.joblib"), full_cols),
        "targeted_late": (joblib.load(WORK / "targeted_late_zone_w3.joblib"), full_cols),
    }
    preds = {}
    for name, (model, cols) in models.items():
        t0 = time.time()
        preds[name] = model.predict_proba(val[cols])[:, 1]
        print(f"predicted {name} seconds={time.time() - t0:.1f}", flush=True)

    params = {
        "early": (0.5, 1.0),
        "mid": (60, 0.45, -0.5, 1.5),
        "late": (0.6, 0.0, 1.0),
    }
    base_score = score_params(step, preds, score_fn, mono, params)
    print(f"baseline_current_packaged={base_score:.6f}", flush=True)

    mid_results = []
    for upper in (50, 55, 60, 65, 70, 80):
        for mid_w in (0.25, 0.35, 0.45, 0.55, 0.65, 0.75):
            for mid_shift in (-1.0, -0.75, -0.5, -0.25, 0.0, 0.25):
                for mid_temp in (1.0, 1.25, 1.5, 1.75, 2.0):
                    trial = dict(params)
                    trial["mid"] = (upper, mid_w, mid_shift, mid_temp)
                    mid_results.append((score_params(step, preds, score_fn, mono, trial), trial))
    params = sorted(mid_results, reverse=True, key=lambda item: item[0])[0][1]
    print_top("top_mid_gate_calibration", mid_results)

    late_results = []
    for age_w in np.arange(0.45, 0.81, 0.05):
        for late_shift in (-0.5, -0.25, 0.0, 0.25, 0.5):
            for late_temp in (0.75, 1.0, 1.25, 1.5, 2.0):
                trial = dict(params)
                trial["late"] = (round(float(age_w), 2), late_shift, late_temp)
                late_results.append((score_params(step, preds, score_fn, mono, trial), trial))
    params = sorted(late_results, reverse=True, key=lambda item: item[0])[0][1]
    print_top("top_late_blend_calibration", late_results)

    early_results = []
    for early_shift in (-0.25, 0.0, 0.25, 0.5, 0.75, 1.0):
        for early_temp in (0.75, 1.0, 1.25, 1.5, 2.0):
            trial = dict(params)
            trial["early"] = (early_shift, early_temp)
            early_results.append((score_params(step, preds, score_fn, mono, trial), trial))
    params = sorted(early_results, reverse=True, key=lambda item: item[0])[0][1]
    print_top("top_early_calibration", early_results)

    final_results = []
    upper0, mid_w0, mid_shift0, mid_temp0 = params["mid"]
    age_w0, late_shift0, late_temp0 = params["late"]
    for upper in sorted(set([upper0 - 5, upper0, upper0 + 5, 55, 60, 65])):
        if upper <= 30 or upper > 90:
            continue
        for mid_w in sorted(set([round(mid_w0 - 0.05, 2), mid_w0, round(mid_w0 + 0.05, 2)])):
            if mid_w < 0.0 or mid_w > 1.0:
                continue
            for mid_shift in sorted(set([mid_shift0 - 0.1, mid_shift0, mid_shift0 + 0.1])):
                for mid_temp in sorted(set([max(0.5, mid_temp0 - 0.1), mid_temp0, mid_temp0 + 0.1])):
                    for age_w in sorted(set([round(age_w0 - 0.05, 2), age_w0, round(age_w0 + 0.05, 2)])):
                        if age_w < 0.0 or age_w > 1.0:
                            continue
                        for late_shift in sorted(set([late_shift0 - 0.1, late_shift0, late_shift0 + 0.1])):
                            for late_temp in sorted(set([max(0.5, late_temp0 - 0.1), late_temp0, late_temp0 + 0.1])):
                                trial = {
                                    "early": params["early"],
                                    "mid": (upper, mid_w, mid_shift, mid_temp),
                                    "late": (age_w, late_shift, late_temp),
                                }
                                final_results.append((score_params(step, preds, score_fn, mono, trial), trial))
    print_top("top_joint_refine", final_results, n=20)

    best_score, best_params = sorted(final_results, reverse=True, key=lambda item: item[0])[0]
    print(f"best_calibration_gate_search={best_score:.6f} params={best_params}", flush=True)

    raw = build_raw(step, preds, best_params)
    for name, transform in (
        ("raw", lambda s: s),
        ("mono", mono),
        ("decay9995", make_decayed_monotone(val, 0.9995)),
        ("decay999", make_decayed_monotone(val, 0.999)),
    ):
        print(f"post_{name}={score_fn(transform(raw)):.6f}", flush=True)
    print(f"elapsed_total={time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
