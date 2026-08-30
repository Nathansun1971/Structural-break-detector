import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier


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


def calibrate(pred, shift, temperature):
    p = np.clip(pred, 1e-6, 1.0 - 1e-6)
    return expit(logit(p) / temperature + shift)


def make_base_raw(step, preds):
    raw = np.empty(len(step), dtype=np.float64)
    early = step <= 30
    mid_early = (step > 30) & (step <= 60)
    mid_late = (step > 60) & (step <= 115)
    mid_blend = 0.6 * preds["shallow"] + 0.4 * preds["fresh_mid"]
    raw[early] = calibrate(preds["original"][early], 0.5, 1.0)
    raw[mid_early] = calibrate(mid_blend[mid_early], -0.85, 1.85)
    raw[mid_late] = calibrate(preds["shallow"][mid_late], -0.85, 1.85)
    return raw


def score_with_late(step, base_raw, late_raw, score_fn, mono, late_temp=0.9):
    raw = base_raw.copy()
    late = step > 115
    raw[late] = calibrate(late_raw[late], 0.0, late_temp)
    return score_fn(mono(raw))


def age_zone_weight(train, amp=4.0, tau=10.0, zone_mult=3.0, zone_lo=140, zone_hi=220):
    age_frame = add_break_age(train)
    y = train["target"].to_numpy()
    step = train["n_seen"].to_numpy()
    age = np.nan_to_num(age_frame["break_age"].to_numpy(), nan=1e9)
    weight = np.ones(len(train), dtype=np.float64)
    positive = y == 1
    weight[positive] *= 1.0 + amp * np.exp(-age[positive] / tau)
    weight[(step >= zone_lo) & (step <= zone_hi)] *= zone_mult
    return weight


def targeted_zone_weight(train, zone_mult=3.0, pos_mult=1.0, zone_lo=140, zone_hi=220):
    y = train["target"].to_numpy()
    step = train["n_seen"].to_numpy()
    weight = np.ones(len(train), dtype=np.float64)
    zone = (step >= zone_lo) & (step <= zone_hi)
    weight[zone] *= zone_mult
    weight[zone & (y == 1)] *= pos_mult
    return weight


def evaluate_candidate(name, pred, step, base_raw, preds, score_fn, mono):
    recipes = []
    recipes.append((name, pred))
    for w in (0.4, 0.5, 0.6, 0.7, 0.8):
        recipes.append((f"{name}_vs_targeted_w{w}", w * pred + (1.0 - w) * preds["targeted_late"]))
        recipes.append((f"age_vs_{name}_w{w}", w * preds["age_zone"] + (1.0 - w) * pred))

    results = []
    for recipe_name, late_raw in recipes:
        for temp in (0.8, 0.9, 1.0):
            results.append((score_with_late(step, base_raw, late_raw, score_fn, mono, temp), recipe_name, temp))
    return sorted(results, reverse=True, key=lambda item: item[0])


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
    features = base_cols + dist_cols + depvar_cols

    df = pd.concat(
        [
            base.reset_index(drop=True),
            dist.add_prefix("dist__").reset_index(drop=True),
            v2.add_prefix("v2__").reset_index(drop=True),
        ],
        axis=1,
    ).merge(splits, on="id", how="inner")
    train = df[df["split"] == "train"].copy()
    val = df[df["split"] == "val"].copy()
    step = val["n_seen"].to_numpy()
    y = val["target"].to_numpy()
    score_fn = make_fast_ts_auc(step, y)
    mono = make_fast_monotone(val)

    models = {
        "original": (original_model, base_cols),
        "shallow": (joblib.load(RESOURCES / "model_depvar_shallow_l2_03.joblib"), features),
        "fresh_mid": (joblib.load(WORK / "fresh_mid60_fast120.joblib"), features),
        "age_zone": (joblib.load(WORK / "break_age_age_zone_tau10_amp4.joblib"), features),
        "targeted_late": (joblib.load(WORK / "targeted_late_zone_w3.joblib"), features),
    }
    preds = {name: model.predict_proba(val[cols])[:, 1] for name, (model, cols) in models.items()}
    base_raw = make_base_raw(step, preds)
    current_late = 0.6 * preds["age_zone"] + 0.4 * preds["targeted_late"]
    print(
        f"baseline_current={score_with_late(step, base_raw, current_late, score_fn, mono, 0.9):.6f}",
        flush=True,
    )

    configs = [
        (
            "age_zone_seed7",
            None,
            age_zone_weight(train, amp=4.0, tau=10.0, zone_mult=3.0),
            dict(max_iter=200, learning_rate=0.055, min_samples_leaf=100, l2_regularization=0.01, early_stopping=False, random_state=7),
        ),
        (
            "age_zone_leaf60",
            None,
            age_zone_weight(train, amp=4.0, tau=10.0, zone_mult=3.0),
            dict(max_iter=200, learning_rate=0.055, min_samples_leaf=60, l2_regularization=0.01, early_stopping=False, random_state=42),
        ),
        (
            "age_zone_leaf150",
            None,
            age_zone_weight(train, amp=4.0, tau=10.0, zone_mult=3.0),
            dict(max_iter=220, learning_rate=0.05, min_samples_leaf=150, l2_regularization=0.01, early_stopping=False, random_state=42),
        ),
        (
            "age_zone_l2_03",
            None,
            age_zone_weight(train, amp=4.0, tau=10.0, zone_mult=3.0),
            dict(max_iter=200, learning_rate=0.055, min_samples_leaf=100, l2_regularization=0.03, early_stopping=False, random_state=42),
        ),
        (
            "age_zone_wide120_260",
            None,
            age_zone_weight(train, amp=4.0, tau=10.0, zone_mult=3.0, zone_lo=120, zone_hi=260),
            dict(max_iter=200, learning_rate=0.055, min_samples_leaf=100, l2_regularization=0.01, early_stopping=False, random_state=42),
        ),
        (
            "late_only_gt80_age_zone",
            train["n_seen"].to_numpy() > 80,
            age_zone_weight(train, amp=4.0, tau=10.0, zone_mult=3.0),
            dict(max_iter=180, learning_rate=0.055, min_samples_leaf=80, l2_regularization=0.01, early_stopping=False, random_state=42),
        ),
        (
            "late_only_gt115_age_zone",
            train["n_seen"].to_numpy() > 115,
            age_zone_weight(train, amp=4.0, tau=10.0, zone_mult=3.0),
            dict(max_iter=180, learning_rate=0.055, min_samples_leaf=80, l2_regularization=0.01, early_stopping=False, random_state=42),
        ),
        (
            "targeted_zone_leaf60",
            None,
            targeted_zone_weight(train, zone_mult=3.0, pos_mult=1.0),
            dict(max_iter=200, learning_rate=0.055, min_samples_leaf=60, l2_regularization=0.01, early_stopping=False, random_state=42),
        ),
        (
            "targeted_zone_l2_03",
            None,
            targeted_zone_weight(train, zone_mult=3.0, pos_mult=1.0),
            dict(max_iter=200, learning_rate=0.055, min_samples_leaf=100, l2_regularization=0.03, early_stopping=False, random_state=42),
        ),
        (
            "targeted_zone_pos15",
            None,
            targeted_zone_weight(train, zone_mult=3.0, pos_mult=1.5),
            dict(max_iter=200, learning_rate=0.055, min_samples_leaf=100, l2_regularization=0.01, early_stopping=False, random_state=42),
        ),
    ]

    all_results = []
    for name, row_mask, sample_weight, params in configs:
        t0 = time.time()
        model = HistGradientBoostingClassifier(**params)
        if row_mask is None:
            model.fit(train[features], train["target"].to_numpy(), sample_weight=sample_weight)
        else:
            model.fit(
                train.loc[row_mask, features],
                train.loc[row_mask, "target"].to_numpy(),
                sample_weight=sample_weight[row_mask],
            )
        pred = model.predict_proba(val[features])[:, 1]
        out = WORK / f"late_variant_{name}.joblib"
        joblib.dump(model, out)
        candidate_results = evaluate_candidate(name, pred, step, base_raw, preds, score_fn, mono)
        best = candidate_results[0]
        all_results.append((best[0], best[1], best[2], name, out))
        print(
            f"{name} best_score={best[0]:.6f} recipe={best[1]} temp={best[2]} "
            f"seconds={time.time() - t0:.1f} saved={out}",
            flush=True,
        )

    print("top_late_specialist_variants", flush=True)
    for score, recipe, temp, model_name, out in sorted(all_results, reverse=True, key=lambda item: item[0]):
        print(f"score={score:.6f} model={model_name} recipe={recipe} temp={temp} path={out}", flush=True)
    print(f"elapsed_total={time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
