import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


RESEARCH = Path("/Users/nathansun/Desktop/adia-structural-break")
WORK = Path("/Users/nathansun/Documents/Structural Break Proj")
RESOURCES = Path("/Users/nathansun/Desktop/structural-break-real-time-guessing-guy/resources")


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


def monotone_by_series(frame, score):
    tmp = frame[["id", "n_seen"]].copy()
    tmp["score"] = score
    tmp = tmp.sort_values(["id", "n_seen"])
    tmp["mono"] = tmp.groupby("id")["score"].cummax()
    return tmp.sort_index()["mono"].to_numpy()


def get_depvar_cols(columns):
    variance = [c for c in columns if c.startswith(("var_", "std_ratio_"))]
    autocorr = [c for c in columns if c.startswith("acf")]
    sign_change = [c for c in columns if c.startswith("sign_change")]
    return sorted(set(variance + autocorr + sign_change))


def calibrate(pred, shift, temperature):
    p = np.clip(pred, 1e-6, 1.0 - 1e-6)
    return expit(logit(p) / temperature + shift)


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


def slice_score(frame, score, mask):
    sub = frame.loc[mask]
    if sub.empty or sub["target"].nunique() < 2:
        return np.nan
    return ts_auc(sub["n_seen"], sub["target"], score[mask])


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
    train = df[df["split"] == "train"].copy()
    val = df[df["split"] == "val"].copy()
    y_train = train["target"].to_numpy()
    y_val = val["target"].to_numpy()
    step_train = train["n_seen"].to_numpy()
    step_val = val["n_seen"].to_numpy()
    train_age = add_break_age(train)
    val_age = add_break_age(val)
    age_train = train_age["break_age"].to_numpy()
    fresh_or_unbroken = (train["target"].to_numpy() == 0) | ((age_train >= 0) & (age_train <= 30))

    existing = {
        "original": (joblib.load(RESEARCH / "model.joblib"), base_cols),
        "shallow": (joblib.load(RESOURCES / "model_depvar_shallow_l2_03.joblib"), full_cols),
        "fast": (joblib.load(RESOURCES / "model_fast_200.joblib"), full_cols),
        "age_zone": (joblib.load(WORK / "break_age_age_zone_tau10_amp4.joblib"), full_cols),
    }
    existing_preds = {name: model.predict_proba(val[cols])[:, 1] for name, (model, cols) in existing.items()}

    baseline = np.empty(len(val), dtype=np.float64)
    baseline[step_val <= 30] = calibrate(existing_preds["original"][step_val <= 30], 0.5, 1.0)
    baseline[(step_val > 30) & (step_val <= 115)] = calibrate(existing_preds["shallow"][(step_val > 30) & (step_val <= 115)], -0.5, 1.5)
    baseline[step_val > 115] = 0.25 * existing_preds["fast"][step_val > 115] + 0.75 * existing_preds["age_zone"][step_val > 115]
    baseline_mono = monotone_by_series(val, baseline)

    target = val_age["target"].to_numpy()
    age_val = val_age["break_age"].to_numpy()
    fresh = ((target == 1) & (age_val >= 0) & (age_val <= 20)) | (target == 0)
    step_31_60 = (step_val > 30) & (step_val <= 60)
    step_61_115 = (step_val > 60) & (step_val <= 115)
    print(
        f"baseline={ts_auc(step_val, y_val, baseline_mono):.6f} "
        f"fresh={slice_score(val_age, baseline_mono, fresh):.6f} "
        f"step31_60={slice_score(val_age, baseline_mono, step_31_60):.6f} "
        f"step61_115={slice_score(val_age, baseline_mono, step_61_115):.6f}",
        flush=True,
    )

    jobs = [
        ("fresh_mid60_shallow120", full_cols, (step_train <= 60) & fresh_or_unbroken, dict(max_iter=120, learning_rate=0.06, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=0.04, early_stopping=False, random_state=42)),
        ("fresh_mid60_fast120", full_cols, (step_train <= 60) & fresh_or_unbroken, dict(max_iter=120, learning_rate=0.06, min_samples_leaf=60, l2_regularization=0.02, early_stopping=False, random_state=42)),
        ("fresh_mid115_shallow160", full_cols, (step_train <= 115) & fresh_or_unbroken, dict(max_iter=160, learning_rate=0.055, max_leaf_nodes=15, min_samples_leaf=80, l2_regularization=0.04, early_stopping=False, random_state=42)),
        ("fresh_mid115_fast160", full_cols, (step_train <= 115) & fresh_or_unbroken, dict(max_iter=160, learning_rate=0.055, min_samples_leaf=100, l2_regularization=0.02, early_stopping=False, random_state=42)),
    ]
    preds = {}
    for name, cols, mask, params in jobs:
        t0 = time.time()
        model = HistGradientBoostingClassifier(**params)
        model.fit(train.loc[mask, cols], train.loc[mask, "target"].to_numpy())
        pred = model.predict_proba(val[cols])[:, 1]
        preds[name] = pred
        mono = monotone_by_series(val, pred)
        print(
            f"{name} rows={int(mask.sum())} pos={int(train.loc[mask, 'target'].sum())} "
            f"raw={ts_auc(step_val, y_val, pred):.6f} mono={ts_auc(step_val, y_val, mono):.6f} "
            f"fresh={slice_score(val_age, mono, fresh):.6f} step31_60={slice_score(val_age, mono, step_31_60):.6f} "
            f"step61_115={slice_score(val_age, mono, step_61_115):.6f} seconds={time.time() - t0:.1f}",
            flush=True,
        )
        joblib.dump(model, WORK / f"{name}.joblib")

    results = []
    for name, pred in preds.items():
        for upper in (60, 90, 115):
            for w in (0.25, 0.5, 0.75, 1.0):
                switched = baseline.copy()
                mid_mask = (step_val > 30) & (step_val <= upper)
                mid_pred = (1.0 - w) * existing_preds["shallow"] + w * pred
                switched[mid_mask] = calibrate(mid_pred[mid_mask], -0.5, 1.5)
                mono = monotone_by_series(val, switched)
                results.append(
                    (
                        ts_auc(step_val, y_val, mono),
                        name,
                        upper,
                        w,
                        slice_score(val_age, mono, fresh),
                        slice_score(val_age, mono, step_31_60),
                        slice_score(val_age, mono, step_61_115),
                    )
                )
    results.append(
        (
            ts_auc(step_val, y_val, baseline_mono),
            "baseline",
            115,
            0.0,
            slice_score(val_age, baseline_mono, fresh),
            slice_score(val_age, baseline_mono, step_31_60),
            slice_score(val_age, baseline_mono, step_61_115),
        )
    )

    print("top_fresh_mid_specialists")
    for score, name, upper, w, fresh_score, s31, s61 in sorted(results, reverse=True)[:30]:
        print(f"score={score:.6f} mid={name} upper={upper} w={w} fresh={fresh_score:.6f} step31_60={s31:.6f} step61_115={s61:.6f}", flush=True)
    print(f"elapsed_total={time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
