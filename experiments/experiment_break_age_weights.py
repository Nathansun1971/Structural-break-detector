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


def decayed_cummax(frame, score, decay):
    tmp = frame[["id", "n_seen"]].copy()
    tmp["_pos"] = np.arange(len(frame))
    tmp["score"] = score
    tmp = tmp.sort_values(["id", "n_seen"])
    out = np.empty(len(tmp), dtype=np.float64)
    for _, g in tmp.groupby("id", sort=False):
        cur = 0.0
        local = []
        for value in g["score"].to_numpy():
            cur = max(float(value), cur * decay)
            local.append(cur)
        out[g["_pos"].to_numpy()] = local
    return out


def get_depvar_cols(columns):
    variance = [c for c in columns if c.startswith(("var_", "std_ratio_"))]
    autocorr = [c for c in columns if c.startswith("acf")]
    sign_change = [c for c in columns if c.startswith("sign_change")]
    return sorted(set(variance + autocorr + sign_change))


def calibrate(pred, shift, temperature):
    p = np.clip(pred, 1e-6, 1.0 - 1e-6)
    return expit(logit(p) / temperature + shift)


def slice_score(frame, score, mask):
    sub = frame.loc[mask]
    if sub.empty or sub["target"].nunique() < 2:
        return np.nan
    return ts_auc(sub["n_seen"], sub["target"], score[mask])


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
    y_train = train["target"].to_numpy()
    y_val = val["target"].to_numpy()
    step_train = train["n_seen"].to_numpy()
    step_val = val["n_seen"].to_numpy()

    train_age = add_break_age(train)
    val_age = add_break_age(val)
    age = train_age["break_age"].to_numpy()

    existing = {
        "original": (joblib.load(RESEARCH / "model.joblib"), base_cols),
        "shallow": (joblib.load(RESOURCES / "model_depvar_shallow_l2_03.joblib"), features),
        "fast": (joblib.load(RESOURCES / "model_fast_200.joblib"), features),
        "targeted": (joblib.load(RESOURCES / "model_targeted_late_zone_w3.joblib"), features),
    }
    existing_preds = {name: model.predict_proba(val[cols])[:, 1] for name, (model, cols) in existing.items()}
    baseline = np.empty(len(val), dtype=np.float64)
    baseline[step_val <= 30] = calibrate(existing_preds["original"][step_val <= 30], 0.5, 1.0)
    baseline[(step_val > 30) & (step_val <= 115)] = calibrate(existing_preds["shallow"][(step_val > 30) & (step_val <= 115)], -0.5, 1.5)
    baseline[step_val > 115] = 0.25 * existing_preds["fast"][step_val > 115] + 0.75 * existing_preds["targeted"][step_val > 115]
    print(f"baseline mono={ts_auc(step_val, y_val, monotone_by_series(val, baseline)):.6f} decay9995={ts_auc(step_val, y_val, decayed_cummax(val, baseline, 0.9995)):.6f}", flush=True)

    val_age_arr = val_age["break_age"].to_numpy()
    target = val_age["target"].to_numpy()
    fresh = ((target == 1) & (val_age_arr >= 0) & (val_age_arr <= 20)) | (target == 0)
    mid_loss = (step_val >= 140) & (step_val <= 220)

    configs = [
        ("age_tau10_amp4", 4.0, 10.0, 1.0),
        ("age_tau20_amp4", 4.0, 20.0, 1.0),
        ("age_tau10_amp6", 6.0, 10.0, 1.0),
        ("age_zone_tau10_amp4", 4.0, 10.0, 3.0),
        ("age_zone_tau20_amp4", 4.0, 20.0, 3.0),
    ]
    preds = {}
    for name, amp, tau, zone_mult in configs:
        sample_weight = np.ones(len(train), dtype=np.float64)
        positive_age = np.nan_to_num(age, nan=1e9)
        positive_mask = y_train == 1
        sample_weight[positive_mask] *= 1.0 + amp * np.exp(-positive_age[positive_mask] / tau)
        zone = (step_train >= 140) & (step_train <= 220)
        sample_weight[zone] *= zone_mult

        t0 = time.time()
        model = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.055,
            min_samples_leaf=100,
            l2_regularization=0.01,
            early_stopping=False,
            random_state=42,
        )
        model.fit(train[features], y_train, sample_weight=sample_weight)
        pred = model.predict_proba(val[features])[:, 1]
        preds[name] = pred
        mono = monotone_by_series(val, pred)
        print(
            f"{name} raw={ts_auc(step_val, y_val, pred):.6f} mono={ts_auc(step_val, y_val, mono):.6f} "
            f"fresh={slice_score(val_age, mono, fresh):.6f} mid_loss={slice_score(val_age, mono, mid_loss):.6f} "
            f"seconds={time.time() - t0:.1f}",
            flush=True,
        )
        joblib.dump(model, WORK / f"break_age_{name}.joblib")

    results = []
    for late_name, late_pred in preds.items():
        for w in (0.25, 0.5, 0.75, 1.0):
            late_blend = (1.0 - w) * existing_preds["fast"] + w * late_pred
            switched = np.empty(len(val), dtype=np.float64)
            switched[step_val <= 30] = calibrate(existing_preds["original"][step_val <= 30], 0.5, 1.0)
            switched[(step_val > 30) & (step_val <= 115)] = calibrate(existing_preds["shallow"][(step_val > 30) & (step_val <= 115)], -0.5, 1.5)
            switched[step_val > 115] = late_blend[step_val > 115]
            for post_name, post_score in (
                ("mono", monotone_by_series(val, switched)),
                ("decay9995", decayed_cummax(val, switched, 0.9995)),
            ):
                results.append((ts_auc(step_val, y_val, post_score), late_name, w, post_name, slice_score(val_age, post_score, fresh), slice_score(val_age, post_score, mid_loss)))

    # Include current targeted blend with decay in the same ranking.
    for post_name, post_score in (
        ("mono", monotone_by_series(val, baseline)),
        ("decay9995", decayed_cummax(val, baseline, 0.9995)),
    ):
        results.append((ts_auc(step_val, y_val, post_score), "current_targeted_blend", 0.75, post_name, slice_score(val_age, post_score, fresh), slice_score(val_age, post_score, mid_loss)))

    print("top_break_age_weighted")
    for score, late_name, w, post, fresh_score, mid_score in sorted(results, reverse=True)[:30]:
        print(f"score={score:.6f} late={late_name} weight={w} post={post} fresh={fresh_score:.6f} mid_loss={mid_score:.6f}", flush=True)
    print(f"elapsed_total={time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
