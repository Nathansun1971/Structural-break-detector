import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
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
    y = val["target"].to_numpy()
    step = val["n_seen"].to_numpy()

    models = {
        "original": (original, base_cols),
        "shallow": (joblib.load(RESOURCES / "model_depvar_shallow_l2_03.joblib"), full_cols),
        "fast": (joblib.load(RESOURCES / "model_fast_200.joblib"), full_cols),
        "age_zone": (joblib.load(WORK / "break_age_age_zone_tau10_amp4.joblib"), full_cols),
        "fresh_mid": (joblib.load(WORK / "fresh_mid60_fast120.joblib"), full_cols),
    }
    preds = {name: model.predict_proba(val[cols])[:, 1] for name, (model, cols) in models.items()}

    results = []
    for upper in (55, 60, 70, 90):
        for mid_w in (0.35, 0.45, 0.50, 0.55, 0.65):
            raw = np.empty(len(val), dtype=np.float64)
            raw[step <= 30] = calibrate(preds["original"][step <= 30], 0.5, 1.0)
            early_mid = (step > 30) & (step <= upper)
            late_mid = (step > upper) & (step <= 115)
            mid_blend = (1.0 - mid_w) * preds["shallow"] + mid_w * preds["fresh_mid"]
            raw[early_mid] = calibrate(mid_blend[early_mid], -0.5, 1.5)
            raw[late_mid] = calibrate(preds["shallow"][late_mid], -0.5, 1.5)
            raw[step > 115] = 0.25 * preds["fast"][step > 115] + 0.75 * preds["age_zone"][step > 115]
            posts = {
                "mono": monotone_by_series(val, raw),
                "decay9995": decayed_cummax(val, raw, 0.9995),
                "decay999": decayed_cummax(val, raw, 0.999),
            }
            for post, score in posts.items():
                results.append((ts_auc(step, y, score), upper, mid_w, post))

    print("top_final_combo")
    for score, upper, mid_w, post in sorted(results, reverse=True)[:30]:
        print(f"score={score:.6f} upper={upper} mid_w={mid_w} post={post}", flush=True)
    print(f"elapsed_total={time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
