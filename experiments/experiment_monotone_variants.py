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


def get_depvar_cols(columns):
    variance = [c for c in columns if c.startswith(("var_", "std_ratio_"))]
    autocorr = [c for c in columns if c.startswith("acf")]
    sign_change = [c for c in columns if c.startswith("sign_change")]
    return sorted(set(variance + autocorr + sign_change))


def calibrate(pred, shift, temperature):
    p = np.clip(pred, 1e-6, 1.0 - 1e-6)
    return expit(logit(p) / temperature + shift)


def monotone_full(frame, score):
    tmp = frame[["id", "n_seen"]].copy()
    tmp["score"] = score
    tmp = tmp.sort_values(["id", "n_seen"])
    tmp["out"] = tmp.groupby("id")["score"].cummax()
    return tmp.sort_index()["out"].to_numpy()


def monotone_after_step(frame, score, threshold):
    tmp = frame[["id", "n_seen"]].copy()
    tmp["_pos"] = np.arange(len(frame))
    tmp["score"] = score
    tmp = tmp.sort_values(["id", "n_seen"])
    out = np.empty(len(tmp), dtype=np.float64)
    for _, g in tmp.groupby("id", sort=False):
        values = g["score"].to_numpy()
        steps = g["n_seen"].to_numpy()
        cur = 0.0
        local = np.empty(len(g), dtype=np.float64)
        for i, (step, value) in enumerate(zip(steps, values)):
            if step <= threshold:
                local[i] = value
                cur = max(cur, value)
            else:
                cur = max(cur, value)
                local[i] = cur
        out[g["_pos"].to_numpy()] = local
    tmp["out"] = out
    return tmp.sort_index()["out"].to_numpy()


def decayed_cummax(frame, score, decay):
    tmp = frame[["id", "n_seen"]].copy()
    tmp["_pos"] = np.arange(len(frame))
    tmp["score"] = score
    tmp = tmp.sort_values(["id", "n_seen"])
    out = np.empty(len(tmp), dtype=np.float64)
    for _, g in tmp.groupby("id", sort=False):
        values = g["score"].to_numpy()
        cur = 0.0
        local = np.empty(len(g), dtype=np.float64)
        for i, value in enumerate(values):
            cur = max(value, cur * decay)
            local[i] = cur
        out[g["_pos"].to_numpy()] = local
    tmp["out"] = out
    return tmp.sort_index()["out"].to_numpy()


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
    val = df[df["split"] == "val"].copy()
    y = val["target"].to_numpy()
    step = val["n_seen"].to_numpy()

    models = {
        "original": (original, base_cols),
        "shallow": (joblib.load(RESOURCES / "model_depvar_shallow_l2_03.joblib"), full_cols),
        "fast": (joblib.load(RESOURCES / "model_fast_200.joblib"), full_cols),
        "targeted": (joblib.load(RESOURCES / "model_targeted_late_zone_w3.joblib"), full_cols),
    }
    preds = {name: model.predict_proba(val[cols])[:, 1] for name, (model, cols) in models.items()}

    raw = np.empty(len(val), dtype=np.float64)
    raw[step <= 30] = calibrate(preds["original"][step <= 30], 0.5, 1.0)
    raw[(step > 30) & (step <= 115)] = calibrate(preds["shallow"][(step > 30) & (step <= 115)], -0.5, 1.5)
    raw[step > 115] = 0.25 * preds["fast"][step > 115] + 0.75 * preds["targeted"][step > 115]

    first_break = (
        val.loc[val["target"] == 1]
        .groupby("id")["n_seen"]
        .min()
        .rename("break_step")
    )
    diag = val[["id", "n_seen", "target"]].merge(first_break, on="id", how="left")
    age = (diag["n_seen"] - diag["break_step"]).to_numpy()
    target = diag["target"].to_numpy()
    age_0_5_vs_neg = ((target == 1) & (age >= 0) & (age <= 5)) | (target == 0)
    age_6_20_vs_neg = ((target == 1) & (age > 5) & (age <= 20)) | (target == 0)
    step_1_15 = step <= 15
    step_16_30 = (step > 15) & (step <= 30)

    variants = {"raw": raw, "mono_full": monotone_full(val, raw)}
    for threshold in (15, 30, 60, 115):
        variants[f"mono_after_{threshold}"] = monotone_after_step(val, raw, threshold)
    for decay in (0.995, 0.997, 0.999, 0.9995):
        variants[f"decay_{decay}"] = decayed_cummax(val, raw, decay)

    rows = []
    for name, score in variants.items():
        rows.append(
            {
                "variant": name,
                "overall": ts_auc(step, y, score),
                "age_0_5": slice_score(diag, score, age_0_5_vs_neg),
                "age_6_20": slice_score(diag, score, age_6_20_vs_neg),
                "step_1_15": slice_score(diag, score, step_1_15),
                "step_16_30": slice_score(diag, score, step_16_30),
            }
        )

    out = pd.DataFrame(rows).sort_values("overall", ascending=False)
    print(out.to_string(index=False), flush=True)
    out.to_csv(WORK / "monotone_variant_results.csv", index=False)
    print(f"elapsed_total={time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
