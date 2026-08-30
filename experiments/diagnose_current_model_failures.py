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
OUT = WORK / "diagnostics_current_model"


def ts_auc(step, y_true, y_score):
    df = pd.DataFrame({"step": np.asarray(step), "y": np.asarray(y_true), "s": np.asarray(y_score)})
    aucs = []
    weights = []
    rows = []
    for step_value, g in df.groupby("step", sort=True):
        n_pos = int(g["y"].sum())
        n_neg = len(g) - n_pos
        if n_pos == 0 or n_neg == 0:
            continue
        auc = roc_auc_score(g["y"], g["s"])
        weight = n_pos * n_neg
        aucs.append(auc)
        weights.append(weight)
        rows.append((step_value, len(g), n_pos, n_neg, weight, auc))
    return float(np.average(aucs, weights=weights)), pd.DataFrame(
        rows, columns=["n_seen", "rows", "positives", "negatives", "weight", "auc"]
    )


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


def subset_score(name, frame, score, mask):
    sub = frame.loc[mask]
    if sub.empty or sub["target"].nunique() < 2:
        return {"slice": name, "rows": len(sub), "positives": int(sub["target"].sum()) if len(sub) else 0, "ts_auc": np.nan}
    value, _ = ts_auc(sub["n_seen"], sub["target"], score[mask])
    return {"slice": name, "rows": len(sub), "positives": int(sub["target"].sum()), "ts_auc": value}


def positive_slice_vs_all_negatives(name, frame, score, positive_mask):
    mask = positive_mask | (frame["target"].to_numpy() == 0)
    return subset_score(name, frame, score, mask)


def main():
    started = time.time()
    OUT.mkdir(exist_ok=True)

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

    models = {
        "original": (original_model, base_cols),
        "shallow": (joblib.load(RESOURCES / "model_depvar_shallow_l2_03.joblib"), full_cols),
        "fast": (joblib.load(RESOURCES / "model_fast_200.joblib"), full_cols),
    }
    preds = {}
    for name, (model, cols) in models.items():
        t0 = time.time()
        preds[name] = model.predict_proba(val[cols])[:, 1]
        print(f"predicted {name} seconds={time.time() - t0:.1f}", flush=True)

    step = val["n_seen"].to_numpy()
    raw = np.empty(len(val), dtype=np.float64)
    raw[step <= 30] = calibrate(preds["original"][step <= 30], 0.5, 1.0)
    raw[(step > 30) & (step <= 115)] = calibrate(preds["shallow"][(step > 30) & (step <= 115)], -0.5, 1.5)
    raw[step > 115] = preds["fast"][step > 115]
    score = monotone_by_series(val, raw)

    overall, per_step = ts_auc(val["n_seen"], val["target"], score)
    print(f"overall_ts_auc={overall:.6f}", flush=True)

    first_break = (
        val.loc[val["target"] == 1]
        .groupby("id")["n_seen"]
        .min()
        .rename("break_step")
    )
    diag = val[["id", "n_seen", "target"]].merge(first_break, on="id", how="left")
    diag["break_age"] = diag["n_seen"] - diag["break_step"]
    diag.loc[diag["target"] == 0, "break_age"] = np.nan
    diag["score"] = score
    diag["raw_score"] = raw

    rows = []
    step_bins = [
        ("step_1_15", step <= 15),
        ("step_16_30", (step > 15) & (step <= 30)),
        ("step_31_60", (step > 30) & (step <= 60)),
        ("step_61_115", (step > 60) & (step <= 115)),
        ("step_116_250", (step > 115) & (step <= 250)),
        ("step_251_500", (step > 250) & (step <= 500)),
        ("step_501_plus", step > 500),
    ]
    for name, mask in step_bins:
        rows.append(subset_score(name, diag, score, mask))

    break_step = diag["break_step"].to_numpy()
    break_bins = [
        ("break_at_1_30", (diag["target"].to_numpy() == 1) & (break_step <= 30)),
        ("break_at_31_115", (diag["target"].to_numpy() == 1) & (break_step > 30) & (break_step <= 115)),
        ("break_at_116_300", (diag["target"].to_numpy() == 1) & (break_step > 115) & (break_step <= 300)),
        ("break_at_301_plus", (diag["target"].to_numpy() == 1) & (break_step > 300)),
    ]
    for name, pos_mask in break_bins:
        rows.append(positive_slice_vs_all_negatives(name, diag, score, pos_mask))

    age = diag["break_age"].to_numpy()
    age_bins = [
        ("age_0_5", (diag["target"].to_numpy() == 1) & (age >= 0) & (age <= 5)),
        ("age_6_20", (diag["target"].to_numpy() == 1) & (age > 5) & (age <= 20)),
        ("age_21_75", (diag["target"].to_numpy() == 1) & (age > 20) & (age <= 75)),
        ("age_76_200", (diag["target"].to_numpy() == 1) & (age > 75) & (age <= 200)),
        ("age_201_plus", (diag["target"].to_numpy() == 1) & (age > 200)),
    ]
    for name, pos_mask in age_bins:
        rows.append(positive_slice_vs_all_negatives(name, diag, score, pos_mask))

    slice_df = pd.DataFrame(rows)
    per_step["weighted_gap"] = (1.0 - per_step["auc"]) * per_step["weight"]
    per_step["weight_share"] = per_step["weight"] / per_step["weight"].sum()
    per_step["gap_share"] = per_step["weighted_gap"] / per_step["weighted_gap"].sum()

    print("\nslice_scores")
    print(slice_df.sort_values("ts_auc", na_position="last").to_string(index=False))
    print("\nworst_high_weight_steps")
    print(per_step.sort_values("weighted_gap", ascending=False).head(25).to_string(index=False))
    print("\nbest_high_weight_steps")
    print(per_step.sort_values("weighted_gap", ascending=True).head(15).to_string(index=False))

    slice_df.to_csv(OUT / "slice_scores.csv", index=False)
    per_step.to_csv(OUT / "per_step_auc.csv", index=False)
    diag[["id", "n_seen", "target", "break_step", "break_age", "score", "raw_score"]].to_parquet(
        OUT / "validation_predictions_with_break_age.parquet", index=False
    )
    print(f"\nwrote_diagnostics {OUT}", flush=True)
    print(f"elapsed_total={time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
