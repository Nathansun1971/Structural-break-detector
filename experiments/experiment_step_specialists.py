import itertools
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


RESEARCH = Path("/Users/nathansun/Desktop/adia-structural-break")
WORK = Path("/Users/nathansun/Documents/Structural Break Proj")
SUBMISSION_RESOURCES = Path("/Users/nathansun/Desktop/structural-break-real-time-guessing-guy/resources")
OUT_DIR = WORK / "specialist_models"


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


def score_bin(frame, score, mask):
    sub = frame.loc[mask]
    if sub.empty:
        return np.nan
    return ts_auc(sub["n_seen"], sub["target"], score[mask])


def main():
    started = time.time()
    OUT_DIR.mkdir(exist_ok=True)
    base = pd.read_parquet(RESEARCH / "data/train_features.parquet")
    dist = pd.read_parquet(WORK / "distribution_features.parquet")
    v2 = pd.read_parquet(WORK / "v2_extra_features.parquet")
    splits = pd.read_parquet(RESEARCH / "data/split_ids.parquet")

    original_base = joblib.load(RESEARCH / "model.joblib")
    base_cols = list(original_base.feature_names_in_)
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
    y_val = val["target"].to_numpy()
    step_val = val["n_seen"].to_numpy()

    bins = {
        "early": train["n_seen"] <= 30,
        "mid": (train["n_seen"] > 30) & (train["n_seen"] <= 115),
        "late": train["n_seen"] > 115,
    }
    val_bins = {
        "early": val["n_seen"].to_numpy() <= 30,
        "mid": (val["n_seen"].to_numpy() > 30) & (val["n_seen"].to_numpy() <= 115),
        "late": val["n_seen"].to_numpy() > 115,
    }
    for name, mask in bins.items():
        positives = int(train.loc[mask, "target"].sum())
        print(f"train_bin {name} rows={int(mask.sum())} positives={positives}", flush=True)

    candidates = {
        "early": {
            "original_base": (original_base, base_cols),
        },
        "mid": {
            "shallow_existing": (joblib.load(SUBMISSION_RESOURCES / "model_depvar_shallow_l2_03.joblib"), full_cols),
            "fast_existing": (joblib.load(SUBMISSION_RESOURCES / "model_fast_200.joblib"), full_cols),
        },
        "late": {
            "fast_existing": (joblib.load(SUBMISSION_RESOURCES / "model_fast_200.joblib"), full_cols),
        },
    }

    train_jobs = [
        ("early", "early_base_80", base_cols, dict(max_iter=80, learning_rate=0.07, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=0.03, early_stopping=False, random_state=42)),
        ("early", "early_base_140", base_cols, dict(max_iter=140, learning_rate=0.055, max_leaf_nodes=15, min_samples_leaf=80, l2_regularization=0.05, early_stopping=False, random_state=42)),
        ("early", "early_full_80", full_cols, dict(max_iter=80, learning_rate=0.07, max_leaf_nodes=15, min_samples_leaf=80, l2_regularization=0.05, early_stopping=False, random_state=42)),
        ("mid", "mid_shallow_180", full_cols, dict(max_iter=180, learning_rate=0.055, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=0.04, early_stopping=False, random_state=42)),
        ("mid", "mid_fast_160", full_cols, dict(max_iter=160, learning_rate=0.06, min_samples_leaf=100, l2_regularization=0.02, early_stopping=False, random_state=42)),
        ("late", "late_fast_120", full_cols, dict(max_iter=120, learning_rate=0.06, min_samples_leaf=150, l2_regularization=0.02, early_stopping=False, random_state=42)),
    ]

    for bin_name, model_name, cols, params in train_jobs:
        mask = bins[bin_name]
        t0 = time.time()
        model = HistGradientBoostingClassifier(**params)
        model.fit(train.loc[mask, cols], train.loc[mask, "target"].to_numpy())
        candidates[bin_name][model_name] = (model, cols)
        joblib.dump(model, OUT_DIR / f"{model_name}.joblib")
        print(
            f"trained {model_name} bin={bin_name} rows={int(mask.sum())} cols={len(cols)} "
            f"seconds={time.time() - t0:.1f}",
            flush=True,
        )

    pred_cache = {}
    for bin_name, model_dict in candidates.items():
        for model_name, (model, cols) in model_dict.items():
            key = f"{bin_name}:{model_name}"
            t0 = time.time()
            pred = model.predict_proba(val[cols])[:, 1]
            pred_cache[key] = pred
            print(
                f"candidate {key} raw_all={ts_auc(step_val, y_val, pred):.6f} "
                f"mono_all={ts_auc(step_val, y_val, monotone_by_series(val, pred)):.6f} "
                f"own_bin_raw={score_bin(val, pred, val_bins[bin_name]):.6f} "
                f"seconds={time.time() - t0:.1f}",
                flush=True,
            )

    current = np.empty(len(val), dtype=np.float64)
    current[val_bins["early"]] = pred_cache["early:original_base"][val_bins["early"]]
    current[val_bins["mid"]] = pred_cache["mid:shallow_existing"][val_bins["mid"]]
    current[val_bins["late"]] = pred_cache["late:fast_existing"][val_bins["late"]]
    current_score = ts_auc(step_val, y_val, monotone_by_series(val, current))
    print(f"current_step_aware score={current_score:.6f}", flush=True)

    best = ("current", current_score, ("original_base", "shallow_existing", "fast_existing"))
    for early_name, mid_name, late_name in itertools.product(
        candidates["early"].keys(),
        candidates["mid"].keys(),
        candidates["late"].keys(),
    ):
        switched = np.empty(len(val), dtype=np.float64)
        switched[val_bins["early"]] = pred_cache[f"early:{early_name}"][val_bins["early"]]
        switched[val_bins["mid"]] = pred_cache[f"mid:{mid_name}"][val_bins["mid"]]
        switched[val_bins["late"]] = pred_cache[f"late:{late_name}"][val_bins["late"]]
        score = ts_auc(step_val, y_val, monotone_by_series(val, switched))
        if score > best[1]:
            best = ("specialist_switch", score, (early_name, mid_name, late_name))
        print(
            f"switch early={early_name} mid={mid_name} late={late_name} "
            f"mono_score={score:.6f}",
            flush=True,
        )

    print(f"best_switch kind={best[0]} score={best[1]:.6f} choices={best[2]}", flush=True)
    print(f"elapsed_total {time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
