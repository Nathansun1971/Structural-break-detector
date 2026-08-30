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
    nostep_full = [c for c in full_cols if c not in {"n_seen", "log_n"}]
    nostep_base = [c for c in base_cols if c not in {"n_seen", "log_n"}]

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
    step = val["n_seen"].to_numpy()

    configs = [
        ("nostep_fast160", nostep_full, dict(max_iter=160, learning_rate=0.06, min_samples_leaf=100, l2_regularization=0.01, early_stopping=False, random_state=42)),
        ("nostep_fast200", nostep_full, dict(max_iter=200, learning_rate=0.055, min_samples_leaf=100, l2_regularization=0.01, early_stopping=False, random_state=42)),
        ("nostep_shallow220", nostep_full, dict(max_iter=220, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=0.03, early_stopping=False, random_state=42)),
        ("nostep_early80", nostep_base, dict(max_iter=80, learning_rate=0.07, max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=0.03, early_stopping=False, random_state=42)),
    ]

    preds = {}
    for name, cols, params in configs:
        t0 = time.time()
        model = HistGradientBoostingClassifier(**params)
        mask = np.ones(len(train), dtype=bool)
        if name == "nostep_early80":
            mask = train["n_seen"].to_numpy() <= 30
        model.fit(train.loc[mask, cols], train.loc[mask, "target"].to_numpy())
        pred = model.predict_proba(val[cols])[:, 1]
        preds[name] = pred
        print(
            f"{name} cols={len(cols)} raw={ts_auc(step, y_val, pred):.6f} "
            f"mono={ts_auc(step, y_val, monotone_by_series(val, pred)):.6f} "
            f"seconds={time.time() - t0:.1f}",
            flush=True,
        )
        joblib.dump(model, WORK / f"{name}.joblib")

    existing = {
        "original": (joblib.load(RESEARCH / "model.joblib"), base_cols),
        "shallow": (joblib.load(RESOURCES / "model_depvar_shallow_l2_03.joblib"), full_cols),
        "fast": (joblib.load(RESOURCES / "model_fast_200.joblib"), full_cols),
    }
    existing_preds = {name: model.predict_proba(val[cols])[:, 1] for name, (model, cols) in existing.items()}

    candidates_early = {"original": existing_preds["original"], "nostep_early80": preds["nostep_early80"]}
    candidates_mid = {"shallow": existing_preds["shallow"], "nostep_shallow220": preds["nostep_shallow220"], "nostep_fast160": preds["nostep_fast160"]}
    candidates_late = {"fast": existing_preds["fast"], "nostep_fast160": preds["nostep_fast160"], "nostep_fast200": preds["nostep_fast200"]}

    results = []
    for early_name, early_pred in candidates_early.items():
        for mid_name, mid_pred in candidates_mid.items():
            for late_name, late_pred in candidates_late.items():
                switched = np.empty(len(val), dtype=np.float64)
                switched[step <= 30] = calibrate(early_pred[step <= 30], 0.5, 1.0)
                switched[(step > 30) & (step <= 115)] = calibrate(mid_pred[(step > 30) & (step <= 115)], -0.5, 1.5)
                switched[step > 115] = late_pred[step > 115]
                score = ts_auc(step, y_val, monotone_by_series(val, switched))
                results.append((score, early_name, mid_name, late_name))

    print("top_drop_step_switches")
    for score, early, mid, late in sorted(results, reverse=True)[:20]:
        print(f"score={score:.6f} early={early} mid={mid} late={late}", flush=True)
    print(f"elapsed_total={time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
