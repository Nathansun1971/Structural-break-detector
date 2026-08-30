import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


RESEARCH = Path("/Users/nathansun/Desktop/adia-structural-break")
WORK = Path("/Users/nathansun/Documents/Structural Break Proj")


def ts_auc(step, y_true, y_score):
    df = pd.DataFrame({
        "step": np.asarray(step),
        "y": np.asarray(y_true),
        "s": np.asarray(y_score),
    })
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
    dependence = sorted(set(autocorr + sign_change))
    return sorted(set(dependence + variance))


def main():
    started = time.time()
    base = pd.read_parquet(RESEARCH / "data/train_features.parquet")
    v2 = pd.read_parquet(WORK / "v2_extra_features.parquet")
    dist = pd.read_parquet(WORK / "distribution_features.parquet")
    splits = pd.read_parquet(RESEARCH / "data/split_ids.parquet")

    old_model = joblib.load(RESEARCH / "model.joblib")
    base_features = list(old_model.feature_names_in_)
    dist_cols = [f"dist__{c}" for c in dist.columns]
    depvar_cols = [f"v2__{c}" for c in get_depvar_cols(v2.columns)]
    features = base_features + dist_cols + depvar_cols

    df = pd.concat(
        [
            base.reset_index(drop=True),
            dist.add_prefix("dist__").reset_index(drop=True),
            v2.add_prefix("v2__").reset_index(drop=True),
        ],
        axis=1,
    ).merge(splits, on="id", how="inner")

    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    X_train = train[features]
    y_train = train["target"].to_numpy()
    X_val = val[features]
    y_val = val["target"].to_numpy()
    step_val = val["n_seen"].to_numpy()

    configs = [
        ("fast_80", dict(max_iter=80, learning_rate=0.08, min_samples_leaf=100, l2_regularization=0.01, early_stopping=False, random_state=42)),
        ("fast_120", dict(max_iter=120, learning_rate=0.07, min_samples_leaf=100, l2_regularization=0.01, early_stopping=False, random_state=42)),
        ("fast_160", dict(max_iter=160, learning_rate=0.06, min_samples_leaf=100, l2_regularization=0.01, early_stopping=False, random_state=42)),
        ("fast_200", dict(max_iter=200, learning_rate=0.055, min_samples_leaf=100, l2_regularization=0.01, early_stopping=False, random_state=42)),
        ("fast_shallow_160", dict(max_iter=160, learning_rate=0.06, max_leaf_nodes=15, l2_regularization=0.03, early_stopping=False, random_state=42)),
        ("fast_shallow_220", dict(max_iter=220, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=0.03, early_stopping=False, random_state=42)),
    ]

    results = []
    for name, params in configs:
        t0 = time.time()
        model = HistGradientBoostingClassifier(**params)
        model.fit(X_train, y_train)
        pred = model.predict_proba(X_val)[:, 1]
        raw = ts_auc(step_val, y_val, pred)
        mono = ts_auc(step_val, y_val, monotone_by_series(val, pred))
        print(f"{name} trees={params['max_iter']} raw={raw:.6f} mono={mono:.6f} train_score_seconds={time.time() - t0:.1f}", flush=True)
        results.append((name, params, raw, mono, model))

    best = max(results, key=lambda r: r[3])
    out = WORK / "fast_submission_model.joblib"
    joblib.dump(best[4], out)
    print(f"best_fast {best[0]} mono={best[3]:.6f} saved={out}", flush=True)
    print(f"elapsed_total {time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
