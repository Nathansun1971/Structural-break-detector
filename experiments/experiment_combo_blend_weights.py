import itertools
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


RESEARCH = Path("/Users/nathansun/Desktop/adia-structural-break")
V2_EXTRA = Path("/Users/nathansun/Documents/Structural Break Proj/v2_extra_features.parquet")
DIST_EXTRA = Path("/Users/nathansun/Documents/Structural Break Proj/distribution_features.parquet")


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


def v2_groups(columns):
    variance = [c for c in columns if c.startswith(("var_", "std_ratio_"))]
    autocorr = [c for c in columns if c.startswith("acf")]
    sign_change = [c for c in columns if c.startswith("sign_change")]
    dependence = sorted(set(autocorr + sign_change))
    return {
        "autocorr": autocorr,
        "depvar": sorted(set(dependence + variance)),
    }


def main():
    started = time.time()
    base = pd.read_parquet(RESEARCH / "data/train_features.parquet")
    v2 = pd.read_parquet(V2_EXTRA)
    dist = pd.read_parquet(DIST_EXTRA)
    splits = pd.read_parquet(RESEARCH / "data/split_ids.parquet")

    old_model = joblib.load(RESEARCH / "model.joblib")
    base_features = list(old_model.feature_names_in_)
    dist_cols = [f"dist__{c}" for c in dist.columns]
    groups = v2_groups(v2.columns)
    group_cols = {k: [f"v2__{c}" for c in cols] for k, cols in groups.items()}

    df = pd.concat(
        [
            base.reset_index(drop=True),
            v2.add_prefix("v2__").reset_index(drop=True),
            dist.add_prefix("dist__").reset_index(drop=True),
        ],
        axis=1,
    ).merge(splits, on="id", how="inner")

    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    y_train = train["target"].to_numpy()
    y_val = val["target"].to_numpy()
    step_val = val["n_seen"].to_numpy()

    specs = [
        (
            "depvar_l2",
            base_features + dist_cols + group_cols["depvar"],
            dict(max_iter=400, learning_rate=0.05, l2_regularization=0.01, early_stopping=False, random_state=42),
        ),
        (
            "depvar_conservative",
            base_features + dist_cols + group_cols["depvar"],
            dict(
                max_iter=550,
                learning_rate=0.035,
                max_leaf_nodes=15,
                l2_regularization=0.02,
                early_stopping=False,
                random_state=42,
            ),
        ),
        (
            "autocorr_l2",
            base_features + dist_cols + group_cols["autocorr"],
            dict(max_iter=400, learning_rate=0.05, l2_regularization=0.01, early_stopping=False, random_state=42),
        ),
    ]

    mono_preds = {}
    raw_preds = {}
    for name, features, params in specs:
        t0 = time.time()
        model = HistGradientBoostingClassifier(**params)
        model.fit(train[features], y_train)
        pred = model.predict_proba(val[features])[:, 1]
        mono = monotone_by_series(val, pred)
        raw_preds[name] = pred
        mono_preds[name] = mono
        print(
            f"{name} raw={ts_auc(step_val, y_val, pred):.6f} "
            f"mono={ts_auc(step_val, y_val, mono):.6f} seconds={time.time() - t0:.1f}",
            flush=True,
        )

    names = [name for name, _, _ in specs]
    best_raw_then_mono = (None, -1.0)
    best_mono_curves = (None, -1.0)
    grid = np.arange(0.0, 1.01, 0.05)
    for w1, w2 in itertools.product(grid, grid):
        w3 = 1.0 - w1 - w2
        if w3 < -1e-9:
            continue
        weights = np.array([w1, w2, w3])
        raw_blend = sum(weights[i] * raw_preds[names[i]] for i in range(3))
        score = ts_auc(step_val, y_val, monotone_by_series(val, raw_blend))
        if score > best_raw_then_mono[1]:
            best_raw_then_mono = (weights.copy(), score)

        mono_blend = sum(weights[i] * mono_preds[names[i]] for i in range(3))
        score_mono = ts_auc(step_val, y_val, mono_blend)
        if score_mono > best_mono_curves[1]:
            best_mono_curves = (weights.copy(), score_mono)

    print("weight_order", names, flush=True)
    print(f"best_raw_blend_then_mono weights={best_raw_then_mono[0].tolist()} mono={best_raw_then_mono[1]:.6f}", flush=True)
    print(f"best_mono_curve_blend weights={best_mono_curves[0].tolist()} mono={best_mono_curves[1]:.6f}", flush=True)
    print(f"elapsed_total {time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
