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
        "variance": variance,
        "autocorr": autocorr,
        "dependence": dependence,
        "dependence_variance": sorted(set(dependence + variance)),
    }


def fit_predict(name, features, train, val, y_train, y_val, step_val, params):
    t0 = time.time()
    model = HistGradientBoostingClassifier(**params)
    model.fit(train[features], y_train)
    pred = model.predict_proba(val[features])[:, 1]
    raw = ts_auc(step_val, y_val, pred)
    mono_pred = monotone_by_series(val, pred)
    mono = ts_auc(step_val, y_val, mono_pred)
    print(
        f"{name} cols={len(features)} raw={raw:.6f} mono={mono:.6f} seconds={time.time() - t0:.1f}",
        flush=True,
    )
    return pred, mono_pred, raw, mono


def main():
    started = time.time()
    base = pd.read_parquet(RESEARCH / "data/train_features.parquet")
    v2 = pd.read_parquet(V2_EXTRA)
    dist = pd.read_parquet(DIST_EXTRA)
    splits = pd.read_parquet(RESEARCH / "data/split_ids.parquet")
    if not (len(base) == len(v2) == len(dist)):
        raise RuntimeError(f"row mismatch base={len(base)} v2={len(v2)} dist={len(dist)}")

    old_model = joblib.load(RESEARCH / "model.joblib")
    base_features = list(old_model.feature_names_in_)
    dist_features = list(dist.columns)
    groups = v2_groups(v2.columns)

    # Prefix v2 and distribution columns before concat so similarly named
    # columns cannot collide with the original feature table.
    v2_prefixed = v2.add_prefix("v2__")
    dist_prefixed = dist.add_prefix("dist__")
    group_prefixed = {k: [f"v2__{c}" for c in cols] for k, cols in groups.items()}
    dist_prefixed_cols = [f"dist__{c}" for c in dist_features]

    df = pd.concat(
        [base.reset_index(drop=True), v2_prefixed.reset_index(drop=True), dist_prefixed.reset_index(drop=True)],
        axis=1,
    )
    df = df.merge(splits, on="id", how="inner")
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    y_train = train["target"].to_numpy()
    y_val = val["target"].to_numpy()
    step_val = val["n_seen"].to_numpy()

    base_pred = old_model.predict_proba(val[base_features])[:, 1]
    print(
        f"existing_model raw={ts_auc(step_val, y_val, base_pred):.6f} "
        f"mono={ts_auc(step_val, y_val, monotone_by_series(val, base_pred)):.6f}",
        flush=True,
    )

    configs = {
        "shallow": dict(max_iter=350, learning_rate=0.06, max_leaf_nodes=15, early_stopping=False, random_state=42),
        "l2": dict(max_iter=400, learning_rate=0.05, l2_regularization=0.01, early_stopping=False, random_state=42),
        "small_leaf": dict(max_iter=400, learning_rate=0.05, min_samples_leaf=10, early_stopping=False, random_state=42),
        "conservative": dict(
            max_iter=550,
            learning_rate=0.035,
            max_leaf_nodes=15,
            l2_regularization=0.02,
            early_stopping=False,
            random_state=42,
        ),
    }

    feature_sets = {
        "dist_only": base_features + dist_prefixed_cols,
        "dist_plus_autocorr": base_features + dist_prefixed_cols + group_prefixed["autocorr"],
        "dist_plus_dependence": base_features + dist_prefixed_cols + group_prefixed["dependence"],
        "dist_plus_variance": base_features + dist_prefixed_cols + group_prefixed["variance"],
        "dist_plus_depvar": base_features + dist_prefixed_cols + group_prefixed["dependence_variance"],
    }

    results = []
    preds = {}
    for feature_name, features in feature_sets.items():
        for config_name, params in configs.items():
            name = f"{feature_name}_{config_name}"
            pred, mono_pred, raw, mono = fit_predict(
                name, features, train, val, y_train, y_val, step_val, params
            )
            results.append((name, raw, mono))
            preds[name] = pred
            preds[f"{name}__mono"] = mono_pred

    ranked = sorted(results, key=lambda r: max(r[1], r[2]), reverse=True)
    print("ranked_combo")
    for name, raw, mono in ranked:
        print(f"{name} raw={raw:.6f} mono={mono:.6f}", flush=True)

    top = [name for name, _, _ in ranked[:5]]
    for k in (2, 3, 5):
        blend = np.mean([preds[name] for name in top[:k]], axis=0)
        print(
            f"blend_combo_top_{k} raw={ts_auc(step_val, y_val, blend):.6f} "
            f"mono={ts_auc(step_val, y_val, monotone_by_series(val, blend)):.6f}",
            flush=True,
        )

    # Also try blending the monotone curves directly. This can differ slightly
    # from blending raw predictions and then applying monotone.
    for k in (2, 3, 5):
        blend_mono = np.mean([preds[f"{name}__mono"] for name in top[:k]], axis=0)
        print(f"blend_combo_top_{k}_monocurves mono={ts_auc(step_val, y_val, blend_mono):.6f}", flush=True)

    print(f"elapsed_total {time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
