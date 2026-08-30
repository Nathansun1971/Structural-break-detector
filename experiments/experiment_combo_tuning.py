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


def get_v2_groups(columns):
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

    groups = get_v2_groups(v2.columns)
    v2_prefixed = v2.add_prefix("v2__")
    dist_prefixed = dist.add_prefix("dist__")
    dist_cols = list(dist_prefixed.columns)
    depvar_cols = [f"v2__{c}" for c in groups["depvar"]]
    autocorr_cols = [f"v2__{c}" for c in groups["autocorr"]]

    df = pd.concat(
        [base.reset_index(drop=True), v2_prefixed.reset_index(drop=True), dist_prefixed.reset_index(drop=True)],
        axis=1,
    ).merge(splits, on="id", how="inner")

    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    y_train = train["target"].to_numpy()
    y_val = val["target"].to_numpy()
    step_val = val["n_seen"].to_numpy()

    feature_sets = {
        "depvar": base_features + dist_cols + depvar_cols,
        "autocorr": base_features + dist_cols + autocorr_cols,
    }

    configs = [
        ("l2_005", dict(max_iter=450, learning_rate=0.045, l2_regularization=0.005, early_stopping=False, random_state=42)),
        ("l2_01", dict(max_iter=450, learning_rate=0.045, l2_regularization=0.01, early_stopping=False, random_state=42)),
        ("l2_03", dict(max_iter=450, learning_rate=0.045, l2_regularization=0.03, early_stopping=False, random_state=42)),
        ("slow_l2_01", dict(max_iter=650, learning_rate=0.03, l2_regularization=0.01, early_stopping=False, random_state=42)),
        ("slow_l2_03", dict(max_iter=650, learning_rate=0.03, l2_regularization=0.03, early_stopping=False, random_state=42)),
        ("shallow_l2", dict(max_iter=550, learning_rate=0.04, max_leaf_nodes=15, l2_regularization=0.01, early_stopping=False, random_state=42)),
        ("shallow_l2_03", dict(max_iter=600, learning_rate=0.035, max_leaf_nodes=15, l2_regularization=0.03, early_stopping=False, random_state=42)),
        ("leaf50", dict(max_iter=450, learning_rate=0.045, min_samples_leaf=50, l2_regularization=0.01, early_stopping=False, random_state=42)),
        ("leaf100", dict(max_iter=450, learning_rate=0.045, min_samples_leaf=100, l2_regularization=0.01, early_stopping=False, random_state=42)),
    ]

    results = []
    raw_preds = {}
    mono_preds = {}
    for feature_name, features in feature_sets.items():
        X_train = train[features]
        X_val = val[features]
        for config_name, params in configs:
            name = f"{feature_name}_{config_name}"
            t0 = time.time()
            model = HistGradientBoostingClassifier(**params)
            model.fit(X_train, y_train)
            pred = model.predict_proba(X_val)[:, 1]
            mono = monotone_by_series(val, pred)
            raw_score = ts_auc(step_val, y_val, pred)
            mono_score = ts_auc(step_val, y_val, mono)
            print(
                f"{name} raw={raw_score:.6f} mono={mono_score:.6f} seconds={time.time() - t0:.1f}",
                flush=True,
            )
            results.append((name, raw_score, mono_score))
            raw_preds[name] = pred
            mono_preds[name] = mono

    ranked = sorted(results, key=lambda r: max(r[1], r[2]), reverse=True)
    print("ranked_tuned")
    for name, raw, mono in ranked:
        print(f"{name} raw={raw:.6f} mono={mono:.6f}", flush=True)

    top = [name for name, _, _ in ranked[:6]]
    for k in (2, 3, 4, 6):
        raw_blend = np.mean([raw_preds[name] for name in top[:k]], axis=0)
        mono_curve_blend = np.mean([mono_preds[name] for name in top[:k]], axis=0)
        print(
            f"blend_top_{k} raw_then_mono={ts_auc(step_val, y_val, monotone_by_series(val, raw_blend)):.6f} "
            f"mono_curves={ts_auc(step_val, y_val, mono_curve_blend):.6f}",
            flush=True,
        )

    print(f"elapsed_total {time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
