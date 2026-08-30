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


def depvar_cols(columns):
    variance = [c for c in columns if c.startswith(("var_", "std_ratio_"))]
    autocorr = [c for c in columns if c.startswith("acf")]
    sign_change = [c for c in columns if c.startswith("sign_change")]
    return sorted(set(variance + autocorr + sign_change))


def dist_groups(columns):
    return {
        "ks_cdf_decile": [c for c in columns if c.startswith(("ks_", "cdf_", "decile_"))],
        "ks_cdf_no_decile": [c for c in columns if c.startswith(("ks_", "cdf_"))],
        "quantile_shape": [c for c in columns if c.startswith(("median_", "iqr_", "wide_", "q_asym_", "quantile_"))],
        "no_quantile_shape": [c for c in columns if not c.startswith(("median_", "iqr_", "wide_", "q_asym_", "quantile_"))],
        "no_decile": [c for c in columns if not c.startswith("decile_")],
        "all_dist": list(columns),
    }


def main():
    started = time.time()
    base = pd.read_parquet(RESEARCH / "data/train_features.parquet")
    v2 = pd.read_parquet(WORK / "v2_extra_features.parquet")
    dist = pd.read_parquet(WORK / "distribution_features.parquet")
    splits = pd.read_parquet(RESEARCH / "data/split_ids.parquet")

    old_model = joblib.load(RESEARCH / "model.joblib")
    base_features = list(old_model.feature_names_in_)
    depvar = [f"v2__{c}" for c in depvar_cols(v2.columns)]
    groups = {name: [f"dist__{c}" for c in cols] for name, cols in dist_groups(dist.columns).items()}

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
    y_train = train["target"].to_numpy()
    y_val = val["target"].to_numpy()
    step_val = val["n_seen"].to_numpy()

    params = dict(
        max_iter=200,
        learning_rate=0.055,
        min_samples_leaf=100,
        l2_regularization=0.01,
        early_stopping=False,
        random_state=42,
    )

    feature_sets = {
        "depvar_only": base_features + depvar,
        "dist_all_depvar": base_features + groups["all_dist"] + depvar,
        "dist_ks_cdf_decile_depvar": base_features + groups["ks_cdf_decile"] + depvar,
        "dist_ks_cdf_no_decile_depvar": base_features + groups["ks_cdf_no_decile"] + depvar,
        "dist_quantile_shape_depvar": base_features + groups["quantile_shape"] + depvar,
        "dist_no_quantile_shape_depvar": base_features + groups["no_quantile_shape"] + depvar,
        "dist_no_decile_depvar": base_features + groups["no_decile"] + depvar,
    }

    results = []
    for name, features in feature_sets.items():
        t0 = time.time()
        model = HistGradientBoostingClassifier(**params)
        model.fit(train[features], y_train)
        pred = model.predict_proba(val[features])[:, 1]
        raw = ts_auc(step_val, y_val, pred)
        mono = ts_auc(step_val, y_val, monotone_by_series(val, pred))
        print(
            f"{name} cols={len(features)} raw={raw:.6f} mono={mono:.6f} seconds={time.time() - t0:.1f}",
            flush=True,
        )
        results.append((name, len(features), raw, mono))

    print("ranked_pruning")
    for name, ncols, raw, mono in sorted(results, key=lambda r: r[3], reverse=True):
        print(f"{name} cols={ncols} raw={raw:.6f} mono={mono:.6f}", flush=True)
    print(f"elapsed_total {time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
