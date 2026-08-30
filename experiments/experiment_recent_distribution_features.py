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
OUT = Path("/Users/nathansun/Documents/Structural Break Proj/recent_distribution_features.parquet")
WINDOWS = (10, 20, 50, 100)
GRID_PROBS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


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


def rolling_quantile(x, window, q):
    return (
        pd.Series(x)
        .rolling(window=window, min_periods=window)
        .quantile(q)
        .fillna(0.0)
        .to_numpy()
    )


def compute_recent_distribution(online):
    x = np.asarray(online, dtype=np.float64)
    n = len(x)
    idx = np.arange(1, n + 1)
    cs = np.r_[0.0, np.cumsum(x)]
    css = np.r_[0.0, np.cumsum(x * x)]
    out = {}

    for W in WINDOWS:
        ok = idx >= 2 * W
        rec_start = idx - W
        prev_start = idx - 2 * W

        recent_mean = np.zeros(n)
        previous_mean = np.zeros(n)
        recent_var = np.ones(n)
        previous_var = np.ones(n)
        recent_mean[ok] = (cs[idx[ok]] - cs[rec_start[ok]]) / W
        previous_mean[ok] = (cs[rec_start[ok]] - cs[prev_start[ok]]) / W
        recent_ss = np.zeros(n)
        previous_ss = np.zeros(n)
        recent_ss[ok] = (css[idx[ok]] - css[rec_start[ok]]) / W
        previous_ss[ok] = (css[rec_start[ok]] - css[prev_start[ok]]) / W
        recent_var[ok] = np.maximum(recent_ss[ok] - recent_mean[ok] * recent_mean[ok], 1e-12)
        previous_var[ok] = np.maximum(previous_ss[ok] - previous_mean[ok] * previous_mean[ok], 1e-12)

        pooled_std = np.sqrt((recent_var + previous_var) / 2.0) + 1e-8
        out[f"rp_mean_z_w{W}"] = np.where(ok, np.abs(recent_mean - previous_mean) / (pooled_std * np.sqrt(2.0 / W)), 0.0)
        out[f"rp_var_log_w{W}"] = np.where(ok, np.abs(np.log(recent_var / previous_var)) * np.sqrt(W / 2.0), 0.0)

        # Quantile distance between the newest W points and the previous W points.
        q_recent = []
        q_previous = []
        for q in GRID_PROBS:
            qr = rolling_quantile(x, W, q)
            qp = np.zeros_like(qr)
            if n > W:
                qp[W:] = qr[:-W]
            q_recent.append(qr)
            q_previous.append(qp)
        q_recent = np.vstack(q_recent)
        q_previous = np.vstack(q_previous)
        scale = pooled_std + 1e-8
        qdiff = np.abs(q_recent - q_previous) / scale
        out[f"rp_quantile_l1_w{W}"] = np.where(ok, np.mean(qdiff, axis=0), 0.0)
        out[f"rp_quantile_max_w{W}"] = np.where(ok, np.max(qdiff, axis=0), 0.0)
        out[f"rp_median_shift_w{W}"] = np.where(ok, np.abs(q_recent[4] - q_previous[4]) / scale, 0.0)
        out[f"rp_iqr_shift_w{W}"] = np.where(
            ok,
            np.abs((q_recent[6] - q_recent[2]) - (q_previous[6] - q_previous[2])) / scale,
            0.0,
        )

    return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}


def build_recent_table():
    if OUT.exists():
        print(f"loading_existing_recent_distribution_features {OUT}", flush=True)
        return pd.read_parquet(OUT)

    X = pd.read_parquet(RESEARCH / "data/X_train.parquet")
    chunks = []
    t0 = time.time()
    for k, (_, g) in enumerate(X.groupby(level="id", sort=True), start=1):
        period = g["period"].to_numpy()
        values = g["value"].to_numpy()
        online = values[period == 2]
        chunks.append(pd.DataFrame(compute_recent_distribution(online)))
        if k % 1000 == 0:
            print(f"built_series {k} elapsed={time.time() - t0:.1f}", flush=True)
    df = pd.concat(chunks, ignore_index=True)
    df.to_parquet(OUT, index=False)
    print(f"wrote_recent_distribution_features rows={len(df)} cols={df.shape[1]} path={OUT}", flush=True)
    return df


def get_v2_groups(columns):
    variance = [c for c in columns if c.startswith(("var_", "std_ratio_"))]
    autocorr = [c for c in columns if c.startswith("acf")]
    sign_change = [c for c in columns if c.startswith("sign_change")]
    dependence = sorted(set(autocorr + sign_change))
    return {"depvar": sorted(set(dependence + variance))}


def main():
    started = time.time()
    base = pd.read_parquet(RESEARCH / "data/train_features.parquet")
    v2 = pd.read_parquet(V2_EXTRA)
    dist = pd.read_parquet(DIST_EXTRA)
    recent = build_recent_table()
    splits = pd.read_parquet(RESEARCH / "data/split_ids.parquet")
    if not (len(base) == len(v2) == len(dist) == len(recent)):
        raise RuntimeError("feature row mismatch")

    old_model = joblib.load(RESEARCH / "model.joblib")
    base_features = list(old_model.feature_names_in_)
    v2p = v2.add_prefix("v2__")
    distp = dist.add_prefix("dist__")
    recentp = recent.add_prefix("recent__")
    depvar_cols = [f"v2__{c}" for c in get_v2_groups(v2.columns)["depvar"]]
    dist_cols = list(distp.columns)
    recent_cols = list(recentp.columns)

    df = pd.concat(
        [base.reset_index(drop=True), v2p.reset_index(drop=True), distp.reset_index(drop=True), recentp.reset_index(drop=True)],
        axis=1,
    ).merge(splits, on="id", how="inner")
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    y_train = train["target"].to_numpy()
    y_val = val["target"].to_numpy()
    step_val = val["n_seen"].to_numpy()

    feature_sets = {
        "current_best_features": base_features + dist_cols + depvar_cols,
        "recent_only_addon": base_features + recent_cols,
        "dist_plus_recent": base_features + dist_cols + recent_cols,
        "depvar_dist_recent": base_features + dist_cols + depvar_cols + recent_cols,
    }
    configs = [
        ("leaf100", dict(max_iter=450, learning_rate=0.045, min_samples_leaf=100, l2_regularization=0.01, early_stopping=False, random_state=42)),
        ("shallow_l2_03", dict(max_iter=600, learning_rate=0.035, max_leaf_nodes=15, l2_regularization=0.03, early_stopping=False, random_state=42)),
    ]

    results = []
    mono_preds = {}
    for fs_name, features in feature_sets.items():
        for cfg_name, params in configs:
            name = f"{fs_name}_{cfg_name}"
            t0 = time.time()
            model = HistGradientBoostingClassifier(**params)
            model.fit(train[features], y_train)
            pred = model.predict_proba(val[features])[:, 1]
            mono = monotone_by_series(val, pred)
            raw = ts_auc(step_val, y_val, pred)
            mono_score = ts_auc(step_val, y_val, mono)
            print(f"{name} cols={len(features)} raw={raw:.6f} mono={mono_score:.6f} seconds={time.time() - t0:.1f}", flush=True)
            results.append((name, raw, mono_score))
            mono_preds[name] = mono

    ranked = sorted(results, key=lambda r: r[2], reverse=True)
    print("ranked_recent_distribution")
    for name, raw, mono in ranked:
        print(f"{name} raw={raw:.6f} mono={mono:.6f}", flush=True)
    top = [name for name, _, _ in ranked[:4]]
    for k in (2, 3, 4):
        blend = np.mean([mono_preds[name] for name in top[:k]], axis=0)
        print(f"blend_recent_top_{k}_monocurves mono={ts_auc(step_val, y_val, blend):.6f}", flush=True)
    print(f"elapsed_total {time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
