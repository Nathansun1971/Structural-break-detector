import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


RESEARCH = Path("/Users/nathansun/Desktop/adia-structural-break")
OUT = Path("/Users/nathansun/Documents/Structural Break Proj/distribution_features.parquet")
WINDOWS = (20, 50, 100, 200)
CDF_PROBS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
Q_PROBS = (0.1, 0.25, 0.5, 0.75, 0.9)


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


def rolling_quantile(x, window, q):
    return (
        pd.Series(x)
        .rolling(window=window, min_periods=max(5, min(window, 10)))
        .quantile(q)
        .fillna(0.0)
        .to_numpy()
    )


def compute_distribution_for_series(hist, online):
    hist = np.asarray(hist, dtype=np.float64)
    x = np.asarray(online, dtype=np.float64)
    n = len(x)
    idx = np.arange(1, n + 1)

    hm = float(hist.mean())
    hs = float(hist.std() + 1e-8)
    hist_quantiles = np.quantile(hist, CDF_PROBS)
    hist_q = {q: float(np.quantile(hist, q)) for q in Q_PROBS}
    hist_iqr = max(hist_q[0.75] - hist_q[0.25], 1e-8)
    hist_wide = max(hist_q[0.9] - hist_q[0.1], 1e-8)

    out = {}
    for W in WINDOWS:
        w = np.minimum(idx, W)
        start = idx - w

        cdf_diffs = []
        for p, threshold in zip(CDF_PROBS, hist_quantiles):
            cs = np.r_[0, np.cumsum(x <= threshold)]
            recent_cdf = (cs[idx] - cs[start]) / w
            cdf_diffs.append(recent_cdf - p)

        diffs = np.vstack(cdf_diffs)
        ks = np.max(np.abs(diffs), axis=0)
        out[f"ks_w{W}"] = ks * np.sqrt(w)
        out[f"ks_raw_w{W}"] = ks
        out[f"cdf_low_shift_w{W}"] = diffs[0]
        out[f"cdf_mid_shift_w{W}"] = diffs[4]
        out[f"cdf_high_shift_w{W}"] = diffs[-1]
        out[f"cdf_l2_w{W}"] = np.sqrt(np.mean(diffs * diffs, axis=0)) * np.sqrt(w)

        q10 = rolling_quantile(x, W, 0.1)
        q25 = rolling_quantile(x, W, 0.25)
        q50 = rolling_quantile(x, W, 0.5)
        q75 = rolling_quantile(x, W, 0.75)
        q90 = rolling_quantile(x, W, 0.9)

        out[f"median_z_w{W}"] = (q50 - hist_q[0.5]) / hs
        out[f"iqr_ratio_w{W}"] = (q75 - q25) / hist_iqr
        out[f"wide_ratio_w{W}"] = (q90 - q10) / hist_wide
        out[f"q_asym_w{W}"] = ((q90 - q50) - (q50 - q10)) / hs
        out[f"quantile_l1_w{W}"] = (
            np.abs(q10 - hist_q[0.1])
            + np.abs(q25 - hist_q[0.25])
            + np.abs(q50 - hist_q[0.5])
            + np.abs(q75 - hist_q[0.75])
            + np.abs(q90 - hist_q[0.9])
        ) / (5.0 * hs)

        # Pearson-style bin imbalance over decile bins, using the historical
        # quantile grid as bin edges. This catches shape changes without caring
        # which exact tail caused them.
        bin_terms = []
        edges = [-np.inf, *hist_quantiles.tolist(), np.inf]
        expected = 0.1
        for lo, hi in zip(edges[:-1], edges[1:]):
            cs = np.r_[0, np.cumsum((x > lo) & (x <= hi))]
            freq = (cs[idx] - cs[start]) / w
            bin_terms.append((freq - expected) ** 2 / expected)
        out[f"decile_chi_w{W}"] = np.sum(np.vstack(bin_terms), axis=0) * w

    return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}


def build_distribution_table():
    if OUT.exists():
        print(f"loading_existing_distribution_features {OUT}", flush=True)
        return pd.read_parquet(OUT)

    X = pd.read_parquet(RESEARCH / "data/X_train.parquet")
    chunks = []
    t0 = time.time()
    for k, (_, g) in enumerate(X.groupby(level="id", sort=True), start=1):
        period = g["period"].to_numpy()
        values = g["value"].to_numpy()
        hist = values[period == 1]
        online = values[period == 2]
        chunks.append(pd.DataFrame(compute_distribution_for_series(hist, online)))
        if k % 1000 == 0:
            print(f"built_series {k} elapsed={time.time() - t0:.1f}", flush=True)

    out = pd.concat(chunks, ignore_index=True)
    out.to_parquet(OUT, index=False)
    print(f"wrote_distribution_features rows={len(out)} cols={out.shape[1]} path={OUT}", flush=True)
    return out


def main():
    started = time.time()
    base = pd.read_parquet(RESEARCH / "data/train_features.parquet")
    splits = pd.read_parquet(RESEARCH / "data/split_ids.parquet")
    dist = build_distribution_table()
    if len(base) != len(dist):
        raise RuntimeError(f"row mismatch base={len(base)} dist={len(dist)}")

    old_model = joblib.load(RESEARCH / "model.joblib")
    base_features = list(old_model.feature_names_in_)
    dist_features = list(dist.columns)

    df = pd.concat([base.reset_index(drop=True), dist.reset_index(drop=True)], axis=1)
    df = df.merge(splits, on="id", how="inner")
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    y_train = train["target"].to_numpy()
    y_val = val["target"].to_numpy()
    step_val = val["n_seen"].to_numpy()

    base_pred = old_model.predict_proba(val[base_features])[:, 1]
    print(f"existing_model raw={ts_auc(step_val, y_val, base_pred):.6f} mono={ts_auc(step_val, y_val, monotone_by_series(val, base_pred)):.6f}", flush=True)

    groups = {
        "ks_cdf": [c for c in dist_features if c.startswith(("ks_", "cdf_", "decile_"))],
        "quantiles": [c for c in dist_features if c.startswith(("median_", "iqr_", "wide_", "q_asym_", "quantile_"))],
        "all_distribution": dist_features,
    }

    configs = [
        ("shallow", dict(max_iter=350, learning_rate=0.06, max_leaf_nodes=15, early_stopping=False, random_state=42)),
        ("l2", dict(max_iter=400, learning_rate=0.05, l2_regularization=0.01, early_stopping=False, random_state=42)),
    ]

    results = []
    preds = {}
    for group_name, cols in groups.items():
        for config_name, params in configs:
            name = f"{group_name}_{config_name}"
            t0 = time.time()
            features = base_features + cols
            model = HistGradientBoostingClassifier(**params)
            model.fit(train[features], y_train)
            pred = model.predict_proba(val[features])[:, 1]
            raw = ts_auc(step_val, y_val, pred)
            mono = ts_auc(step_val, y_val, monotone_by_series(val, pred))
            print(f"{name} extra_cols={len(cols)} raw={raw:.6f} mono={mono:.6f} seconds={time.time() - t0:.1f}", flush=True)
            results.append((name, raw, mono))
            preds[name] = pred

    ranked = sorted(results, key=lambda r: max(r[1], r[2]), reverse=True)
    print("ranked_distribution")
    for name, raw, mono in ranked:
        print(f"{name} raw={raw:.6f} mono={mono:.6f}", flush=True)

    top = [name for name, _, _ in ranked[:3]]
    for k in (2, 3):
        blend = np.mean([preds[name] for name in top[:k]], axis=0)
        print(f"blend_dist_top_{k} raw={ts_auc(step_val, y_val, blend):.6f} mono={ts_auc(step_val, y_val, monotone_by_series(val, blend)):.6f}", flush=True)

    print(f"elapsed_total {time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
