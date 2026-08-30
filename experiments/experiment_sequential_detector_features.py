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
OUT = WORK / "sequential_detector_features.parquet"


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


def compute_seq_features(hist, online):
    hist = np.asarray(hist, dtype=np.float64)
    x = np.asarray(online, dtype=np.float64)
    n = len(x)
    hm = float(hist.mean())
    hs = float(hist.std() + 1e-8)

    z = (x - hm) / hs
    z2 = z * z - 1.0
    absz = np.abs(z)

    out = {}
    idx = np.arange(1, n + 1)

    # Page-Hinkley style drawup/drawdown scores for mean shifts. Unlike a plain
    # CUSUM, these keep track of the largest run of one-sided evidence.
    for delta in (0.0, 0.03, 0.07, 0.12):
        pos_cum = np.cumsum(z - delta)
        neg_cum = np.cumsum(-z - delta)
        pos_draw = pos_cum - np.minimum.accumulate(np.r_[0.0, pos_cum[:-1]])
        neg_draw = neg_cum - np.minimum.accumulate(np.r_[0.0, neg_cum[:-1]])
        out[f"seq_ph_mean_pos_d{str(delta).replace('.', '')}"] = pos_draw / np.sqrt(idx)
        out[f"seq_ph_mean_neg_d{str(delta).replace('.', '')}"] = neg_draw / np.sqrt(idx)
        out[f"seq_ph_mean_abs_d{str(delta).replace('.', '')}"] = np.maximum(pos_draw, neg_draw) / np.sqrt(idx)

    # Same idea, but on squared z-scores. This targets volatility changes.
    for delta in (0.0, 0.05, 0.10, 0.20):
        high_cum = np.cumsum(z2 - delta)
        low_cum = np.cumsum(-z2 - delta)
        high_draw = high_cum - np.minimum.accumulate(np.r_[0.0, high_cum[:-1]])
        low_draw = low_cum - np.minimum.accumulate(np.r_[0.0, low_cum[:-1]])
        out[f"seq_ph_var_high_d{str(delta).replace('.', '')}"] = high_draw / np.sqrt(idx)
        out[f"seq_ph_var_low_d{str(delta).replace('.', '')}"] = low_draw / np.sqrt(idx)
        out[f"seq_ph_var_abs_d{str(delta).replace('.', '')}"] = np.maximum(high_draw, low_draw) / np.sqrt(idx)

    # EWMA detectors: these react quickly but smooth out single-point noise.
    for alpha in (0.02, 0.05, 0.10):
        mean_ewma = np.zeros(n, dtype=np.float64)
        var_ewma = np.zeros(n, dtype=np.float64)
        tail_ewma = np.zeros(n, dtype=np.float64)
        for i in range(n):
            if i == 0:
                mean_ewma[i] = alpha * z[i]
                var_ewma[i] = alpha * z2[i]
                tail_ewma[i] = alpha * (absz[i] > 2.0)
            else:
                mean_ewma[i] = (1.0 - alpha) * mean_ewma[i - 1] + alpha * z[i]
                var_ewma[i] = (1.0 - alpha) * var_ewma[i - 1] + alpha * z2[i]
                tail_ewma[i] = (1.0 - alpha) * tail_ewma[i - 1] + alpha * (absz[i] > 2.0)
        key = str(alpha).replace(".", "")
        out[f"seq_ewma_mean_a{key}"] = mean_ewma
        out[f"seq_ewma_absmean_a{key}"] = np.abs(mean_ewma)
        out[f"seq_ewma_var_a{key}"] = var_ewma
        out[f"seq_ewma_absvar_a{key}"] = np.abs(var_ewma)
        out[f"seq_ewma_tail2_a{key}"] = tail_ewma

    # Longest same-sign run so far. This catches dependence/regime stickiness
    # in a way that differs from autocorrelation.
    run_same = np.zeros(n, dtype=np.float64)
    run_pos = np.zeros(n, dtype=np.float64)
    run_neg = np.zeros(n, dtype=np.float64)
    current_same = 0
    current_pos = 0
    current_neg = 0
    prev_sign = 0
    best_same = 0
    best_pos = 0
    best_neg = 0
    for i, value in enumerate(z):
        sign = 1 if value > 0 else -1 if value < 0 else 0
        current_same = current_same + 1 if sign != 0 and sign == prev_sign else 1
        current_pos = current_pos + 1 if sign > 0 else 0
        current_neg = current_neg + 1 if sign < 0 else 0
        best_same = max(best_same, current_same)
        best_pos = max(best_pos, current_pos)
        best_neg = max(best_neg, current_neg)
        run_same[i] = best_same / np.sqrt(i + 1)
        run_pos[i] = best_pos / np.sqrt(i + 1)
        run_neg[i] = best_neg / np.sqrt(i + 1)
        prev_sign = sign
    out["seq_longest_same_sign_run"] = run_same
    out["seq_longest_pos_run"] = run_pos
    out["seq_longest_neg_run"] = run_neg

    return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}


def build_seq_table():
    if OUT.exists():
        print(f"loading_existing_seq_features {OUT}", flush=True)
        return pd.read_parquet(OUT)

    X = pd.read_parquet(RESEARCH / "data/X_train.parquet")
    chunks = []
    t0 = time.time()
    for k, (_, g) in enumerate(X.groupby(level="id", sort=True), start=1):
        period = g["period"].to_numpy()
        values = g["value"].to_numpy()
        hist = values[period == 1]
        online = values[period == 2]
        chunks.append(pd.DataFrame(compute_seq_features(hist, online)))
        if k % 1000 == 0:
            print(f"built_series {k} elapsed={time.time() - t0:.1f}", flush=True)
    seq = pd.concat(chunks, ignore_index=True)
    seq.to_parquet(OUT, index=False)
    print(f"wrote_seq_features rows={len(seq)} cols={seq.shape[1]} path={OUT}", flush=True)
    return seq


def main():
    started = time.time()
    base = pd.read_parquet(RESEARCH / "data/train_features.parquet")
    dist = pd.read_parquet(WORK / "distribution_features.parquet")
    v2 = pd.read_parquet(WORK / "v2_extra_features.parquet")
    seq = build_seq_table()
    splits = pd.read_parquet(RESEARCH / "data/split_ids.parquet")

    old_model = joblib.load(RESEARCH / "model.joblib")
    base_cols = list(old_model.feature_names_in_)
    dist_cols = [f"dist__{c}" for c in dist.columns]
    depvar_cols = [f"v2__{c}" for c in get_depvar_cols(v2.columns)]
    seq_cols = [f"seq__{c}" for c in seq.columns]

    df = pd.concat(
        [
            base.reset_index(drop=True),
            dist.add_prefix("dist__").reset_index(drop=True),
            v2.add_prefix("v2__").reset_index(drop=True),
            seq.add_prefix("seq__").reset_index(drop=True),
        ],
        axis=1,
    ).merge(splits, on="id", how="inner")
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    y_train = train["target"].to_numpy()
    y_val = val["target"].to_numpy()
    step_val = val["n_seen"].to_numpy()

    feature_sets = {
        "seq_only": base_cols + seq_cols,
        "current_plus_seq": base_cols + dist_cols + depvar_cols + seq_cols,
        "current_no_dist_plus_seq": base_cols + depvar_cols + seq_cols,
    }
    configs = [
        ("fast200", dict(max_iter=200, learning_rate=0.055, min_samples_leaf=100, l2_regularization=0.01, early_stopping=False, random_state=42)),
        ("fast240", dict(max_iter=240, learning_rate=0.05, min_samples_leaf=100, l2_regularization=0.01, early_stopping=False, random_state=42)),
        ("shallow220", dict(max_iter=220, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=0.03, early_stopping=False, random_state=42)),
    ]

    results = []
    preds = {}
    for fs_name, cols in feature_sets.items():
        for cfg_name, params in configs:
            name = f"{fs_name}_{cfg_name}"
            t0 = time.time()
            model = HistGradientBoostingClassifier(**params)
            model.fit(train[cols], y_train)
            pred = model.predict_proba(val[cols])[:, 1]
            mono = monotone_by_series(val, pred)
            raw_score = ts_auc(step_val, y_val, pred)
            mono_score = ts_auc(step_val, y_val, mono)
            print(f"{name} cols={len(cols)} raw={raw_score:.6f} mono={mono_score:.6f} seconds={time.time() - t0:.1f}", flush=True)
            results.append((name, raw_score, mono_score))
            preds[name] = pred

    ranked = sorted(results, key=lambda r: r[2], reverse=True)
    print("ranked_seq")
    for name, raw_score, mono_score in ranked:
        print(f"{name} raw={raw_score:.6f} mono={mono_score:.6f}", flush=True)

    # Try whether the new detector adds complementary signal to fast_200.
    top = [name for name, _, _ in ranked[:4]]
    for k in (2, 3, 4):
        blend = np.mean([preds[name] for name in top[:k]], axis=0)
        print(f"blend_seq_top_{k} raw_then_mono={ts_auc(step_val, y_val, monotone_by_series(val, blend)):.6f}", flush=True)

    print(f"elapsed_total {time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
