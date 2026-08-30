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
OUT = WORK / "restart_lr_features.parquet"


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


def add_break_age(frame):
    first_break = (
        frame.loc[frame["target"] == 1]
        .groupby("id")["n_seen"]
        .min()
        .rename("break_step")
    )
    out = frame[["id", "n_seen", "target"]].merge(first_break, on="id", how="left")
    out["break_age"] = out["n_seen"] - out["break_step"]
    out.loc[out["target"] == 0, "break_age"] = np.nan
    return out


def slice_score(frame, score, mask):
    sub = frame.loc[mask]
    if sub.empty or sub["target"].nunique() < 2:
        return np.nan
    return ts_auc(sub["n_seen"], sub["target"], score[mask])


def compute_restart_lr_features(hist, online):
    hist = np.asarray(hist, dtype=np.float64)
    x = np.asarray(online, dtype=np.float64)
    n = len(x)
    hm = float(hist.mean())
    hv = float(hist.var() + 1e-8)
    hs = float(np.sqrt(hv))
    z = (x - hm) / hs
    z2 = z * z - 1.0
    idx = np.arange(1, n + 1)
    out = {}

    for k in (0.25, 0.5, 0.75):
        key = str(k).replace(".", "")
        pos = np.zeros(n, dtype=np.float64)
        neg = np.zeros(n, dtype=np.float64)
        pos_run = np.zeros(n, dtype=np.float64)
        neg_run = np.zeros(n, dtype=np.float64)
        p = 0.0
        q = 0.0
        pr = 0
        nr = 0
        for i, value in enumerate(z):
            p = max(0.0, p + value - k)
            q = max(0.0, q - value - k)
            pr = pr + 1 if p > 0 else 0
            nr = nr + 1 if q > 0 else 0
            pos[i] = p
            neg[i] = q
            pos_run[i] = pr
            neg_run[i] = nr
        out[f"restart_mean_pos_k{key}"] = pos
        out[f"restart_mean_neg_k{key}"] = neg
        out[f"restart_mean_abs_k{key}"] = np.maximum(pos, neg)
        out[f"restart_mean_pos_run_k{key}"] = pos_run
        out[f"restart_mean_neg_run_k{key}"] = neg_run
        out[f"restart_mean_abs_norm_k{key}"] = np.maximum(pos, neg) / np.sqrt(np.maximum(1.0, np.maximum(pos_run, neg_run)))

    for k in (0.1, 0.25, 0.5):
        key = str(k).replace(".", "")
        high = np.zeros(n, dtype=np.float64)
        low = np.zeros(n, dtype=np.float64)
        high_run = np.zeros(n, dtype=np.float64)
        low_run = np.zeros(n, dtype=np.float64)
        h = 0.0
        l = 0.0
        hr = 0
        lr = 0
        for i, value in enumerate(z2):
            h = max(0.0, h + value - k)
            l = max(0.0, l - value - k)
            hr = hr + 1 if h > 0 else 0
            lr = lr + 1 if l > 0 else 0
            high[i] = h
            low[i] = l
            high_run[i] = hr
            low_run[i] = lr
        out[f"restart_var_high_k{key}"] = high
        out[f"restart_var_low_k{key}"] = low
        out[f"restart_var_abs_k{key}"] = np.maximum(high, low)
        out[f"restart_var_high_run_k{key}"] = high_run
        out[f"restart_var_low_run_k{key}"] = low_run

    cs = np.r_[0.0, np.cumsum(x)]
    css = np.r_[0.0, np.cumsum(x * x)]
    best_lr = np.zeros(n, dtype=np.float64)
    best_l = np.zeros(n, dtype=np.float64)
    for window in (5, 10, 20, 40):
        ok = idx >= window
        start = idx - window
        mean_w = np.zeros(n, dtype=np.float64)
        var_w = np.ones(n, dtype=np.float64)
        mean_w[ok] = (cs[idx[ok]] - cs[start[ok]]) / window
        second_w = np.zeros(n, dtype=np.float64)
        second_w[ok] = (css[idx[ok]] - css[start[ok]]) / window
        var_w[ok] = np.maximum(second_w[ok] - mean_w[ok] * mean_w[ok], 1e-8)
        sse_hist = np.zeros(n, dtype=np.float64)
        sse_hist[ok] = (
            css[idx[ok]]
            - css[start[ok]]
            - 2.0 * hm * (cs[idx[ok]] - cs[start[ok]])
            + window * hm * hm
        )
        llr = np.zeros(n, dtype=np.float64)
        llr[ok] = 0.5 * (
            sse_hist[ok] / hv
            - window
            + window * np.log(hv / var_w[ok])
        )
        llr = np.maximum(0.0, llr)
        out[f"lr_gauss_w{window}"] = llr
        out[f"lr_mean_z_w{window}"] = np.where(ok, np.abs(mean_w - hm) / (hs / np.sqrt(window)), 0.0)
        out[f"lr_var_log_w{window}"] = np.where(ok, np.abs(np.log(var_w / hv)) * np.sqrt(window / 2.0), 0.0)
        better = llr > best_lr
        best_l[better] = window
        best_lr[better] = llr[better]
    out["lr_gauss_max"] = best_lr
    out["lr_gauss_argmax_frac"] = best_l / idx

    return {k: np.asarray(v, dtype=np.float32) for k, v in out.items()}


def build_feature_table():
    if OUT.exists():
        print(f"loading_existing_restart_lr_features {OUT}", flush=True)
        return pd.read_parquet(OUT)

    X = pd.read_parquet(RESEARCH / "data/X_train.parquet")
    chunks = []
    t0 = time.time()
    for k, (_, g) in enumerate(X.groupby(level="id", sort=True), start=1):
        period = g["period"].to_numpy()
        values = g["value"].to_numpy()
        hist = values[period == 1]
        online = values[period == 2]
        chunks.append(pd.DataFrame(compute_restart_lr_features(hist, online)))
        if k % 1000 == 0:
            print(f"built_series={k} elapsed={time.time() - t0:.1f}", flush=True)
    features = pd.concat(chunks, ignore_index=True)
    features.to_parquet(OUT, index=False)
    print(f"wrote_restart_lr rows={len(features)} cols={features.shape[1]} path={OUT}", flush=True)
    return features


def main():
    started = time.time()
    base = pd.read_parquet(RESEARCH / "data/train_features.parquet")
    dist = pd.read_parquet(WORK / "distribution_features.parquet")
    v2 = pd.read_parquet(WORK / "v2_extra_features.parquet")
    restart = build_feature_table()
    splits = pd.read_parquet(RESEARCH / "data/split_ids.parquet")

    original = joblib.load(RESEARCH / "model.joblib")
    base_cols = list(original.feature_names_in_)
    dist_cols = [f"dist__{c}" for c in dist.columns]
    depvar_cols = [f"v2__{c}" for c in get_depvar_cols(v2.columns)]
    restart_cols = [f"restart__{c}" for c in restart.columns]
    current_cols = base_cols + dist_cols + depvar_cols
    full_cols = current_cols + restart_cols

    df = pd.concat(
        [
            base.reset_index(drop=True),
            dist.add_prefix("dist__").reset_index(drop=True),
            v2.add_prefix("v2__").reset_index(drop=True),
            restart.add_prefix("restart__").reset_index(drop=True),
        ],
        axis=1,
    ).merge(splits, on="id", how="inner")
    train = df[df["split"] == "train"].copy()
    val = df[df["split"] == "val"].copy()
    y_train = train["target"].to_numpy()
    y_val = val["target"].to_numpy()
    step_train = train["n_seen"].to_numpy()
    step_val = val["n_seen"].to_numpy()

    val_age = add_break_age(val)
    target = val_age["target"].to_numpy()
    age = val_age["break_age"].to_numpy()
    fresh = ((target == 1) & (age >= 0) & (age <= 20)) | (target == 0)
    mid_loss = (step_val >= 140) & (step_val <= 220)

    old_models = {
        "original": (joblib.load(RESEARCH / "model.joblib"), base_cols),
        "shallow": (joblib.load(RESOURCES / "model_depvar_shallow_l2_03.joblib"), current_cols),
        "fast": (joblib.load(RESOURCES / "model_fast_200.joblib"), current_cols),
        "age_zone": (joblib.load(WORK / "break_age_age_zone_tau10_amp4.joblib"), current_cols),
    }
    old_preds = {name: model.predict_proba(val[cols])[:, 1] for name, (model, cols) in old_models.items()}
    baseline = np.empty(len(val), dtype=np.float64)
    baseline[step_val <= 30] = calibrate(old_preds["original"][step_val <= 30], 0.5, 1.0)
    baseline[(step_val > 30) & (step_val <= 115)] = calibrate(old_preds["shallow"][(step_val > 30) & (step_val <= 115)], -0.5, 1.5)
    baseline[step_val > 115] = 0.25 * old_preds["fast"][step_val > 115] + 0.75 * old_preds["age_zone"][step_val > 115]
    print(
        f"baseline={ts_auc(step_val, y_val, monotone_by_series(val, baseline)):.6f} "
        f"fresh={slice_score(val_age, monotone_by_series(val, baseline), fresh):.6f} "
        f"mid_loss={slice_score(val_age, monotone_by_series(val, baseline), mid_loss):.6f}",
        flush=True,
    )

    train_age = add_break_age(train)
    train_age_values = np.nan_to_num(train_age["break_age"].to_numpy(), nan=1e9)
    positive_mask = y_train == 1
    zone = (step_train >= 140) & (step_train <= 220)
    sample_weight = np.ones(len(train), dtype=np.float64)
    sample_weight[positive_mask] *= 1.0 + 4.0 * np.exp(-train_age_values[positive_mask] / 10.0)
    sample_weight[zone] *= 3.0

    configs = [
        ("restart_age_zone_fast160", full_cols, 160, 0.06),
        ("restart_age_zone_fast200", full_cols, 200, 0.055),
        ("restart_only_age_zone_fast160", base_cols + restart_cols, 160, 0.06),
    ]
    preds = {}
    for name, cols, max_iter, lr in configs:
        t0 = time.time()
        model = HistGradientBoostingClassifier(
            max_iter=max_iter,
            learning_rate=lr,
            min_samples_leaf=100,
            l2_regularization=0.01,
            early_stopping=False,
            random_state=42,
        )
        model.fit(train[cols], y_train, sample_weight=sample_weight)
        pred = model.predict_proba(val[cols])[:, 1]
        preds[name] = pred
        mono = monotone_by_series(val, pred)
        print(
            f"{name} cols={len(cols)} raw={ts_auc(step_val, y_val, pred):.6f} "
            f"mono={ts_auc(step_val, y_val, mono):.6f} fresh={slice_score(val_age, mono, fresh):.6f} "
            f"mid_loss={slice_score(val_age, mono, mid_loss):.6f} seconds={time.time() - t0:.1f}",
            flush=True,
        )
        joblib.dump(model, WORK / f"{name}.joblib")

    results = []
    for name, pred in preds.items():
        for w in (0.25, 0.5, 0.75, 1.0):
            late = (1.0 - w) * old_preds["fast"] + w * pred
            switched = np.empty(len(val), dtype=np.float64)
            switched[step_val <= 30] = calibrate(old_preds["original"][step_val <= 30], 0.5, 1.0)
            switched[(step_val > 30) & (step_val <= 115)] = calibrate(old_preds["shallow"][(step_val > 30) & (step_val <= 115)], -0.5, 1.5)
            switched[step_val > 115] = late[step_val > 115]
            mono = monotone_by_series(val, switched)
            results.append((ts_auc(step_val, y_val, mono), name, w, slice_score(val_age, mono, fresh), slice_score(val_age, mono, mid_loss)))
    # Current best in the same result table.
    results.append((ts_auc(step_val, y_val, monotone_by_series(val, baseline)), "current_age_zone", 0.75, slice_score(val_age, monotone_by_series(val, baseline), fresh), slice_score(val_age, monotone_by_series(val, baseline), mid_loss)))
    print("top_restart_lr")
    for score, name, w, fresh_score, mid_score in sorted(results, reverse=True)[:25]:
        print(f"score={score:.6f} late={name} weight={w} fresh={fresh_score:.6f} mid_loss={mid_score:.6f}", flush=True)
    print(f"elapsed_total={time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
