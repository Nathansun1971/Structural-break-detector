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
    features = base_cols + dist_cols + depvar_cols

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
    step_train = train["n_seen"].to_numpy()
    step_val = val["n_seen"].to_numpy()
    train_age = add_break_age(train)
    val_age = add_break_age(val)
    age_train = np.nan_to_num(train_age["break_age"].to_numpy(), nan=1e9)

    models = {
        "original": (joblib.load(RESEARCH / "model.joblib"), base_cols),
        "shallow": (joblib.load(RESOURCES / "model_depvar_shallow_l2_03.joblib"), features),
        "fast": (joblib.load(RESOURCES / "model_fast_200.joblib"), features),
        "fresh_mid": (joblib.load(WORK / "fresh_mid60_fast120.joblib"), features),
    }
    preds = {name: model.predict_proba(val[cols])[:, 1] for name, (model, cols) in models.items()}

    val_target = val_age["target"].to_numpy()
    val_break_age = val_age["break_age"].to_numpy()
    fresh = ((val_target == 1) & (val_break_age >= 0) & (val_break_age <= 20)) | (val_target == 0)
    mid_loss = (step_val >= 140) & (step_val <= 220)

    configs = [
        ("amp3_tau10_zone3", 3.0, 10.0, 3.0),
        ("amp4_tau8_zone3", 4.0, 8.0, 3.0),
        ("amp4_tau10_zone25", 4.0, 10.0, 2.5),
        ("amp4_tau10_zone35", 4.0, 10.0, 3.5),
        ("amp5_tau10_zone3", 5.0, 10.0, 3.0),
    ]
    late_preds = {}
    for name, amp, tau, zone_mult in configs:
        weights = np.ones(len(train), dtype=np.float64)
        positive = y_train == 1
        weights[positive] *= 1.0 + amp * np.exp(-age_train[positive] / tau)
        zone = (step_train >= 140) & (step_train <= 220)
        weights[zone] *= zone_mult

        t0 = time.time()
        model = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.055,
            min_samples_leaf=100,
            l2_regularization=0.01,
            early_stopping=False,
            random_state=42,
        )
        model.fit(train[features], y_train, sample_weight=weights)
        pred = model.predict_proba(val[features])[:, 1]
        late_preds[name] = pred
        mono = monotone_by_series(val, pred)
        print(
            f"{name} raw={ts_auc(step_val, y_val, pred):.6f} mono={ts_auc(step_val, y_val, mono):.6f} "
            f"fresh={slice_score(val_age, mono, fresh):.6f} mid_loss={slice_score(val_age, mono, mid_loss):.6f} "
            f"seconds={time.time() - t0:.1f}",
            flush=True,
        )
        joblib.dump(model, WORK / f"age_zone_finetune_{name}.joblib")

    results = []
    for late_name, late_pred in late_preds.items():
        for late_w in (0.65, 0.75, 0.85, 1.0):
            raw = np.empty(len(val), dtype=np.float64)
            raw[step_val <= 30] = calibrate(preds["original"][step_val <= 30], 0.5, 1.0)
            mid_31_60 = (step_val > 30) & (step_val <= 60)
            mid_61_115 = (step_val > 60) & (step_val <= 115)
            mid_blend = 0.55 * preds["shallow"] + 0.45 * preds["fresh_mid"]
            raw[mid_31_60] = calibrate(mid_blend[mid_31_60], -0.5, 1.5)
            raw[mid_61_115] = calibrate(preds["shallow"][mid_61_115], -0.5, 1.5)
            late_blend = (1.0 - late_w) * preds["fast"] + late_w * late_pred
            raw[step_val > 115] = late_blend[step_val > 115]
            mono = monotone_by_series(val, raw)
            results.append((ts_auc(step_val, y_val, mono), late_name, late_w, slice_score(val_age, mono, fresh), slice_score(val_age, mono, mid_loss)))

    print("top_age_zone_finetune")
    for score, late_name, late_w, fresh_score, mid_score in sorted(results, reverse=True)[:30]:
        print(f"score={score:.6f} late={late_name} late_w={late_w} fresh={fresh_score:.6f} mid_loss={mid_score:.6f}", flush=True)
    print(f"elapsed_total={time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
