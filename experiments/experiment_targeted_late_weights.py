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

    existing = {
        "original": (joblib.load(RESEARCH / "model.joblib"), base_cols),
        "shallow": (joblib.load(RESOURCES / "model_depvar_shallow_l2_03.joblib"), features),
        "fast": (joblib.load(RESOURCES / "model_fast_200.joblib"), features),
    }
    existing_preds = {name: model.predict_proba(val[cols])[:, 1] for name, (model, cols) in existing.items()}

    baseline = np.empty(len(val), dtype=np.float64)
    baseline[step_val <= 30] = calibrate(existing_preds["original"][step_val <= 30], 0.5, 1.0)
    baseline[(step_val > 30) & (step_val <= 115)] = calibrate(existing_preds["shallow"][(step_val > 30) & (step_val <= 115)], -0.5, 1.5)
    baseline[step_val > 115] = existing_preds["fast"][step_val > 115]
    baseline_mono = monotone_by_series(val, baseline)
    mid_loss_mask = (step_val >= 140) & (step_val <= 220)
    print(f"baseline overall={ts_auc(step_val, y_val, baseline_mono):.6f} mid_loss={slice_score(val, baseline_mono, mid_loss_mask):.6f}", flush=True)

    configs = [
        ("zone_w2", 2.0, 1.0),
        ("zone_w3", 3.0, 1.0),
        ("zone_pos_w2", 2.0, 1.5),
        ("zone_pos_w3", 3.0, 2.0),
    ]
    preds = {}
    for name, zone_weight, pos_weight in configs:
        sample_weight = np.ones(len(train), dtype=np.float64)
        zone = (step_train >= 140) & (step_train <= 220)
        sample_weight[zone] *= zone_weight
        sample_weight[(zone) & (y_train == 1)] *= pos_weight
        t0 = time.time()
        model = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.055,
            min_samples_leaf=100,
            l2_regularization=0.01,
            early_stopping=False,
            random_state=42,
        )
        model.fit(train[features], y_train, sample_weight=sample_weight)
        pred = model.predict_proba(val[features])[:, 1]
        preds[name] = pred
        mono = monotone_by_series(val, pred)
        print(
            f"{name} raw={ts_auc(step_val, y_val, pred):.6f} mono={ts_auc(step_val, y_val, mono):.6f} "
            f"mid_loss_mono={slice_score(val, mono, mid_loss_mask):.6f} seconds={time.time() - t0:.1f}",
            flush=True,
        )
        joblib.dump(model, WORK / f"targeted_late_{name}.joblib")

    results = []
    for late_name, late_pred in {"fast": existing_preds["fast"], **preds}.items():
        switched = np.empty(len(val), dtype=np.float64)
        switched[step_val <= 30] = calibrate(existing_preds["original"][step_val <= 30], 0.5, 1.0)
        switched[(step_val > 30) & (step_val <= 115)] = calibrate(existing_preds["shallow"][(step_val > 30) & (step_val <= 115)], -0.5, 1.5)
        switched[step_val > 115] = late_pred[step_val > 115]
        mono = monotone_by_series(val, switched)
        results.append((ts_auc(step_val, y_val, mono), late_name, slice_score(val, mono, mid_loss_mask)))
        for w in (0.25, 0.5, 0.75):
            blend_late = (1.0 - w) * existing_preds["fast"] + w * late_pred
            switched[step_val > 115] = blend_late[step_val > 115]
            mono = monotone_by_series(val, switched)
            results.append((ts_auc(step_val, y_val, mono), f"blend_{late_name}_{w}", slice_score(val, mono, mid_loss_mask)))

    print("top_targeted_late")
    for score, late_name, mid_loss in sorted(results, reverse=True)[:20]:
        print(f"score={score:.6f} late={late_name} mid_loss={mid_loss:.6f}", flush=True)
    print(f"elapsed_total={time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
