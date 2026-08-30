import itertools
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


RESEARCH = Path("/Users/nathansun/Desktop/adia-structural-break")
WORK = Path("/Users/nathansun/Documents/Structural Break Proj")
SUBMISSION_RESOURCES = Path("/Users/nathansun/Desktop/structural-break-real-time-guessing-guy/resources")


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


def ts_auc_for_subset(frame, score, mask):
    sub = frame.loc[mask]
    if sub.empty:
        return np.nan
    return ts_auc(sub["n_seen"], sub["target"], score[mask])


def get_depvar_cols(columns):
    variance = [c for c in columns if c.startswith(("var_", "std_ratio_"))]
    autocorr = [c for c in columns if c.startswith("acf")]
    sign_change = [c for c in columns if c.startswith("sign_change")]
    return sorted(set(variance + autocorr + sign_change))


def make_bins(n_seen):
    return {
        "early_1_25": n_seen <= 25,
        "mid_26_100": (n_seen > 25) & (n_seen <= 100),
        "late_101_300": (n_seen > 100) & (n_seen <= 300),
        "tail_301_plus": n_seen > 300,
    }


def main():
    started = time.time()
    base = pd.read_parquet(RESEARCH / "data/train_features.parquet")
    dist = pd.read_parquet(WORK / "distribution_features.parquet")
    v2 = pd.read_parquet(WORK / "v2_extra_features.parquet")
    splits = pd.read_parquet(RESEARCH / "data/split_ids.parquet")

    depvar_cols = [f"v2__{c}" for c in get_depvar_cols(v2.columns)]
    dist_cols = [f"dist__{c}" for c in dist.columns]

    df = pd.concat(
        [
            base.reset_index(drop=True),
            dist.add_prefix("dist__").reset_index(drop=True),
            v2.add_prefix("v2__").reset_index(drop=True),
        ],
        axis=1,
    ).merge(splits, on="id", how="inner")

    val = df[df["split"] == "val"].copy()
    y_val = val["target"].to_numpy()
    step_val = val["n_seen"].to_numpy()
    bins = make_bins(step_val)

    models = {
        "original_base": joblib.load(RESEARCH / "model.joblib"),
        "fast_200": joblib.load(SUBMISSION_RESOURCES / "model_fast_200.joblib"),
        "leaf100": joblib.load(SUBMISSION_RESOURCES / "model_depvar_leaf100.joblib"),
        "shallow_l2_03": joblib.load(SUBMISSION_RESOURCES / "model_depvar_shallow_l2_03.joblib"),
    }

    preds = {}
    mono_preds = {}
    for name, model in models.items():
        t0 = time.time()
        features = list(model.feature_names_in_)
        pred = model.predict_proba(val[features])[:, 1]
        mono = monotone_by_series(val, pred)
        preds[name] = pred
        mono_preds[name] = mono
        print(
            f"{name} raw={ts_auc(step_val, y_val, pred):.6f} "
            f"mono={ts_auc(step_val, y_val, mono):.6f} seconds={time.time() - t0:.1f}",
            flush=True,
        )

    print("bin_scores_raw")
    for bin_name, mask in bins.items():
        print(f"bin {bin_name} rows={int(mask.sum())}")
        for model_name, pred in preds.items():
            print(f"  {model_name} raw={ts_auc_for_subset(val, pred, mask):.6f}")

    print("bin_scores_mono_curves")
    for bin_name, mask in bins.items():
        print(f"bin {bin_name} rows={int(mask.sum())}")
        for model_name, pred in mono_preds.items():
            print(f"  {model_name} mono_curve={ts_auc_for_subset(val, pred, mask):.6f}")

    model_names = list(preds)
    best_hard = (None, -1.0)
    # Hard switching: choose one raw model per step bin, then apply monotone.
    for choices in itertools.product(model_names, repeat=len(bins)):
        blended = np.zeros(len(val), dtype=float)
        for (bin_name, mask), choice in zip(bins.items(), choices):
            blended[mask] = preds[choice][mask]
        score = ts_auc(step_val, y_val, monotone_by_series(val, blended))
        if score > best_hard[1]:
            best_hard = (dict(zip(bins.keys(), choices)), score)
    print(f"best_hard_switch_then_mono score={best_hard[1]:.6f} choices={best_hard[0]}", flush=True)

    # Coarse weighted blend per bin among the three strongest newer models.
    blend_names = ["fast_200", "leaf100", "shallow_l2_03"]
    weight_grid = []
    for w1 in np.arange(0, 1.01, 0.25):
        for w2 in np.arange(0, 1.01, 0.25):
            w3 = 1.0 - w1 - w2
            if w3 >= -1e-9:
                weight_grid.append(np.array([w1, w2, w3]))

    # Search each bin independently by raw TS-AUC, then evaluate globally.
    chosen_weights = {}
    for bin_name, mask in bins.items():
        best_bin = (None, -1.0)
        for weights in weight_grid:
            pred = sum(weights[i] * preds[blend_names[i]] for i in range(3))
            score = ts_auc_for_subset(val, pred, mask)
            if score > best_bin[1]:
                best_bin = (weights, score)
        chosen_weights[bin_name] = best_bin[0]
        print(f"best_bin_weights {bin_name} weights={best_bin[0].tolist()} raw_bin={best_bin[1]:.6f}", flush=True)

    step_blend = np.zeros(len(val), dtype=float)
    for bin_name, mask in bins.items():
        weights = chosen_weights[bin_name]
        step_blend[mask] = sum(weights[i] * preds[blend_names[i]][mask] for i in range(3))
    print(
        f"bin_optimized_raw_then_mono score={ts_auc(step_val, y_val, monotone_by_series(val, step_blend)):.6f}",
        flush=True,
    )

    equal_new = np.mean([preds[n] for n in blend_names], axis=0)
    print(
        f"equal_new_raw_then_mono score={ts_auc(step_val, y_val, monotone_by_series(val, equal_new)):.6f}",
        flush=True,
    )
    print(f"elapsed_total {time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
