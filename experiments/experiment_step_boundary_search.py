import itertools
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score


RESEARCH = Path("/Users/nathansun/Desktop/adia-structural-break")
WORK = Path("/Users/nathansun/Documents/Structural Break Proj")
SUBMISSION_RESOURCES = Path("/Users/nathansun/Desktop/structural-break-real-time-guessing-guy/resources")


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


def make_fast_ts_auc(step, y_true):
    groups = []
    step = np.asarray(step)
    y_true = np.asarray(y_true)
    for value in np.unique(step):
        idx = np.flatnonzero(step == value)
        y = y_true[idx]
        n_pos = int(y.sum())
        n_neg = len(y) - n_pos
        if n_pos == 0 or n_neg == 0:
            continue
        groups.append((idx, y.astype(bool), n_pos, n_neg, n_pos * n_neg))

    total_weight = sum(item[4] for item in groups)

    def score(y_score):
        y_score = np.asarray(y_score)
        weighted_sum = 0.0
        for idx, y, n_pos, n_neg, weight in groups:
            ranks = rankdata(y_score[idx], method="average")
            pos_rank_sum = ranks[y].sum()
            auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
            weighted_sum += auc * weight
        return float(weighted_sum / total_weight)

    return score


def monotone_by_series(frame, score):
    tmp = frame[["id", "n_seen"]].copy()
    tmp["score"] = score
    tmp = tmp.sort_values(["id", "n_seen"])
    tmp["mono"] = tmp.groupby("id")["score"].cummax()
    return tmp.sort_index()["mono"].to_numpy()


def make_fast_monotone(frame):
    order_frame = frame[["id", "n_seen"]].copy()
    order_frame["_pos"] = np.arange(len(frame))
    order_frame = order_frame.sort_values(["id", "n_seen"])
    order = order_frame["_pos"].to_numpy()
    ids_sorted = order_frame["id"].to_numpy()
    starts = np.r_[0, np.flatnonzero(ids_sorted[1:] != ids_sorted[:-1]) + 1]
    ends = np.r_[starts[1:], len(order)]

    def transform(score):
        sorted_score = np.asarray(score)[order].copy()
        for start, end in zip(starts, ends):
            sorted_score[start:end] = np.maximum.accumulate(sorted_score[start:end])
        out = np.empty_like(sorted_score)
        out[order] = sorted_score
        return out

    return transform


def get_depvar_cols(columns):
    variance = [c for c in columns if c.startswith(("var_", "std_ratio_"))]
    autocorr = [c for c in columns if c.startswith("acf")]
    sign_change = [c for c in columns if c.startswith("sign_change")]
    return sorted(set(variance + autocorr + sign_change))


def main():
    started = time.time()
    base = pd.read_parquet(RESEARCH / "data/train_features.parquet")
    dist = pd.read_parquet(WORK / "distribution_features.parquet")
    v2 = pd.read_parquet(WORK / "v2_extra_features.parquet")
    splits = pd.read_parquet(RESEARCH / "data/split_ids.parquet")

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
    fast_ts_auc = make_fast_ts_auc(step_val, y_val)
    fast_monotone = make_fast_monotone(val)

    models = {
        "original_base": joblib.load(RESEARCH / "model.joblib"),
        "fast_200": joblib.load(SUBMISSION_RESOURCES / "model_fast_200.joblib"),
        "leaf100": joblib.load(SUBMISSION_RESOURCES / "model_depvar_leaf100.joblib"),
        "shallow_l2_03": joblib.load(SUBMISSION_RESOURCES / "model_depvar_shallow_l2_03.joblib"),
    }

    preds = {}
    for name, model in models.items():
        t0 = time.time()
        cols = list(model.feature_names_in_)
        preds[name] = model.predict_proba(val[cols])[:, 1]
        print(
            f"{name} raw={ts_auc(step_val, y_val, preds[name]):.6f} "
            f"mono={ts_auc(step_val, y_val, monotone_by_series(val, preds[name])):.6f} "
            f"seconds={time.time() - t0:.1f}",
            flush=True,
        )

    first_edges = [20, 25, 30]
    second_edges = [85, 100, 115]
    third_edges = [260, 300, 350]
    choice_sets = {
        "prev_best": ("original_base", "shallow_l2_03", "fast_200", "leaf100"),
        "no_original": ("shallow_l2_03", "shallow_l2_03", "fast_200", "leaf100"),
        "fast_tail": ("original_base", "shallow_l2_03", "fast_200", "fast_200"),
        "leaf_late_tail": ("original_base", "shallow_l2_03", "leaf100", "leaf100"),
    }
    results = []
    for label, choices in choice_sets.items():
        for a, b, c in itertools.product(first_edges, second_edges, third_edges):
            if not (a < b < c):
                continue
            masks = [
                step_val <= a,
                (step_val > a) & (step_val <= b),
                (step_val > b) & (step_val <= c),
                step_val > c,
            ]
            switched = np.empty(len(val), dtype=np.float64)
            for mask, choice in zip(masks, choices):
                switched[mask] = preds[choice][mask]
            score = fast_ts_auc(fast_monotone(switched))
            results.append((score, label, a, b, c, choices))

    results.sort(reverse=True, key=lambda item: item[0])
    print("top_boundary_switches")
    for score, label, a, b, c, choices in results[:30]:
        print(f"score={score:.6f} label={label} edges=({a},{b},{c}) choices={choices}", flush=True)
    print(f"elapsed_total {time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
