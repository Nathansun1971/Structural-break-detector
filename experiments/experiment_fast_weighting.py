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


def depvar_cols(columns):
    variance = [c for c in columns if c.startswith(("var_", "std_ratio_"))]
    autocorr = [c for c in columns if c.startswith("acf")]
    sign_change = [c for c in columns if c.startswith("sign_change")]
    return sorted(set(variance + autocorr + sign_change))


def step_pair_weights(frame):
    counts = frame.groupby("n_seen")["target"].agg(["sum", "count"])
    counts["neg"] = counts["count"] - counts["sum"]
    counts["w"] = (counts["sum"] * counts["neg"]) / counts["count"].clip(lower=1)
    w = frame["n_seen"].map(counts["w"]).to_numpy(dtype=float)
    return w / np.mean(w)


def class_balance_weights(frame):
    y = frame["target"].to_numpy()
    p = y.mean()
    w = np.where(y == 1, 0.5 / p, 0.5 / (1.0 - p))
    return w / np.mean(w)


def early_step_weights(frame):
    n = frame["n_seen"].to_numpy()
    w = np.ones(len(frame), dtype=float)
    w[n <= 25] = 1.5
    w[(n > 25) & (n <= 100)] = 1.2
    w[n > 500] = 0.8
    return w / np.mean(w)


def age_weights(frame):
    first_break = frame.loc[frame["target"] == 1].groupby("id")["n_seen"].min().rename("break_step")
    tmp = frame[["id", "n_seen", "target"]].merge(first_break, on="id", how="left")
    age = (tmp["n_seen"] - tmp["break_step"]).fillna(-1).to_numpy()
    y = tmp["target"].to_numpy()
    w = np.ones(len(frame), dtype=float)
    w[(y == 1) & (age < 5)] = 0.5
    w[(y == 1) & (age >= 25)] = 1.25
    return w / np.mean(w)


def main():
    started = time.time()
    base = pd.read_parquet(RESEARCH / "data/train_features.parquet")
    dist = pd.read_parquet(WORK / "distribution_features.parquet")
    v2 = pd.read_parquet(WORK / "v2_extra_features.parquet")
    splits = pd.read_parquet(RESEARCH / "data/split_ids.parquet")

    old_model = joblib.load(RESEARCH / "model.joblib")
    base_features = list(old_model.feature_names_in_)
    features = base_features + [f"dist__{c}" for c in dist.columns] + [f"v2__{c}" for c in depvar_cols(v2.columns)]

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
    X_train = train[features]
    y_train = train["target"].to_numpy()
    X_val = val[features]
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
    weights = {
        "none": None,
        "step_pairs": step_pair_weights(train),
        "class_balance": class_balance_weights(train),
        "early_steps": early_step_weights(train),
        "age": age_weights(train),
    }

    for name, sample_weight in weights.items():
        t0 = time.time()
        model = HistGradientBoostingClassifier(**params)
        model.fit(X_train, y_train, sample_weight=sample_weight)
        pred = model.predict_proba(X_val)[:, 1]
        raw = ts_auc(step_val, y_val, pred)
        mono = ts_auc(step_val, y_val, monotone_by_series(val, pred))
        print(f"fast200_weight_{name} raw={raw:.6f} mono={mono:.6f} seconds={time.time() - t0:.1f}", flush=True)

    print(f"elapsed_total {time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
