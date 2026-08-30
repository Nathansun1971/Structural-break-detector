import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier


RESEARCH = Path("/Users/nathansun/Desktop/adia-structural-break")
WORK = Path("/Users/nathansun/Documents/Structural Break Proj")
RESOURCES = Path("/Users/nathansun/Desktop/structural-break-real-time-guessing-guy/resources")


def make_fast_ts_auc(step, y_true):
    groups = []
    step = np.asarray(step)
    y_true = np.asarray(y_true)
    for value in np.unique(step):
        idx = np.flatnonzero(step == value)
        y = y_true[idx].astype(bool)
        n_pos = int(y.sum())
        n_neg = len(y) - n_pos
        if n_pos and n_neg:
            groups.append((idx, y, n_pos, n_neg, n_pos * n_neg))
    total_weight = sum(item[4] for item in groups)

    def score(y_score):
        weighted = 0.0
        for idx, y, n_pos, n_neg, weight in groups:
            ranks = rankdata(y_score[idx], method="average")
            pos_rank_sum = ranks[y].sum()
            auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
            weighted += auc * weight
        return float(weighted / total_weight)

    return score


def make_monotone(frame, fresh_after=5):
    order_frame = frame[["id", "n_seen"]].copy()
    order_frame["_pos"] = np.arange(len(frame))
    order_frame = order_frame.sort_values(["id", "n_seen"])
    order = order_frame["_pos"].to_numpy()
    ids = order_frame["id"].to_numpy()
    steps = order_frame["n_seen"].to_numpy()
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    ends = np.r_[starts[1:], len(order)]

    def transform(score):
        sorted_score = np.asarray(score)[order]
        sorted_out = np.empty_like(sorted_score)
        for start, end in zip(starts, ends):
            current = 0.0
            for pos in range(start, end):
                value = float(sorted_score[pos])
                if steps[pos] <= fresh_after:
                    sorted_out[pos] = value
                    continue
                current = max(current, value)
                sorted_out[pos] = current
        out = np.empty_like(sorted_out)
        out[order] = sorted_out
        return out

    return transform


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
    return make_fast_ts_auc(sub["n_seen"].to_numpy(), sub["target"].to_numpy())(score[mask])


def build_current_raw(step, preds):
    raw = np.empty(len(step), dtype=np.float64)
    early = step <= 30
    mid_early = (step > 30) & (step <= 60)
    mid_late = (step > 60) & (step <= 115)
    late = step > 115

    raw[early] = calibrate(preds["original"][early], 0.5, 1.0)
    mid_blend = 0.6 * preds["shallow"] + 0.4 * preds["fresh_mid"]
    raw[mid_early] = calibrate(mid_blend[mid_early], -0.85, 1.85)
    raw[mid_late] = calibrate(preds["shallow"][mid_late], -0.85, 1.85)
    late_blend = 0.6 * preds["age_zone"] + 0.4 * preds["targeted_l2"]
    raw[late] = calibrate(late_blend[late], 0.0, 0.9)
    return raw


def main():
    started = time.time()
    base = pd.read_parquet(RESEARCH / "data/train_features.parquet")
    splits = pd.read_parquet(RESEARCH / "data/split_ids.parquet")
    base = base.merge(splits, on="id", how="inner")

    train_mask = (base["split"].to_numpy() == "train") & (base["n_seen"].to_numpy() <= 115)
    val_mask = base["split"].to_numpy() == "val"
    val_mid_mask = val_mask & (base["n_seen"].to_numpy() > 30) & (base["n_seen"].to_numpy() <= 115)

    original = joblib.load(RESEARCH / "model.joblib")
    base_cols = list(original.feature_names_in_)

    print("loading feature tables", flush=True)
    dist = pd.read_parquet(WORK / "distribution_features.parquet")
    v2 = pd.read_parquet(WORK / "v2_extra_features.parquet")
    recent = pd.read_parquet(WORK / "recent_distribution_features.parquet")
    restart = pd.read_parquet(WORK / "restart_lr_features.parquet")
    seq = pd.read_parquet(WORK / "sequential_detector_features.parquet")

    current_v2_cols = [f"v2__{c}" for c in get_depvar_cols(v2.columns)]
    current_cols = base_cols + [f"dist__{c}" for c in dist.columns] + current_v2_cols

    train_parts = [
        base.loc[train_mask, base_cols].reset_index(drop=True),
        dist.loc[train_mask].add_prefix("dist__").reset_index(drop=True),
        v2.loc[train_mask].add_prefix("v2__").reset_index(drop=True),
        recent.loc[train_mask].add_prefix("recent__").reset_index(drop=True),
        restart.loc[train_mask].add_prefix("restart__").reset_index(drop=True),
        seq.loc[train_mask].add_prefix("seq__").reset_index(drop=True),
    ]
    val_mid_parts = [
        base.loc[val_mid_mask, base_cols].reset_index(drop=True),
        dist.loc[val_mid_mask].add_prefix("dist__").reset_index(drop=True),
        v2.loc[val_mid_mask].add_prefix("v2__").reset_index(drop=True),
        recent.loc[val_mid_mask].add_prefix("recent__").reset_index(drop=True),
        restart.loc[val_mid_mask].add_prefix("restart__").reset_index(drop=True),
        seq.loc[val_mid_mask].add_prefix("seq__").reset_index(drop=True),
    ]
    X_train_rich = pd.concat(train_parts, axis=1)
    X_val_mid_rich = pd.concat(val_mid_parts, axis=1)
    rich_cols = list(X_train_rich.columns)

    train_frame = base.loc[train_mask, ["id", "n_seen", "target"]].reset_index(drop=True)
    train_diag = add_break_age(train_frame)
    train_age = train_diag["break_age"].to_numpy()
    y_train = train_frame["target"].to_numpy()
    step_train = train_frame["n_seen"].to_numpy()

    val = base.loc[val_mask].copy().reset_index(drop=True)
    step = val["n_seen"].to_numpy()
    y = val["target"].to_numpy()
    score_fn = make_fast_ts_auc(step, y)
    mono = make_monotone(val, fresh_after=5)

    print("building current baseline", flush=True)
    val_current = pd.concat(
        [
            base.loc[val_mask, base_cols].reset_index(drop=True),
            dist.loc[val_mask].add_prefix("dist__").reset_index(drop=True),
            v2.loc[val_mask].add_prefix("v2__").reset_index(drop=True),
        ],
        axis=1,
    )
    models = {
        "original": (original, base_cols),
        "shallow": (joblib.load(RESOURCES / "model_depvar_shallow_l2_03.joblib"), current_cols),
        "fresh_mid": (joblib.load(WORK / "fresh_mid60_fast120.joblib"), current_cols),
        "age_zone": (joblib.load(WORK / "break_age_age_zone_tau10_amp4.joblib"), current_cols),
        "targeted_l2": (joblib.load(WORK / "late_variant_targeted_zone_l2_03.joblib"), current_cols),
    }
    preds = {}
    for name, (model, cols) in models.items():
        t0 = time.time()
        source = val_current if name != "original" else val
        preds[name] = model.predict_proba(source[cols])[:, 1]
        print(f"predicted {name} seconds={time.time() - t0:.1f}", flush=True)

    baseline_raw = build_current_raw(step, preds)
    early_invert_raw = baseline_raw.copy()
    early_invert_raw[step <= 5] = 1.0 - early_invert_raw[step <= 5]
    baseline_score = score_fn(mono(baseline_raw))
    early_invert_score = score_fn(mono(early_invert_raw))
    print(f"baseline={baseline_score:.6f} early_invert_candidate={early_invert_score:.6f}", flush=True)

    val_diag = add_break_age(val)
    val_age = val_diag["break_age"].to_numpy()
    target = val_diag["target"].to_numpy()
    step31_60 = (step > 30) & (step <= 60)
    step61_115 = (step > 60) & (step <= 115)
    fresh = ((target == 1) & (val_age >= 0) & (val_age <= 20)) | (target == 0)

    train_masks = {
        "all_le115": np.ones(len(train_frame), dtype=bool),
        "mid_only_31_115": step_train > 30,
        "fresh_or_unbroken_le115": (y_train == 0) | ((np.nan_to_num(train_age, nan=1e9) >= 0) & (np.nan_to_num(train_age, nan=1e9) <= 40)),
    }
    params_grid = {
        "shallow160": dict(max_iter=160, learning_rate=0.055, max_leaf_nodes=15, min_samples_leaf=80, l2_regularization=0.05, early_stopping=False, random_state=42),
        "fast180": dict(max_iter=180, learning_rate=0.05, min_samples_leaf=80, l2_regularization=0.03, early_stopping=False, random_state=42),
        "regularized220": dict(max_iter=220, learning_rate=0.04, max_leaf_nodes=21, min_samples_leaf=120, l2_regularization=0.08, early_stopping=False, random_state=42),
    }

    new_preds = {}
    for mask_name, mask in train_masks.items():
        for param_name, params in params_grid.items():
            name = f"rich_{mask_name}_{param_name}"
            t0 = time.time()
            sample_weight = np.ones(int(mask.sum()), dtype=np.float64)
            local_age = train_age[mask]
            local_y = y_train[mask]
            local_step = step_train[mask]
            positive = local_y == 1
            local_age_filled = np.nan_to_num(local_age, nan=1e9)
            sample_weight[positive] *= 1.0 + 4.0 * np.exp(-local_age_filled[positive] / 12.0)
            sample_weight[(local_step > 30) & (local_step <= 115)] *= 2.0

            model = HistGradientBoostingClassifier(**params)
            model.fit(X_train_rich.loc[mask, rich_cols], y_train[mask], sample_weight=sample_weight)
            pred_mid = model.predict_proba(X_val_mid_rich[rich_cols])[:, 1]
            new_preds[name] = pred_mid
            out_path = WORK / f"{name}.joblib"
            joblib.dump(model, out_path)

            candidate = baseline_raw.copy()
            candidate[val_mid_mask[val_mask]] = pred_mid
            score = score_fn(mono(candidate))
            print(
                f"{name} rows={int(mask.sum())} pos={int(y_train[mask].sum())} "
                f"replace_mid_score={score:.6f} "
                f"step31_60={slice_score(val_diag, mono(candidate), step31_60):.6f} "
                f"step61_115={slice_score(val_diag, mono(candidate), step61_115):.6f} "
                f"fresh={slice_score(val_diag, mono(candidate), fresh):.6f} "
                f"seconds={time.time() - t0:.1f} saved={out_path.name}",
                flush=True,
            )

    results = []
    val_mid_local_mask = val_mid_mask[val_mask]
    for name, pred_mid in new_preds.items():
        pred_full = np.zeros(len(val), dtype=np.float64)
        pred_full[val_mid_local_mask] = pred_mid
        for upper in (50, 60, 75, 90, 115):
            for w in (0.15, 0.3, 0.45, 0.6, 0.75, 1.0):
                for shift in (-1.0, -0.85, -0.65, -0.45, -0.25, 0.0):
                    for temp in (1.2, 1.5, 1.85, 2.2):
                        candidate = baseline_raw.copy()
                        use = (step > 30) & (step <= upper)
                        blend = (1.0 - w) * preds["shallow"] + w * pred_full
                        candidate[use] = calibrate(blend[use], shift, temp)
                        for early_name, raw_source in (
                            ("normal", candidate),
                            ("invert5", np.where(step <= 5, 1.0 - candidate, candidate)),
                        ):
                            score = mono(raw_source)
                            results.append(
                                (
                                    score_fn(score),
                                    name,
                                    upper,
                                    w,
                                    shift,
                                    temp,
                                    early_name,
                                    slice_score(val_diag, score, step31_60),
                                    slice_score(val_diag, score, step61_115),
                                    slice_score(val_diag, score, fresh),
                                )
                            )

    results.sort(reverse=True, key=lambda item: item[0])
    print("top_weak_zone_rich_feature_blends", flush=True)
    for row in results[:40]:
        score, name, upper, w, shift, temp, early_name, s31, s61, fresh_score = row
        print(
            f"score={score:.6f} model={name} upper={upper} w={w} shift={shift} temp={temp} "
            f"early={early_name} step31_60={s31:.6f} step61_115={s61:.6f} fresh={fresh_score:.6f}",
            flush=True,
        )
    print(f"elapsed_total={time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
