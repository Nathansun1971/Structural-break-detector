from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier


RESEARCH = Path("/Users/nathansun/Desktop/adia-structural-break")
WORK = Path("/Users/nathansun/Documents/Structural Break Proj")
SUBMISSION_RESOURCES = Path("/Users/nathansun/Desktop/structural-break-real-time-guessing-guy/resources")


def get_v2_groups(columns):
    variance = [c for c in columns if c.startswith(("var_", "std_ratio_"))]
    autocorr = [c for c in columns if c.startswith("acf")]
    sign_change = [c for c in columns if c.startswith("sign_change")]
    dependence = sorted(set(autocorr + sign_change))
    return sorted(set(dependence + variance))


def main():
    base = pd.read_parquet(RESEARCH / "data/train_features.parquet")
    v2 = pd.read_parquet(WORK / "v2_extra_features.parquet")
    dist = pd.read_parquet(WORK / "distribution_features.parquet")
    splits = pd.read_parquet(RESEARCH / "data/split_ids.parquet")

    old_model = joblib.load(RESEARCH / "model.joblib")
    base_features = list(old_model.feature_names_in_)
    depvar_cols = [f"v2__{c}" for c in get_v2_groups(v2.columns)]
    dist_cols = [f"dist__{c}" for c in dist.columns]
    features = base_features + dist_cols + depvar_cols

    df = pd.concat(
        [
            base.reset_index(drop=True),
            dist.add_prefix("dist__").reset_index(drop=True),
            v2.add_prefix("v2__").reset_index(drop=True),
        ],
        axis=1,
    ).merge(splits, on="id", how="inner")

    train = df[df["split"] == "train"]
    X_train = train[features]
    y_train = train["target"].to_numpy()

    specs = [
        (
            "model_depvar_leaf100.joblib",
            dict(max_iter=450, learning_rate=0.045, min_samples_leaf=100, l2_regularization=0.01, early_stopping=False, random_state=42),
        ),
        (
            "model_depvar_shallow_l2_03.joblib",
            dict(max_iter=600, learning_rate=0.035, max_leaf_nodes=15, l2_regularization=0.03, early_stopping=False, random_state=42),
        ),
    ]

    SUBMISSION_RESOURCES.mkdir(parents=True, exist_ok=True)
    for filename, params in specs:
        model = HistGradientBoostingClassifier(**params)
        model.fit(X_train, y_train)
        path = SUBMISSION_RESOURCES / filename
        joblib.dump(model, path)
        print(f"saved {path} features={len(features)}")


if __name__ == "__main__":
    main()
