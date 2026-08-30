import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


SUBMISSION = Path("/Users/nathansun/Desktop/structural-break-real-time-guessing-guy")
sys.path.insert(0, str(SUBMISSION))

from features import OnlineDetector, summarize_historical  # noqa: E402


def sigmoid(x):
    if x >= 0:
        z = np.exp(-x)
        return 1.0 / (1.0 + z)
    z = np.exp(x)
    return z / (1.0 + z)


def build_rows(limit_series=10):
    X = pd.read_parquet(SUBMISSION / "data/X_test.reduced.parquet")
    model = joblib.load(SUBMISSION / "resources/model_fast_200.joblib")
    feature_order = list(model.feature_names_in_)
    rows = []
    for sid in list(X.index.get_level_values("id").unique())[:limit_series]:
        g = X.loc[sid]
        hist = g[g["period"] == 1]["value"].to_numpy()
        online = g[g["period"] == 2]["value"].to_numpy()
        detector = OnlineDetector(summarize_historical(hist))
        for point in online:
            feats = detector.consume(point)
            rows.append(np.array([[feats[name] for name in feature_order]], dtype=float))
    return model, rows


def time_path(name, rows, fn):
    t0 = time.time()
    vals = [fn(row) for row in rows]
    elapsed = time.time() - t0
    print(f"{name} seconds={elapsed:.3f} per_point={elapsed / len(rows):.6f} first_last={vals[0]:.6f},{vals[-1]:.6f}")
    return np.asarray(vals)


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    model, rows = build_rows()
    print(f"rows={len(rows)}")

    proba = time_path("predict_proba", rows, lambda row: float(model.predict_proba(row)[0, 1]))

    if hasattr(model, "decision_function"):
        decision = time_path("decision_sigmoid", rows, lambda row: sigmoid(float(model.decision_function(row)[0])))
        print(f"max_abs_diff_decision={np.max(np.abs(proba - decision)):.12f}")

    raw = time_path("private_raw_predict_sigmoid", rows, lambda row: sigmoid(float(model._raw_predict(row)[0, 0])))
    print(f"max_abs_diff_raw={np.max(np.abs(proba - raw)):.12f}")


if __name__ == "__main__":
    main()
