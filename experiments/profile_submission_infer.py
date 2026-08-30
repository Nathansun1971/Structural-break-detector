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


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    X = pd.read_parquet(SUBMISSION / "data/X_test.reduced.parquet")
    model = joblib.load(SUBMISSION / "resources/model_fast_200.joblib")
    feature_order = list(model.feature_names_in_)

    total_points = 0
    t_summary = 0.0
    t_features = 0.0
    t_row = 0.0
    t_predict = 0.0
    t_total = time.time()

    for sid in list(X.index.get_level_values("id").unique())[:20]:
        g = X.loc[sid]
        hist = g[g["period"] == 1]["value"].to_numpy()
        online = g[g["period"] == 2]["value"].to_numpy()

        t0 = time.time()
        detector = OnlineDetector(summarize_historical(hist))
        t_summary += time.time() - t0

        best = 0.0
        for point in online:
            t0 = time.time()
            feats = detector.consume(point)
            t_features += time.time() - t0

            t0 = time.time()
            row = np.array([[feats[name] for name in feature_order]], dtype=float)
            t_row += time.time() - t0

            t0 = time.time()
            score = model.predict_proba(row)[0, 1]
            t_predict += time.time() - t0
            best = max(best, float(score))
            total_points += 1

    elapsed = time.time() - t_total
    print(f"series=20 points={total_points} total_seconds={elapsed:.2f}")
    print(f"summary_seconds={t_summary:.2f}")
    print(f"features_seconds={t_features:.2f}")
    print(f"row_build_seconds={t_row:.2f}")
    print(f"predict_seconds={t_predict:.2f}")
    print(f"seconds_per_point={elapsed / total_points:.6f}")


if __name__ == "__main__":
    main()
