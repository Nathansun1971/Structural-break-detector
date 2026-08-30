import os
import warnings
import joblib
import numpy as np

from features import summarize_historical, OnlineDetector

warnings.filterwarnings("ignore", category=UserWarning)


def calibrate_score(score, shift, temperature):
    score = min(max(float(score), 1e-6), 1.0 - 1e-6)
    log_odds = np.log(score / (1.0 - score))
    return float(1.0 / (1.0 + np.exp(-(log_odds / temperature + shift))))


def sigmoid(raw_score):
    raw_score = float(raw_score)
    if raw_score >= 0.0:
        z = np.exp(-raw_score)
        return float(1.0 / (1.0 + z))
    z = np.exp(raw_score)
    return float(z / (1.0 + z))


def predict_score(model, row):
    if hasattr(model, "_raw_predict"):
        return sigmoid(model._raw_predict(row)[0, 0])
    return float(model.predict_proba(row)[0, 1])


def train(model_directory_path: str):
    """
    The models are trained locally and shipped in the resources directory,
    so there is nothing to do at training time on the platform.
    """
    pass


def infer(datasets, model_directory_path: str):
    models = {
        "original_base": joblib.load(os.path.join(model_directory_path, "model.joblib")),
        "shallow_l2_03": joblib.load(os.path.join(model_directory_path, "model_depvar_shallow_l2_03.joblib")),
        "fresh_mid60_fast120": joblib.load(os.path.join(model_directory_path, "model_fresh_mid60_fast120.joblib")),
        "break_age_zone_tau10_amp4": joblib.load(os.path.join(model_directory_path, "model_break_age_zone_tau10_amp4.joblib")),
        "targeted_zone_l2_03": joblib.load(os.path.join(model_directory_path, "model_targeted_zone_l2_03.joblib")),
    }
    feature_orders = {name: list(model.feature_names_in_) for name, model in models.items()}

    # Mark as ready
    yield

    for x_historical, x_online in datasets:
        hist_summary = summarize_historical(x_historical)
        detector = OnlineDetector(hist_summary)
        best_score_so_far = 0.0

        for point in x_online:
            n_seen = len(detector.values_seen) + 1
            if n_seen <= 30:
                model_name = "original_base"
                shift = 0.5
                temperature = 1.0
            elif n_seen <= 60:
                model_name = "shallow_l2_03"
                shift = -0.85
                temperature = 1.85
            elif n_seen <= 115:
                model_name = "shallow_l2_03"
                shift = -0.85
                temperature = 1.85
            else:
                model_name = "break_age_zone_tau10_amp4"
                shift = 0.0
                temperature = 0.9

            needs_full_features = model_name != "original_base"
            feats = detector.consume(
                point,
                include_distribution=needs_full_features,
                include_depvar=needs_full_features,
            )
            model = models[model_name]
            feature_order = feature_orders[model_name]
            row = np.array([[feats[name] for name in feature_order]], dtype=float)
            score = predict_score(model, row)
            if 30 < n_seen <= 60:
                fresh_mid_score = predict_score(models["fresh_mid60_fast120"], row)
                score = 0.6 * score + 0.4 * fresh_mid_score
            if model_name == "break_age_zone_tau10_amp4":
                targeted_late_score = predict_score(models["targeted_zone_l2_03"], row)
                score = 0.6 * score + 0.4 * targeted_late_score
            score = calibrate_score(score, shift, temperature)
            if n_seen <= 5:
                yield score
            else:
                best_score_so_far = max(best_score_so_far, score)
                yield best_score_so_far
