import numpy as np


DIST_WINDOWS = (20, 50, 100, 200)
V2_WINDOWS = (5, 10, 20, 40, 80, 160)
COMPARE_WINDOWS = (10, 20, 50, 100)
ACF_LAGS = (1, 2, 5)
ACF_WINDOWS = (50, 100)
SIGN_WINDOWS = (20, 50, 100)
CDF_PROBS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
Q_PROBS = (0.1, 0.25, 0.5, 0.75, 0.9)


def _acf_lag(x, lag):
    x = np.asarray(x, dtype=float)
    if len(x) <= lag + 2:
        return 0.0
    a = x[lag:]
    b = x[:-lag]
    if np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return 0.0
    value = float(np.corrcoef(a, b)[0, 1])
    return 0.0 if np.isnan(value) else value


def summarize_historical(x_hist):
    x_hist = np.asarray(x_hist, dtype=float)

    mean = x_hist.mean()
    std = x_hist.std()
    var = x_hist.var()
    skew = ((x_hist - mean) ** 3).mean() / (std ** 3 + 1e-8)
    kurt = ((x_hist - mean) ** 4).mean() / (std ** 4 + 1e-8) - 3

    acf1 = _acf_lag(x_hist, 1)
    q_values = {q: float(np.quantile(x_hist, q)) for q in Q_PROBS}
    hist_sign_change = (
        float(np.mean(np.sign(x_hist[1:]) != np.sign(x_hist[:-1])))
        if len(x_hist) > 1
        else 0.0
    )

    return {
        "hist_mean": mean,
        "hist_std": std,
        "hist_var": var,
        "hist_skew": skew,
        "hist_kurt": kurt,
        "hist_acf1": acf1,
        "hist_median": np.median(x_hist),
        "hist_q05": np.quantile(x_hist, 0.05),
        "hist_q95": np.quantile(x_hist, 0.95),
        "hist_dist_quantiles": np.quantile(x_hist, CDF_PROBS),
        "hist_q": q_values,
        "hist_iqr": max(q_values[0.75] - q_values[0.25], 1e-8),
        "hist_wide": max(q_values[0.9] - q_values[0.1], 1e-8),
        "hist_acf_by_lag": {lag: _acf_lag(x_hist, lag) for lag in ACF_LAGS},
        "hist_sign_change": hist_sign_change,
    }


class OnlineDetector:
    def __init__(self, hist_summary):
        self.hist = hist_summary
        self.values_seen = []
        self.cum_sum = [0.0]
        self.cum_sumsq = [0.0]

    def _window_stats(self, n, length):
        s = self.cum_sum[n] - self.cum_sum[n - length]
        ss = self.cum_sumsq[n] - self.cum_sumsq[n - length]
        mean = s / length
        var = max(ss / length - mean * mean, 1e-12)
        return mean, var

    def _acf_window_diff(self, seen, lag, window):
        if len(seen) <= lag + 2:
            return 0.0
        recent = seen[-window:] if len(seen) > window else seen
        return _acf_lag(recent, lag) - self.hist["hist_acf_by_lag"][lag]

    def _base_features(self, seen, n):
        hm = self.hist["hist_mean"]
        hs = self.hist["hist_std"] + 1e-8
        hv = self.hist["hist_var"] + 1e-8

        mean_now = seen.mean()
        std_now = seen.std() if n > 1 else 0.0
        skew_now = ((seen - mean_now) ** 3).mean() / (std_now ** 3 + 1e-8) if n > 1 else 0.0
        kurt_now = ((seen - mean_now) ** 4).mean() / (std_now ** 4 + 1e-8) - 3 if n > 1 else 0.0

        deviations = seen - hm
        cusum = np.cumsum(deviations)
        cusum_max = np.max(np.abs(cusum)) / hs
        cusum_last = cusum[-1] / hs

        acf1_now = _acf_lag(seen, 1)

        z = (seen - hm) / hs
        frac_tail_2 = (np.abs(z) > 2).mean()
        frac_tail_3 = (np.abs(z) > 3).mean()
        max_abs_z = np.max(np.abs(z))

        scan_max_t = 0.0
        scan_max_logvar = 0.0
        scan_argmax_len = 0
        for length in (5, 10, 20, 40, 80, 160, 320, 640):
            if length > n:
                break
            mean_w, var_w = self._window_stats(n, length)
            t_value = abs(mean_w - hm) / (hs / np.sqrt(length))
            if t_value > scan_max_t:
                scan_max_t = t_value
                scan_argmax_len = length

            logvar = abs(np.log(var_w / hv)) * np.sqrt(length / 2.0)
            if logvar > scan_max_logvar:
                scan_max_logvar = logvar

        w20 = seen[-20:]
        w50 = seen[-50:]

        return {
            "n_seen": n,
            "log_n": np.log(n + 1),
            "mean_diff": mean_now - hm,
            "std_ratio": (std_now + 1e-8) / hs,
            "skew_diff": skew_now - self.hist["hist_skew"],
            "kurt_diff": kurt_now - self.hist["hist_kurt"],
            "cusum_max": cusum_max,
            "cusum_last": cusum_last,
            "mosum_20": w20.mean() - hm,
            "mosum_50": w50.mean() - hm,
            "std_ratio_w20": (w20.std() + 1e-8) / hs if len(w20) > 1 else 0.0,
            "std_ratio_w50": (w50.std() + 1e-8) / hs if len(w50) > 1 else 0.0,
            "acf1_diff": acf1_now - self.hist["hist_acf1"],
            "frac_tail_2": frac_tail_2,
            "frac_tail_3": frac_tail_3,
            "max_abs_z": max_abs_z,
            "t_stat": (mean_now - hm) / (hs / np.sqrt(n) + 1e-8),
            "scan_max_t": scan_max_t,
            "scan_max_logvar": scan_max_logvar,
            "scan_argmax_frac": scan_argmax_len / n,
        }

    def _distribution_features(self, seen, n):
        hs = self.hist["hist_std"] + 1e-8
        hist_quantiles = self.hist["hist_dist_quantiles"]
        hist_q = self.hist["hist_q"]
        hist_iqr = self.hist["hist_iqr"]
        hist_wide = self.hist["hist_wide"]

        feats = {}
        for window in DIST_WINDOWS:
            min_periods = max(5, min(window, 10))
            length = min(n, window)
            recent = seen[-length:]

            diffs = []
            for prob, threshold in zip(CDF_PROBS, hist_quantiles):
                diffs.append(float(np.mean(recent <= threshold) - prob))
            diffs = np.asarray(diffs)
            ks_raw = float(np.max(np.abs(diffs)))

            prefix = f"dist__"
            feats[f"{prefix}ks_w{window}"] = ks_raw * np.sqrt(length)
            feats[f"{prefix}ks_raw_w{window}"] = ks_raw
            feats[f"{prefix}cdf_low_shift_w{window}"] = float(diffs[0])
            feats[f"{prefix}cdf_mid_shift_w{window}"] = float(diffs[4])
            feats[f"{prefix}cdf_high_shift_w{window}"] = float(diffs[-1])
            feats[f"{prefix}cdf_l2_w{window}"] = float(np.sqrt(np.mean(diffs * diffs)) * np.sqrt(length))

            if n < min_periods:
                q10 = q25 = q50 = q75 = q90 = 0.0
            else:
                q10, q25, q50, q75, q90 = np.quantile(recent, Q_PROBS)

            feats[f"{prefix}median_z_w{window}"] = (q50 - hist_q[0.5]) / hs
            feats[f"{prefix}iqr_ratio_w{window}"] = (q75 - q25) / hist_iqr
            feats[f"{prefix}wide_ratio_w{window}"] = (q90 - q10) / hist_wide
            feats[f"{prefix}q_asym_w{window}"] = ((q90 - q50) - (q50 - q10)) / hs
            feats[f"{prefix}quantile_l1_w{window}"] = (
                abs(q10 - hist_q[0.1])
                + abs(q25 - hist_q[0.25])
                + abs(q50 - hist_q[0.5])
                + abs(q75 - hist_q[0.75])
                + abs(q90 - hist_q[0.9])
            ) / (5.0 * hs)

            edges = [-np.inf, *hist_quantiles.tolist(), np.inf]
            chi_terms = []
            for lo, hi in zip(edges[:-1], edges[1:]):
                freq = float(np.mean((recent > lo) & (recent <= hi)))
                chi_terms.append((freq - 0.1) ** 2 / 0.1)
            feats[f"{prefix}decile_chi_w{window}"] = float(np.sum(chi_terms) * length)

        return feats

    def _depvar_features(self, seen, n):
        hs = self.hist["hist_std"] + 1e-8
        hv = self.hist["hist_var"] + 1e-8
        feats = {}

        for lag in ACF_LAGS:
            for window in ACF_WINDOWS:
                feats[f"v2__acf{lag}_diff_w{window}"] = self._acf_window_diff(seen, lag, window)

        if n > 1:
            signs = np.sign(seen)
            changes = (signs[1:] != signs[:-1]).astype(float)
        else:
            changes = np.asarray([], dtype=float)
        for window in SIGN_WINDOWS:
            if len(changes) == 0:
                rate = 0.0
            else:
                rate = float(np.mean(changes[-window:]))
            feats[f"v2__sign_change_diff_w{window}"] = rate - self.hist["hist_sign_change"]

        for window in V2_WINDOWS:
            length = min(n, window)
            mean_w, var_w = self._window_stats(n, length)
            feats[f"v2__var_z_w{window}"] = abs(np.log(var_w / hv)) * np.sqrt(max(length, 2) / 2.0)
            feats[f"v2__std_ratio_w{window}_v2"] = np.sqrt(var_w) / hs

        for window in COMPARE_WINDOWS:
            mean_name = f"v2__var_recent_vs_prev_w{window}"
            if n >= 2 * window:
                mean_recent, var_recent = self._window_stats(n, window)
                mean_prev, var_prev = self._window_stats(n - window, window)
                _ = mean_recent, mean_prev
                feats[mean_name] = abs(np.log(var_recent / var_prev)) * np.sqrt(window / 2.0)
            else:
                feats[mean_name] = 0.0

        return feats

    def consume(self, x, include_distribution=True, include_depvar=True):
        self.values_seen.append(float(x))
        self.cum_sum.append(self.cum_sum[-1] + float(x))
        self.cum_sumsq.append(self.cum_sumsq[-1] + float(x) * float(x))

        seen = np.asarray(self.values_seen, dtype=float)
        n = len(seen)

        feats = self._base_features(seen, n)
        if include_distribution:
            feats.update(self._distribution_features(seen, n))
        if include_depvar:
            feats.update(self._depvar_features(seen, n))
        return feats


def build_rows_for_series(series_id, x_series, y_series=None):
    hist_values = x_series[x_series["period"] == 1]["value"].values
    hist_summary = summarize_historical(hist_values)

    online_data = x_series[x_series["period"] == 2]
    detector = OnlineDetector(hist_summary)

    rows = []
    for time_idx, value in zip(online_data.index, online_data["value"]):
        feats = detector.consume(value)
        feats["id"] = series_id
        feats["time"] = time_idx
        if y_series is not None:
            feats["target"] = y_series.loc[time_idx]
        rows.append(feats)

    return rows
