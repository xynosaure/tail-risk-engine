"""Parametric and semi-parametric distribution analysis for financial returns.

Covers:
- Lognormal horizon compounding and the mean-vs-median volatility drag wedge
- Student-t Maximum Likelihood Estimation (MLE) with Gaussian LR comparison and QQ data
- Pareto tail survival and the Hill estimator with Weissman quantile extrapolation
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _to_clean_array(values: pd.Series | np.ndarray | Sequence[float], name: str = "returns") -> np.ndarray:
    """Convert input to a clean finite 1-D float64 NumPy array."""
    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError(f"{name} must contain at least one finite observation.")
    return arr


def _validate_confidence(confidence: float) -> float:
    p = float(confidence)
    if not (0.0 < p < 1.0):
        raise ValueError(f"confidence must lie strictly in (0, 1), got {confidence!r}.")
    return p


def _extract_positive_losses(
    returns_or_losses: pd.Series | np.ndarray | Sequence[float],
    is_losses: bool = False,
) -> tuple[np.ndarray, int]:
    """Return sorted descending strictly positive losses and total observation count."""
    arr = _to_clean_array(returns_or_losses, name="returns_or_losses")
    n_total = int(arr.size)
    losses = arr if is_losses else -arr
    pos_losses = losses[losses > 0.0]
    if pos_losses.size < 3:
        raise ValueError(
            f"At least 3 strictly positive losses are required for Hill estimation, got {pos_losses.size}."
        )
    pos_sorted = np.sort(pos_losses)[::-1]
    return pos_sorted, n_total


# ---------------------------------------------------------------------------
# Lognormal Analysis (Volatility Drag & Mean-vs-Median Wedge)
# ---------------------------------------------------------------------------


def lognormal_pdf(
    x: float | np.ndarray | Sequence[float],
    mu: float,
    sigma: float,
) -> np.ndarray:
    """Evaluate the Lognormal(:math:`\\mu, \\sigma^2`) PDF where :math:`\\ln X \\sim \\mathcal{N}(\\mu, \\sigma^2)`."""
    sigma_f = float(sigma)
    if sigma_f <= 0.0:
        raise ValueError(f"sigma must be strictly positive, got {sigma!r}.")
    mu_f = float(mu)
    x_arr = np.asarray(x, dtype=float)
    out = np.zeros_like(x_arr, dtype=float)
    pos = x_arr > 0.0
    if np.any(pos):
        xp = x_arr[pos]
        out[pos] = np.exp(-0.5 * ((np.log(xp) - mu_f) / sigma_f) ** 2) / (
            xp * sigma_f * np.sqrt(2.0 * np.pi)
        )
    return out


def analyze_lognormal_prices(
    prices_or_log_returns: pd.Series | np.ndarray | Sequence[float],
    horizon_days: int = 252,
    is_log_returns: bool = False,
) -> dict[str, Any]:
    """Analyze Lognormal compounding over ``horizon_days`` trading days.

    Under geometric Brownian motion (:math:`r_t = \\ln(P_t/P_{t-1}) \\sim \\mathcal{N}(\\mu_d, \\sigma_d^2)`),
    the :math:`H`-day gross return :math:`G_H = P_{t+H}/P_t` is Lognormal with parameters
    :math:`\\mu_H = H \\mu_d` and :math:`\\sigma_H = \\sqrt{H} \\sigma_d`, yielding:

    - Theoretical Mean: :math:`\\exp(\\mu_H + \\sigma_H^2 / 2)`
    - Theoretical Median: :math:`\\exp(\\mu_H)`
    - Exact Mean/Median Ratio: :math:`\\exp(\\sigma_H^2 / 2)`

    Both rolling and non-overlapping empirical :math:`H`-day gross returns are computed
    to validate the theoretical volatility-drag / skewness wedge directly on the data.
    """
    h = int(horizon_days)
    if h < 1:
        raise ValueError(f"horizon_days must be >= 1, got {horizon_days!r}.")

    if isinstance(prices_or_log_returns, pd.Series):
        s = pd.to_numeric(prices_or_log_returns, errors="coerce").dropna().sort_index()
    else:
        arr = _to_clean_array(prices_or_log_returns, name="prices_or_log_returns")
        s = pd.Series(arr)

    if is_log_returns:
        log_ret = s[np.isfinite(s)].astype(float)
        if log_ret.size < 2:
            raise ValueError("At least 2 log-return observations are required.")
        rolling_log_h = log_ret.rolling(window=h, min_periods=h).sum().dropna()
        gross_rolling = np.exp(rolling_log_h.to_numpy(dtype=float))
        # Non-overlapping blocks of length h
        n_blocks = len(log_ret) // h
        if n_blocks >= 1:
            trimmed = log_ret.to_numpy(dtype=float)[: n_blocks * h].reshape(n_blocks, h)
            gross_nonoverlap = np.exp(np.sum(trimmed, axis=1))
        else:
            gross_nonoverlap = np.array([], dtype=float)
    else:
        prices = s[np.isfinite(s) & (s > 0.0)].astype(float)
        if prices.size < 3:
            raise ValueError("At least 3 positive price observations are required.")
        log_ret = np.log(prices / prices.shift(1)).dropna()
        p_vals = prices.to_numpy(dtype=float)
        if p_vals.size > h:
            gross_rolling = p_vals[h:] / p_vals[:-h]
        else:
            gross_rolling = np.array([], dtype=float)
        # Non-overlapping H-day gross returns: P[h]/P[0], P[2h]/P[h], ...
        n_blocks = (p_vals.size - 1) // h
        if n_blocks >= 1:
            starts = np.arange(n_blocks) * h
            gross_nonoverlap = p_vals[starts + h] / p_vals[starts]
        else:
            gross_nonoverlap = np.array([], dtype=float)

    r_arr = log_ret.to_numpy(dtype=float)
    mu_daily = float(np.mean(r_arr))
    sigma_daily = float(np.std(r_arr, ddof=1))

    mu_h = float(mu_daily * h)
    sigma_h = float(sigma_daily * np.sqrt(h))

    theo_mean = float(np.exp(mu_h + 0.5 * sigma_h * sigma_h))
    theo_median = float(np.exp(mu_h))
    theo_mode = float(np.exp(mu_h - sigma_h * sigma_h))
    theo_ratio = float(np.exp(0.5 * sigma_h * sigma_h))
    theo_wedge_pct = float((theo_ratio - 1.0) * 100.0)

    if gross_rolling.size > 0:
        emp_roll_mean = float(np.mean(gross_rolling))
        emp_roll_median = float(np.median(gross_rolling))
        emp_roll_ratio = float(emp_roll_mean / emp_roll_median) if emp_roll_median > 0.0 else float(np.nan)
        emp_roll_wedge_pct = float((emp_roll_ratio - 1.0) * 100.0) if np.isfinite(emp_roll_ratio) else float(np.nan)
    else:
        emp_roll_mean = float(np.nan)
        emp_roll_median = float(np.nan)
        emp_roll_ratio = float(np.nan)
        emp_roll_wedge_pct = float(np.nan)

    if gross_nonoverlap.size > 0:
        emp_no_mean = float(np.mean(gross_nonoverlap))
        emp_no_median = float(np.median(gross_nonoverlap))
        emp_no_ratio = float(emp_no_mean / emp_no_median) if emp_no_median > 0.0 else float(np.nan)
        emp_no_wedge_pct = float((emp_no_ratio - 1.0) * 100.0) if np.isfinite(emp_no_ratio) else float(np.nan)
    else:
        emp_no_mean = float(np.nan)
        emp_no_median = float(np.nan)
        emp_no_ratio = float(np.nan)
        emp_no_wedge_pct = float(np.nan)

    return {
        "n_daily_returns": int(r_arr.size),
        "horizon_days": h,
        "mu_daily": mu_daily,
        "sigma_daily": sigma_daily,
        "mu_horizon": mu_h,
        "sigma_horizon": sigma_h,
        "volatility_drag": float(0.5 * sigma_h * sigma_h),
        "theoretical_mean": theo_mean,
        "theoretical_median": theo_median,
        "theoretical_mode": theo_mode,
        "theoretical_mean_to_median_ratio": theo_ratio,
        "theoretical_wedge_pct": theo_wedge_pct,
        "empirical_rolling_n": int(gross_rolling.size),
        "empirical_rolling_mean": emp_roll_mean,
        "empirical_rolling_median": emp_roll_median,
        "empirical_rolling_ratio": emp_roll_ratio,
        "empirical_rolling_wedge_pct": emp_roll_wedge_pct,
        "empirical_nonoverlap_n": int(gross_nonoverlap.size),
        "empirical_nonoverlap_mean": emp_no_mean,
        "empirical_nonoverlap_median": emp_no_median,
        "empirical_nonoverlap_ratio": emp_no_ratio,
        "empirical_nonoverlap_wedge_pct": emp_no_wedge_pct,
    }


# ---------------------------------------------------------------------------
# Student-t MLE & QQ-Plot Diagnostics
# ---------------------------------------------------------------------------


def _classify_student_t_regime(df: float) -> str:
    """Return a concise diagnostic regime label for fitted Student-t degrees of freedom."""
    if df <= 2.0:
        return "Extreme heavy tails (df <= 2: infinite variance & kurtosis)"
    if df <= 4.0:
        return "Heavy tails (2 < df <= 4: finite variance, infinite kurtosis)"
    if df <= 6.0:
        return "Moderately heavy equity tails (4 < df <= 6: finite kurtosis)"
    if df <= 15.0:
        return "Mildly heavy tails (6 < df <= 15)"
    return "Near-Gaussian tails (df > 15)"


def fit_student_t(
    returns: pd.Series | np.ndarray | Sequence[float],
) -> dict[str, Any]:
    """Fit a Student-t distribution via MLE and compare against a Gaussian MLE benchmark."""
    arr = _to_clean_array(returns)
    n = int(arr.size)
    if n < 5:
        raise ValueError(f"At least 5 observations are required to fit Student-t, got {n}.")

    df, loc, scale = stats.t.fit(arr)
    df_f, loc_f, scale_f = float(df), float(loc), float(scale)

    ll_t = float(np.sum(stats.t.logpdf(arr, df=df_f, loc=loc_f, scale=scale_f)))
    k_t = 3
    aic_t = float(2 * k_t - 2.0 * ll_t)
    bic_t = float(k_t * np.log(n) - 2.0 * ll_t)

    # Gaussian MLE uses population variance (ddof=0)
    gauss_loc = float(np.mean(arr))
    gauss_scale = float(np.std(arr, ddof=0))
    ll_g = float(np.sum(stats.norm.logpdf(arr, loc=gauss_loc, scale=gauss_scale)))
    k_g = 2
    aic_g = float(2 * k_g - 2.0 * ll_g)
    bic_g = float(k_g * np.log(n) - 2.0 * ll_g)

    lr_stat = float(max(0.0, 2.0 * (ll_t - ll_g)))
    lr_pvalue = float(stats.chi2.sf(lr_stat, df=1))

    return {
        "n_obs": n,
        "df": df_f,
        "loc": loc_f,
        "scale": scale_f,
        "log_likelihood": ll_t,
        "aic": aic_t,
        "bic": bic_t,
        "gauss_loc": gauss_loc,
        "gauss_scale": gauss_scale,
        "gauss_log_likelihood": ll_g,
        "gauss_aic": aic_g,
        "gauss_bic": bic_g,
        "delta_aic": float(aic_t - aic_g),
        "delta_bic": float(bic_t - bic_g),
        "lr_stat": lr_stat,
        "lr_pvalue": lr_pvalue,
        "infinite_variance": bool(df_f <= 2.0),
        "infinite_kurtosis": bool(df_f <= 4.0),
        "typical_equity_zone": bool(3.0 <= df_f <= 6.0),
        "regime_label": _classify_student_t_regime(df_f),
    }


def compute_qq_data(
    returns: pd.Series | np.ndarray | Sequence[float],
    student_t_params: tuple[float, float, float] | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute sorted empirical returns alongside theoretical Gaussian and Student-t quantiles."""
    arr = _to_clean_array(returns)
    n = int(arr.size)
    emp_raw = np.sort(arr)

    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 1.0
    emp_std = (emp_raw - mean) / (std if std > 0.0 else 1.0)

    probs = (np.arange(1, n + 1, dtype=float) - 0.5) / float(n)
    norm_std = stats.norm.ppf(probs)
    norm_raw = mean + std * norm_std

    if student_t_params is None:
        df_f, loc_f, scale_f = (float(v) for v in stats.t.fit(arr))
    elif isinstance(student_t_params, dict):
        df_f = float(student_t_params["df"])
        loc_f = float(student_t_params["loc"])
        scale_f = float(student_t_params["scale"])
    else:
        df_f, loc_f, scale_f = (float(v) for v in student_t_params)

    t_raw = stats.t.ppf(probs, df=df_f, loc=loc_f, scale=scale_f)
    t_std = (t_raw - mean) / (std if std > 0.0 else 1.0)

    return {
        "n_obs": n,
        "probabilities": probs,
        "empirical_raw": emp_raw,
        "normal_theoretical_raw": norm_raw,
        "student_t_theoretical_raw": t_raw,
        "empirical_std": emp_std,
        "normal_theoretical_std": norm_std,
        "student_t_theoretical_std": t_std,
        "student_t_params": {"df": df_f, "loc": loc_f, "scale": scale_f},
    }


# ---------------------------------------------------------------------------
# Pareto Survival & Hill Tail-Index Estimator
# ---------------------------------------------------------------------------


def pareto_survival(
    x: float | np.ndarray | Sequence[float],
    x_m: float,
    alpha: float,
) -> np.ndarray:
    """Pareto Type-I survival function :math:`P(X > x) = (x_m / x)^{\\alpha}` for :math:`x \\ge x_m`, else 1."""
    xm_f = float(x_m)
    alpha_f = float(alpha)
    if xm_f <= 0.0:
        raise ValueError(f"Scale threshold x_m must be strictly positive, got {x_m!r}.")
    if alpha_f <= 0.0:
        raise ValueError(f"Tail index alpha must be strictly positive, got {alpha!r}.")

    x_arr = np.asarray(x, dtype=float)
    safe_x = np.maximum(x_arr, xm_f)
    return np.where(x_arr >= xm_f, (xm_f / safe_x) ** alpha_f, 1.0)


def hill_estimator_grid(
    returns_or_losses: pd.Series | np.ndarray | Sequence[float],
    is_losses: bool = False,
    k_min: int = 10,
    k_max: int | None = None,
) -> pd.DataFrame:
    """Compute the exact Hill tail-index estimator across order-statistic counts ``k``.

    On strictly positive losses sorted descending :math:`X_{(1)} \\ge X_{(2)} \\ge \\dots \\ge X_{(n)}`:

    .. math::
        \\hat{\\alpha}(k) = \\left( \\frac{1}{k} \\sum_{i=1}^{k} \\ln \\frac{X_{(i)}}{X_{(k)}} \\right)^{-1}

    Asymptotic standard error is :math:`\\hat{\\alpha}(k) / \\sqrt{k}`.
    """
    pos_sorted, n_total = _extract_positive_losses(returns_or_losses, is_losses=is_losses)
    n_pos = int(pos_sorted.size)

    k_lo = max(2, int(k_min))
    if k_max is None:
        k_hi = min(n_pos - 1, max(k_lo + 1, int(round(0.25 * n_pos))))
    else:
        k_hi = min(n_pos - 1, int(k_max))

    if k_lo > k_hi:
        k_lo = min(2, n_pos - 1)
        k_hi = n_pos - 1
    if k_lo < 2 or k_lo > k_hi:
        raise ValueError(
            f"Cannot build Hill grid for n_pos={n_pos} with k_min={k_min}, k_max={k_max}."
        )

    ks = np.arange(k_lo, k_hi + 1, dtype=int)
    log_x = np.log(pos_sorted)
    cum_log = np.cumsum(log_x)

    # For 1-indexed k, X_(k) is pos_sorted[k - 1]
    thresholds = pos_sorted[ks - 1]
    denom = (cum_log[ks - 1] - ks * log_x[ks - 1]) / ks

    valid = (thresholds > 0.0) & (denom > 0.0) & np.isfinite(denom)
    if not np.any(valid):
        raise ValueError("Hill denominator is non-positive across all candidate k values.")

    ks_v = ks[valid]
    thresholds_v = thresholds[valid]
    alpha_hat = 1.0 / denom[valid]
    se_alpha = alpha_hat / np.sqrt(ks_v.astype(float))
    ci_low = np.maximum(0.0, alpha_hat - 1.96 * se_alpha)
    ci_high = alpha_hat + 1.96 * se_alpha

    return pd.DataFrame(
        {
            "k": ks_v,
            "tail_fraction": ks_v.astype(float) / float(n_total),
            "loss_fraction": ks_v.astype(float) / float(n_pos),
            "threshold_u": thresholds_v,
            "alpha_hat": alpha_hat,
            "se_alpha": se_alpha,
            "ci_low": ci_low,
            "ci_high": ci_high,
        }
    ).reset_index(drop=True)


def select_optimal_k(
    hill_df: pd.DataFrame,
    n_pos_losses: int,
    min_frac: float = 0.03,
    max_frac: float = 0.10,
    target_frac: float = 0.05,
) -> dict[str, Any]:
    """Select optimal tail order count :math:`k^*` inside the Hill stability plateau.

    Restricts candidates to ``[min_frac * n_pos_losses, max_frac * n_pos_losses]``
    (clamped to the grid) and minimizes a rolling local standard deviation of
    :math:`\\hat{\\alpha}(k)` with a gentle quadratic anchor toward ``target_frac``.
    """
    if hill_df.empty:
        raise ValueError("hill_df must not be empty.")
    if n_pos_losses < 3:
        raise ValueError(f"n_pos_losses must be >= 3, got {n_pos_losses!r}.")

    grid = hill_df.sort_values("k").reset_index(drop=True)
    k_grid_min = int(grid["k"].iloc[0])
    k_grid_max = int(grid["k"].iloc[-1])

    k_lo = max(k_grid_min, int(np.floor(min_frac * n_pos_losses)))
    k_hi = min(k_grid_max, int(np.ceil(max_frac * n_pos_losses)))
    if k_lo > k_hi:
        k_lo, k_hi = k_grid_min, k_grid_max

    zone_mask = (grid["k"] >= k_lo) & (grid["k"] <= k_hi)
    if not np.any(zone_mask):
        zone_mask = np.ones(len(grid), dtype=bool)
        k_lo, k_hi = k_grid_min, k_grid_max

    zone_len = int(np.sum(zone_mask))
    win = max(5, min(15, max(5, zone_len // 3)))
    if win % 2 == 0:
        win += 1

    # Compute centered local std on the full grid before slicing to avoid edge distortion
    local_std = (
        grid["alpha_hat"]
        .rolling(window=win, center=True, min_periods=min(3, len(grid)))
        .std()
        .bfill()
        .ffill()
        .fillna(0.0)
    )

    zone = grid.loc[zone_mask].copy()
    zone_std = local_std.loc[zone_mask]

    alpha_scale = max(float(zone["alpha_hat"].median()), 1e-8)
    target_k = float(target_frac * n_pos_losses)
    span = float(max(k_hi - k_lo, 1))

    norm_std = zone_std / alpha_scale
    dist_penalty = 0.05 * (((zone["k"].astype(float) - target_k) / span) ** 2)
    score = norm_std + dist_penalty

    best_idx = score.idxmin()
    best = grid.loc[best_idx]

    return {
        "k_star": int(best["k"]),
        "alpha_star": float(best["alpha_hat"]),
        "se_alpha": float(best["se_alpha"]),
        "ci_low": float(best["ci_low"]),
        "ci_high": float(best["ci_high"]),
        "threshold_u": float(best["threshold_u"]),
        "tail_fraction": float(best["tail_fraction"]),
        "loss_fraction": float(best["loss_fraction"]),
        "stability_k_min": int(k_lo),
        "stability_k_max": int(k_hi),
    }


def hill_pareto_var(
    returns: pd.Series | np.ndarray | Sequence[float],
    confidence: float = 0.99,
    k: int | None = None,
) -> dict[str, Any]:
    """Extrapolate extreme loss VaR via Weissman / Hill-Pareto power-law scaling.

    .. math::
        \\text{VaR}_{p}^{\\text{Hill}} = X_{(k^*)}
        \\left( \\frac{k^*}{N (1 - p)} \\right)^{1 / \\hat{\\alpha}(k^*)}

    Also computes Gaussian VaR, Empirical VaR, and the Hidden Risk Gap
    (:math:`\\text{VaR}^{\\text{Hill}} - \\text{VaR}^{\\text{Gauss}}`).
    """
    p = _validate_confidence(confidence)
    arr = _to_clean_array(returns)
    n_total = int(arr.size)
    pos_sorted, _ = _extract_positive_losses(arr, is_losses=False)
    n_pos = int(pos_sorted.size)

    if k is None:
        grid = hill_estimator_grid(arr, is_losses=False)
        sel = select_optimal_k(grid, n_pos_losses=n_pos)
        k_star = int(sel["k_star"])
        alpha_star = float(sel["alpha_star"])
        threshold_u = float(sel["threshold_u"])
    else:
        k_star = int(k)
        if not (2 <= k_star < n_pos):
            raise ValueError(f"k must satisfy 2 <= k < n_pos ({n_pos}), got {k_star}.")
        threshold_u = float(pos_sorted[k_star - 1])
        denom = float(np.mean(np.log(pos_sorted[:k_star] / threshold_u)))
        if denom <= 0.0:
            raise ValueError(f"Hill denominator is non-positive at k={k_star}.")
        alpha_star = float(1.0 / denom)

    var_hill = float(threshold_u * ((float(k_star) / (float(n_total) * (1.0 - p))) ** (1.0 / alpha_star)))

    # Benchmark Gaussian & Historical VaRs on identical clean return array
    mu = float(np.mean(arr))
    sigma = float(np.std(arr, ddof=1)) if n_total > 1 else 0.0
    var_gaussian = float(-mu + sigma * float(stats.norm.ppf(p)))
    var_empirical = float(np.quantile(-arr, p))

    gap_abs = float(var_hill - var_gaussian)
    gap_pct = float((var_hill / var_gaussian - 1.0) * 100.0) if var_gaussian > 0.0 else float(np.nan)

    return {
        "confidence": p,
        "k_star": k_star,
        "alpha_star": alpha_star,
        "threshold_u": threshold_u,
        "n_total": n_total,
        "n_pos_losses": n_pos,
        "var_hill": var_hill,
        "var_gaussian": var_gaussian,
        "var_empirical": var_empirical,
        "hidden_risk_gap_abs": gap_abs,
        "hidden_risk_gap_pct": gap_pct,
    }


def analyze_hill_tail(
    returns: pd.Series | np.ndarray | Sequence[float],
    alphas: Sequence[float] = (0.99, 0.995),
    k_min: int = 10,
    k_max: int | None = None,
) -> dict[str, Any]:
    """Run full Hill estimator diagnostics, optimal ``k*`` selection, and Pareto VaR extrapolations."""
    arr = _to_clean_array(returns)
    pos_sorted, n_total = _extract_positive_losses(arr, is_losses=False)
    n_pos = int(pos_sorted.size)

    hill_grid = hill_estimator_grid(arr, is_losses=False, k_min=k_min, k_max=k_max)
    optimal = select_optimal_k(hill_grid, n_pos_losses=n_pos)
    k_star = int(optimal["k_star"])

    extrapolations: dict[float, dict[str, Any]] = {
        float(a): hill_pareto_var(arr, confidence=float(a), k=k_star)
        for a in alphas
    }

    return {
        "n_total": n_total,
        "n_pos_losses": n_pos,
        "hill_grid": hill_grid,
        "optimal": optimal,
        "var_extrapolations": extrapolations,
    }
