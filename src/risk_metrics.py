"""Core tail-risk metrics, drawdown analytics, and conditional beta estimation.

All Value-at-Risk (VaR) and Expected Shortfall (ES / CVaR) figures are expressed
as **positive losses** (:math:`L_t = -r_t`) at confidence level :math:`\\alpha \\in (0, 1)`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats

RiskMethod = Literal["historical", "gaussian", "student_t"]

DEFAULT_ALPHAS: tuple[float, ...] = (0.95, 0.99, 0.995)

NAMED_CRISIS_WINDOWS: dict[str, tuple[str, str]] = {
    "covid_2020": ("2020-02-19", "2020-04-30"),
    "bear_2022": ("2022-01-03", "2022-10-14"),
}


# ---------------------------------------------------------------------------
# Internal validation helpers
# ---------------------------------------------------------------------------


def _to_clean_array(values: pd.Series | np.ndarray | Sequence[float], name: str = "returns") -> np.ndarray:
    """Convert input sequence to a finite 1-D float64 NumPy array."""
    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError(f"{name} must contain at least one finite observation.")
    return arr


def _validate_alpha(alpha: float) -> float:
    """Ensure confidence level alpha lies strictly inside (0, 1)."""
    alpha_f = float(alpha)
    if not (0.0 < alpha_f < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha!r}.")
    return alpha_f


def _unpack_student_t_params(
    returns_arr: np.ndarray,
    params: tuple[float, float, float] | dict[str, Any] | None = None,
) -> tuple[float, float, float]:
    """Return ``(df, loc, scale)`` either from ``params`` or via SciPy MLE fit."""
    if params is None:
        df, loc, scale = stats.t.fit(returns_arr)
        return float(df), float(loc), float(scale)
    if isinstance(params, dict):
        return float(params["df"]), float(params["loc"]), float(params["scale"])
    if len(params) != 3:
        raise ValueError(f"Expected 3-tuple (df, loc, scale), got {params!r}.")
    df, loc, scale = params
    return float(df), float(loc), float(scale)


def _align_return_pair(
    asset_returns: pd.Series | np.ndarray | Sequence[float],
    market_returns: pd.Series | np.ndarray | Sequence[float],
) -> pd.DataFrame:
    """Align asset and market returns on their shared index (or positionally)."""
    if isinstance(asset_returns, pd.Series) and isinstance(market_returns, pd.Series):
        df = pd.concat(
            [asset_returns.rename("asset"), market_returns.rename("market")],
            axis=1,
            join="inner",
        ).dropna()
        df = df[np.isfinite(df["asset"]) & np.isfinite(df["market"])]
        return df.sort_index()

    a = np.asarray(asset_returns, dtype=float).ravel()
    m = np.asarray(market_returns, dtype=float).ravel()
    if a.size != m.size:
        raise ValueError(
            f"asset_returns ({a.size}) and market_returns ({m.size}) must have equal length "
            "when not passed as pandas Series."
        )
    mask = np.isfinite(a) & np.isfinite(m)
    return pd.DataFrame({"asset": a[mask], "market": m[mask]})


# ---------------------------------------------------------------------------
# Value at Risk (VaR)
# ---------------------------------------------------------------------------


def historical_var(
    returns: pd.Series | np.ndarray | Sequence[float],
    alpha: float = 0.99,
) -> float:
    """Non-parametric Historical Simulation VaR (positive loss) at level ``alpha``."""
    alpha_f = _validate_alpha(alpha)
    losses = -_to_clean_array(returns)
    return float(np.quantile(losses, alpha_f))


def gaussian_var(
    returns: pd.Series | np.ndarray | Sequence[float],
    alpha: float = 0.99,
) -> float:
    """Parametric Gaussian VaR: :math:`-\\mu + \\sigma \\Phi^{-1}(\\alpha)`."""
    alpha_f = _validate_alpha(alpha)
    arr = _to_clean_array(returns)
    mu = float(np.mean(arr))
    sigma = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    z_alpha = float(stats.norm.ppf(alpha_f))
    return float(-mu + sigma * z_alpha)


def student_t_var_from_params(
    mu: float,
    scale: float,
    df: float,
    alpha: float = 0.99,
) -> float:
    """Closed-form Student-t VaR given location ``mu``, ``scale``, and degrees of freedom ``df``.

    Returns :math:`-\\mu + s \\cdot t_{\\nu}^{-1}(\\alpha)` as a positive loss.
    As ``df -> inf``, this converges smoothly to Gaussian VaR.
    """
    alpha_f = _validate_alpha(alpha)
    mu_f = float(mu)
    scale_f = float(scale)
    df_f = float(df)
    if scale_f < 0.0:
        raise ValueError(f"scale must be non-negative, got {scale!r}.")
    if df_f <= 0.0:
        raise ValueError(f"df must be strictly positive, got {df!r}.")

    if np.isinf(df_f):
        q_alpha = float(stats.norm.ppf(alpha_f))
    else:
        q_alpha = float(stats.t.ppf(alpha_f, df=df_f))
    return float(-mu_f + scale_f * q_alpha)


def student_t_var(
    returns: pd.Series | np.ndarray | Sequence[float],
    alpha: float = 0.99,
    params: tuple[float, float, float] | dict[str, Any] | None = None,
) -> float:
    """Parametric Student-t VaR using MLE parameters (or caller-supplied ``params``)."""
    arr = _to_clean_array(returns)
    df, loc, scale = _unpack_student_t_params(arr, params=params)
    return student_t_var_from_params(mu=loc, scale=scale, df=df, alpha=alpha)


def compute_var(
    returns: pd.Series | np.ndarray | Sequence[float],
    alpha: float = 0.99,
    method: RiskMethod = "historical",
    params: tuple[float, float, float] | dict[str, Any] | None = None,
) -> float:
    """Compute Value at Risk (positive loss) using the selected methodology."""
    if method == "historical":
        return historical_var(returns, alpha=alpha)
    if method == "gaussian":
        return gaussian_var(returns, alpha=alpha)
    if method == "student_t":
        return student_t_var(returns, alpha=alpha, params=params)
    raise ValueError(f"Unsupported VaR method {method!r}; choose 'historical', 'gaussian', or 'student_t'.")


def compute_var_suite(
    returns: pd.Series | np.ndarray | Sequence[float],
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    student_t_params: tuple[float, float, float] | dict[str, Any] | None = None,
) -> dict[str, dict[float, float]]:
    """Compute Historical, Gaussian, and Student-t VaR across multiple confidence levels."""
    arr = _to_clean_array(returns)
    t_params = _unpack_student_t_params(arr, params=student_t_params)
    alpha_list = [_validate_alpha(a) for a in alphas]
    return {
        "historical": {a: historical_var(arr, alpha=a) for a in alpha_list},
        "gaussian": {a: gaussian_var(arr, alpha=a) for a in alpha_list},
        "student_t": {a: student_t_var(arr, alpha=a, params=t_params) for a in alpha_list},
    }


# ---------------------------------------------------------------------------
# Expected Shortfall (ES / CVaR)
# ---------------------------------------------------------------------------


def historical_es(
    returns: pd.Series | np.ndarray | Sequence[float],
    alpha: float = 0.99,
) -> float:
    """Empirical Expected Shortfall: :math:`\\mathbb{E}[L \\mid L \\ge \\text{VaR}_{\\alpha}^{\\text{hist}}]`."""
    alpha_f = _validate_alpha(alpha)
    losses = -_to_clean_array(returns)
    var = float(np.quantile(losses, alpha_f))
    tail_losses = losses[losses >= var]
    if tail_losses.size == 0:
        return float(np.max(losses))
    return float(np.mean(tail_losses))


def gaussian_es(
    returns: pd.Series | np.ndarray | Sequence[float],
    alpha: float = 0.99,
) -> float:
    """Closed-form Gaussian Expected Shortfall: :math:`-\\mu + \\sigma \\frac{\\phi(\\Phi^{-1}(\\alpha))}{1 - \\alpha}`."""
    alpha_f = _validate_alpha(alpha)
    arr = _to_clean_array(returns)
    mu = float(np.mean(arr))
    sigma = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    z_alpha = float(stats.norm.ppf(alpha_f))
    return float(-mu + sigma * float(stats.norm.pdf(z_alpha)) / (1.0 - alpha_f))


def student_t_es_from_params(
    mu: float,
    scale: float,
    df: float,
    alpha: float = 0.99,
) -> float:
    """Exact closed-form Student-t Expected Shortfall for :math:`\\nu > 1`.

    .. math::
        \\text{ES}_{\\alpha} = -\\mu + s \\cdot \\frac{f_{\\nu}(q_{\\alpha})}{1 - \\alpha}
        \\cdot \\frac{\\nu + q_{\\alpha}^2}{\\nu - 1}

    Returns ``np.inf`` when :math:`\\nu \\le 1` (undefined first moment).
    """
    alpha_f = _validate_alpha(alpha)
    mu_f = float(mu)
    scale_f = float(scale)
    df_f = float(df)
    if scale_f < 0.0:
        raise ValueError(f"scale must be non-negative, got {scale!r}.")
    if df_f <= 0.0:
        raise ValueError(f"df must be strictly positive, got {df!r}.")
    if df_f <= 1.0:
        return float(np.inf)
    if np.isinf(df_f):
        z_alpha = float(stats.norm.ppf(alpha_f))
        return float(-mu_f + scale_f * float(stats.norm.pdf(z_alpha)) / (1.0 - alpha_f))

    q_alpha = float(stats.t.ppf(alpha_f, df=df_f))
    pdf_q = float(stats.t.pdf(q_alpha, df=df_f))
    factor = (pdf_q / (1.0 - alpha_f)) * ((df_f + q_alpha * q_alpha) / (df_f - 1.0))
    return float(-mu_f + scale_f * factor)


def student_t_es(
    returns: pd.Series | np.ndarray | Sequence[float],
    alpha: float = 0.99,
    params: tuple[float, float, float] | dict[str, Any] | None = None,
) -> float:
    """Parametric Student-t Expected Shortfall using MLE (or provided ``params``)."""
    arr = _to_clean_array(returns)
    df, loc, scale = _unpack_student_t_params(arr, params=params)
    return student_t_es_from_params(mu=loc, scale=scale, df=df, alpha=alpha)


def compute_es(
    returns: pd.Series | np.ndarray | Sequence[float],
    alpha: float = 0.99,
    method: RiskMethod = "historical",
    params: tuple[float, float, float] | dict[str, Any] | None = None,
) -> float:
    """Compute Expected Shortfall (positive loss) using the selected methodology."""
    if method == "historical":
        return historical_es(returns, alpha=alpha)
    if method == "gaussian":
        return gaussian_es(returns, alpha=alpha)
    if method == "student_t":
        return student_t_es(returns, alpha=alpha, params=params)
    raise ValueError(f"Unsupported ES method {method!r}; choose 'historical', 'gaussian', or 'student_t'.")


def compute_es_suite(
    returns: pd.Series | np.ndarray | Sequence[float],
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    student_t_params: tuple[float, float, float] | dict[str, Any] | None = None,
) -> dict[str, dict[float, float]]:
    """Compute Historical, Gaussian, and Student-t ES across multiple confidence levels."""
    arr = _to_clean_array(returns)
    t_params = _unpack_student_t_params(arr, params=student_t_params)
    alpha_list = [_validate_alpha(a) for a in alphas]
    return {
        "historical": {a: historical_es(arr, alpha=a) for a in alpha_list},
        "gaussian": {a: gaussian_es(arr, alpha=a) for a in alpha_list},
        "student_t": {a: student_t_es(arr, alpha=a, params=t_params) for a in alpha_list},
    }


def compute_var_es_table(
    returns: pd.Series | np.ndarray | Sequence[float],
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    student_t_params: tuple[float, float, float] | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute a unified nested table of VaR, ES, and ES/VaR ratios across methods and alphas."""
    arr = _to_clean_array(returns)
    df, loc, scale = _unpack_student_t_params(arr, params=student_t_params)
    t_params = (df, loc, scale)
    alpha_list = [_validate_alpha(a) for a in alphas]

    var_suite = compute_var_suite(arr, alphas=alpha_list, student_t_params=t_params)
    es_suite = compute_es_suite(arr, alphas=alpha_list, student_t_params=t_params)

    ratios: dict[str, dict[float, float]] = {}
    for method in ("historical", "gaussian", "student_t"):
        ratios[method] = {}
        for a in alpha_list:
            v = var_suite[method][a]
            e = es_suite[method][a]
            ratios[method][a] = float(e / v) if v > 0.0 else float(np.nan)

    return {
        "n_obs": int(arr.size),
        "alphas": alpha_list,
        "student_t_params": {"df": df, "loc": loc, "scale": scale},
        "var": var_suite,
        "es": es_suite,
        "es_to_var_ratio": ratios,
    }


# ---------------------------------------------------------------------------
# Max Drawdown & Underwater Curve
# ---------------------------------------------------------------------------


def _validate_price_series(prices: pd.Series) -> pd.Series:
    """Validate and sort a positive price Series with a DatetimeIndex."""
    if not isinstance(prices, pd.Series):
        raise TypeError("prices must be a pandas Series indexed by timestamps.")
    clean = pd.to_numeric(prices, errors="coerce").dropna()
    clean = clean[np.isfinite(clean) & (clean > 0.0)]
    if clean.empty:
        raise ValueError("Price series must contain at least one positive finite value.")
    idx = pd.to_datetime(clean.index)
    clean = pd.Series(clean.to_numpy(dtype=float), index=idx, name=prices.name).sort_index()
    return clean


def compute_drawdown_series(prices: pd.Series) -> pd.DataFrame:
    """Compute running peak, drawdown in ``[0, 1]``, and underwater curve in ``[-1, 0]``."""
    clean = _validate_price_series(prices)
    running_peak = clean.cummax()
    drawdown = (running_peak - clean) / running_peak
    # Clamp numerical dust at 0
    drawdown = drawdown.clip(lower=0.0, upper=1.0)
    underwater = -drawdown
    return pd.DataFrame(
        {
            "price": clean,
            "running_peak": running_peak,
            "drawdown": drawdown,
            "underwater": underwater,
        },
        index=clean.index,
    )


def compute_max_drawdown(prices: pd.Series) -> dict[str, Any]:
    """Compute Maximum Drawdown statistics and longest continuous underwater duration.

    Notes:
        - ``recovery_trading_days`` / ``recovery_calendar_days`` measure the time from
          the **trough** back to the prior **peak** (``None`` if unrecovered).
        - ``total_drawdown_duration_*`` measure the full peak-to-recovery elapsed time
          for the maximum drawdown episode (``None`` if unrecovered).
        - ``max_underwater_duration_*`` measure the longest continuous underwater spell
          across the full history, from the pre-drawdown peak date to the recovery date
          (or the final observation date if still underwater).
    """
    dd_df = compute_drawdown_series(prices)
    idx = dd_df.index
    price_vals = dd_df["price"].to_numpy(dtype=float)
    peak_vals = dd_df["running_peak"].to_numpy(dtype=float)
    dd_vals = dd_df["drawdown"].to_numpy(dtype=float)
    n = len(dd_vals)

    trough_pos = int(np.argmax(dd_vals))
    max_dd = float(dd_vals[trough_pos])
    trough_date = idx[trough_pos]
    trough_price = float(price_vals[trough_pos])

    peak_price = float(peak_vals[trough_pos])
    if max_dd == 0.0:
        peak_pos = trough_pos
    else:
        at_peak = np.where(price_vals[: trough_pos + 1] >= peak_price * (1.0 - 1e-12))[0]
        peak_pos = int(at_peak[-1]) if at_peak.size > 0 else 0

    peak_date = idx[peak_pos]
    peak_price = float(price_vals[peak_pos])

    peak_to_trough_trading = int(trough_pos - peak_pos)
    peak_to_trough_calendar = int((trough_date - peak_date).days)

    # Search for recovery after the trough
    if max_dd == 0.0:
        recovered = True
        rec_pos: int | None = trough_pos
    else:
        post_trough = np.where(price_vals[trough_pos + 1 :] >= peak_price * (1.0 - 1e-12))[0]
        if post_trough.size > 0:
            recovered = True
            rec_pos = int(trough_pos + 1 + post_trough[0])
        else:
            recovered = False
            rec_pos = None

    if recovered and rec_pos is not None:
        recovery_date_str: str | None = idx[rec_pos].date().isoformat()
        recovery_trading: int | None = int(rec_pos - trough_pos)
        recovery_calendar: int | None = int((idx[rec_pos] - trough_date).days)
        total_dd_trading: int | None = int(rec_pos - peak_pos)
        total_dd_calendar: int | None = int((idx[rec_pos] - peak_date).days)
    else:
        recovery_date_str = None
        recovery_trading = None
        recovery_calendar = None
        total_dd_trading = None
        total_dd_calendar = None

    # Longest continuous underwater spell across the entire series
    is_underwater = dd_vals > 1e-12
    best_uw_trading = 0
    best_uw_calendar = 0
    best_uw_start: str | None = None
    best_uw_end: str | None = None
    best_uw_recovered: bool = True

    i = 0
    while i < n:
        if not is_underwater[i]:
            i += 1
            continue
        start_uw = i
        while i < n and is_underwater[i]:
            i += 1
        end_uw = i - 1  # last index strictly underwater

        spell_peak_pos = max(0, start_uw - 1)
        spell_recovered = (end_uw + 1) < n
        spell_end_pos = (end_uw + 1) if spell_recovered else end_uw

        spell_trading = int(spell_end_pos - spell_peak_pos)
        spell_calendar = int((idx[spell_end_pos] - idx[spell_peak_pos]).days)

        if spell_trading > best_uw_trading or (
            spell_trading == best_uw_trading and spell_calendar > best_uw_calendar
        ):
            best_uw_trading = spell_trading
            best_uw_calendar = spell_calendar
            best_uw_start = idx[spell_peak_pos].date().isoformat()
            best_uw_end = idx[spell_end_pos].date().isoformat()
            best_uw_recovered = spell_recovered

    return {
        "max_drawdown": max_dd,
        "peak_date": peak_date.date().isoformat(),
        "trough_date": trough_date.date().isoformat(),
        "recovery_date": recovery_date_str,
        "recovered": recovered,
        "peak_price": peak_price,
        "trough_price": trough_price,
        "peak_to_trough_trading_days": peak_to_trough_trading,
        "peak_to_trough_calendar_days": peak_to_trough_calendar,
        "recovery_trading_days": recovery_trading,
        "recovery_calendar_days": recovery_calendar,
        "total_drawdown_duration_trading_days": total_dd_trading,
        "total_drawdown_duration_calendar_days": total_dd_calendar,
        "max_underwater_duration_trading_days": best_uw_trading,
        "max_underwater_duration_calendar_days": best_uw_calendar,
        "max_underwater_start_date": best_uw_start,
        "max_underwater_end_date": best_uw_end,
        "max_underwater_recovered": best_uw_recovered,
    }


# ---------------------------------------------------------------------------
# Beta & Correlation Regime Breakdown
# ---------------------------------------------------------------------------


def compute_ols_beta(
    asset_returns: pd.Series | np.ndarray | Sequence[float],
    market_returns: pd.Series | np.ndarray | Sequence[float],
) -> dict[str, float | int]:
    """Estimate OLS market model :math:`r_i = \\alpha + \\beta r_m + \\varepsilon`."""
    aligned = _align_return_pair(asset_returns, market_returns)
    n_obs = int(len(aligned))
    if n_obs < 3:
        raise ValueError(f"At least 3 aligned observations are required for OLS beta, got {n_obs}.")

    x = aligned["market"].to_numpy(dtype=float)
    y = aligned["asset"].to_numpy(dtype=float)
    if float(np.std(x)) == 0.0:
        raise ValueError("Market returns have zero variance; OLS beta is undefined.")

    res = stats.linregress(x, y)
    r_val = float(res.rvalue)
    return {
        "alpha": float(res.intercept),
        "beta": float(res.slope),
        "r_squared": float(r_val * r_val),
        "correlation": r_val,
        "p_value": float(res.pvalue),
        "std_err": float(res.stderr),
        "n_obs": n_obs,
    }


def compute_rolling_beta(
    asset_returns: pd.Series,
    market_returns: pd.Series,
    window: int = 60,
) -> pd.DataFrame:
    """Compute vectorized rolling OLS beta and rolling Pearson correlation."""
    if window < 3:
        raise ValueError(f"window must be >= 3, got {window!r}.")
    aligned = _align_return_pair(asset_returns, market_returns)
    if len(aligned) < window:
        raise ValueError(
            f"Aligned series length ({len(aligned)}) is shorter than window ({window})."
        )

    asset = aligned["asset"]
    market = aligned["market"]
    rolling_cov = asset.rolling(window=window, min_periods=window).cov(market)
    rolling_var = market.rolling(window=window, min_periods=window).var()
    rolling_beta = rolling_cov / rolling_var.replace(0.0, np.nan)
    rolling_corr = asset.rolling(window=window, min_periods=window).corr(market)

    out = pd.DataFrame(
        {
            "rolling_beta": rolling_beta,
            "rolling_corr": rolling_corr,
        },
        index=aligned.index,
    ).dropna()
    return out


def compute_beta_regime_breakdown(
    asset_returns: pd.Series,
    market_returns: pd.Series,
    stress_quantile: float = 0.05,
    crisis_windows: dict[str, tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Compare OLS beta and correlation across Full, Normal, Stress, and Crisis regimes.

    Stress days are defined as market returns at or below the ``stress_quantile``
    empirical quantile (:math:`r_m \\le q_{\\text{stress}}(r_m)`).
    """
    q = _validate_alpha(stress_quantile)
    aligned = _align_return_pair(asset_returns, market_returns)
    if len(aligned) < 10:
        raise ValueError(f"Insufficient aligned observations ({len(aligned)}) for regime breakdown.")

    threshold = float(np.quantile(aligned["market"].to_numpy(dtype=float), q))
    stress_mask = aligned["market"] <= threshold
    normal_mask = aligned["market"] > threshold

    full_stats = compute_ols_beta(aligned["asset"], aligned["market"])
    normal_stats = compute_ols_beta(aligned.loc[normal_mask, "asset"], aligned.loc[normal_mask, "market"])
    stress_stats = compute_ols_beta(aligned.loc[stress_mask, "asset"], aligned.loc[stress_mask, "market"])

    regimes: dict[str, dict[str, float | int]] = {
        "full": full_stats,
        "normal": normal_stats,
        "stress": stress_stats,
    }

    windows_to_check = NAMED_CRISIS_WINDOWS if crisis_windows is None else crisis_windows
    available_crisis_windows: list[str] = []
    if isinstance(aligned.index, pd.DatetimeIndex):
        for name, (start_str, end_str) in windows_to_check.items():
            sub = aligned.loc[start_str:end_str]
            if len(sub) >= 5 and float(sub["market"].std()) > 0.0:
                regimes[name] = compute_ols_beta(sub["asset"], sub["market"])
                available_crisis_windows.append(name)

    return {
        "stress_quantile": q,
        "stress_threshold": threshold,
        "regimes": regimes,
        "crisis_windows": available_crisis_windows,
        "beta_shift_stress_minus_normal": float(stress_stats["beta"] - normal_stats["beta"]),
        "corr_shift_stress_minus_normal": float(
            stress_stats["correlation"] - normal_stats["correlation"]
        ),
    }
