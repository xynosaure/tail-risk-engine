"""Statistical hypothesis tests, distribution-free tail bounds, and covariance PSD diagnostics.

Implements:
- Manual Jarque-Bera normality test (exact match to ``scipy.stats.jarque_bera``)
- Manual sample ACF and Ljung-Box portmanteau tests on raw and squared returns
- Distribution-free Markov and Chebyshev probability bounds
- Pairwise Cauchy-Schwarz correlation audit, Spectral Eigenvalue Clipping, and
  Higham (2002) alternating-projections nearest correlation matrix repair
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats

PSDRepairMethod = Literal["higham", "spectral"]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _to_clean_array(values: pd.Series | np.ndarray | Sequence[float], name: str = "series") -> np.ndarray:
    """Convert input sequence to a finite 1-D float64 NumPy array."""
    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        raise ValueError(f"{name} must contain at least one finite observation.")
    return arr


def _symmetrize(matrix: np.ndarray) -> np.ndarray:
    """Return exact symmetric part :math:`\\frac{1}{2}(M + M^\\top)`."""
    m = np.asarray(matrix, dtype=float)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError(f"Expected a square 2-D matrix, got shape {m.shape}.")
    return 0.5 * (m + m.T)


# ---------------------------------------------------------------------------
# Jarque-Bera Normality Test
# ---------------------------------------------------------------------------


def jarque_bera_test(
    returns: pd.Series | np.ndarray | Sequence[float],
) -> dict[str, float | int | bool]:
    """Manual Jarque-Bera test for Gaussianity using sample skewness and excess kurtosis.

    .. math::
        JB = \\frac{T}{6}\\left(S^2 + \\frac{(K - 3)^2}{4}\\right), \\quad
        p = 1 - F_{\\chi^2_2}(JB)
    """
    arr = _to_clean_array(returns, name="returns")
    t = int(arr.size)
    if t < 4:
        raise ValueError(f"At least 4 observations are required for Jarque-Bera test, got {t}.")

    mean = float(np.mean(arr))
    centered = arr - mean
    m2 = float(np.mean(centered ** 2))
    if m2 <= 0.0:
        raise ValueError("Return series has zero variance; Jarque-Bera test is undefined.")
    m3 = float(np.mean(centered ** 3))
    m4 = float(np.mean(centered ** 4))

    skewness = float(m3 / (m2 ** 1.5))
    kurtosis = float(m4 / (m2 ** 2))
    excess_kurtosis = float(kurtosis - 3.0)

    jb_stat = float((t / 6.0) * (skewness ** 2 + (excess_kurtosis ** 2) / 4.0))
    p_value = float(stats.chi2.sf(jb_stat, df=2))
    std_sample = float(np.std(arr, ddof=1))

    return {
        "n_obs": t,
        "mean": mean,
        "std": std_sample,
        "skewness": skewness,
        "kurtosis": kurtosis,
        "excess_kurtosis": excess_kurtosis,
        "jb_stat": jb_stat,
        "p_value": p_value,
        "reject_normality_5pct": bool(p_value < 0.05),
    }


# ---------------------------------------------------------------------------
# Autocorrelation Function & Ljung-Box Volatility Clustering Test
# ---------------------------------------------------------------------------


def compute_acf(
    series: pd.Series | np.ndarray | Sequence[float],
    max_lag: int = 20,
    include_zero: bool = False,
) -> np.ndarray:
    """Compute manual sample autocorrelation function for lags ``1 .. max_lag``."""
    arr = _to_clean_array(series, name="series")
    t = int(arr.size)
    lag_max = int(max_lag)
    if lag_max < 1:
        raise ValueError(f"max_lag must be >= 1, got {max_lag!r}.")
    if lag_max >= t:
        raise ValueError(f"max_lag ({lag_max}) must be strictly smaller than series length ({t}).")

    centered = arr - float(np.mean(arr))
    denom = float(np.dot(centered, centered))
    if denom <= 0.0:
        raise ValueError("Series has zero variance; autocorrelation is undefined.")

    acf = np.empty(lag_max, dtype=float)
    for k in range(1, lag_max + 1):
        acf[k - 1] = float(np.dot(centered[k:], centered[:-k]) / denom)

    if include_zero:
        return np.concatenate(([1.0], acf))
    return acf


def ljung_box_test(
    series: pd.Series | np.ndarray | Sequence[float],
    max_lag: int = 20,
) -> pd.DataFrame:
    """Compute manual Ljung-Box portmanteau statistics for lags ``h = 1 .. max_lag``.

    .. math::
        Q(h) = T(T + 2) \\sum_{k=1}^{h} \\frac{\\hat{\\rho}_k^2}{T - k}, \\quad
        p(h) = 1 - F_{\\chi^2_h}(Q(h))
    """
    arr = _to_clean_array(series, name="series")
    t = int(arr.size)
    acf = compute_acf(arr, max_lag=max_lag, include_zero=False)

    lags = np.arange(1, int(max_lag) + 1, dtype=int)
    cum_terms = np.cumsum((acf ** 2) / (float(t) - lags.astype(float)))
    q_stats = float(t) * float(t + 2) * cum_terms
    p_values = stats.chi2.sf(q_stats, df=lags)

    return pd.DataFrame(
        {
            "lag": lags,
            "acf": acf,
            "q_stat": q_stats,
            "p_value": p_values,
            "reject_5pct": p_values < 0.05,
        }
    )


def analyze_volatility_clustering(
    returns: pd.Series | np.ndarray | Sequence[float],
    max_lag: int = 20,
) -> dict[str, Any]:
    """Compare Ljung-Box serial dependence on raw returns :math:`r_t` vs squared returns :math:`r_t^2`."""
    arr = _to_clean_array(returns, name="returns")
    t = int(arr.size)
    lag_max = int(max_lag)

    lb_returns = ljung_box_test(arr, max_lag=lag_max)
    lb_squared = ljung_box_test(arr ** 2, max_lag=lag_max)
    conf_bound_95 = float(1.96 / np.sqrt(float(t)))

    def _lag_metrics(df: pd.DataFrame, lag: int) -> tuple[float | None, float | None]:
        sub = df.loc[df["lag"] == lag]
        if sub.empty:
            return None, None
        row = sub.iloc[0]
        return float(row["q_stat"]), float(row["p_value"])

    q10_r, p10_r = _lag_metrics(lb_returns, 10)
    q10_sq, p10_sq = _lag_metrics(lb_squared, 10)
    q20_r, p20_r = _lag_metrics(lb_returns, 20)
    q20_sq, p20_sq = _lag_metrics(lb_squared, 20)

    headline = {
        "lag_10_returns_q": q10_r,
        "lag_10_returns_p": p10_r,
        "lag_10_squared_q": q10_sq,
        "lag_10_squared_p": p10_sq,
        "lag_20_returns_q": q20_r,
        "lag_20_returns_p": p20_r,
        "lag_20_squared_q": q20_sq,
        "lag_20_squared_p": p20_sq,
        "volatility_clustering_detected": bool(
            (p10_sq is not None and p10_sq < 0.05) or (p20_sq is not None and p20_sq < 0.05)
        ),
    }

    return {
        "n_obs": t,
        "max_lag": lag_max,
        "conf_bound_95": conf_bound_95,
        "returns_table": lb_returns,
        "squared_returns_table": lb_squared,
        "returns_acf": lb_returns["acf"].to_numpy(dtype=float),
        "squared_returns_acf": lb_squared["acf"].to_numpy(dtype=float),
        "headline": headline,
    }


# ---------------------------------------------------------------------------
# Distribution-Free Bounds: Markov & Chebyshev Inequalities
# ---------------------------------------------------------------------------


def markov_bound_analysis(
    returns: pd.Series | np.ndarray | Sequence[float],
    thresholds: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Verify Markov's inequality on non-negative daily losses :math:`X = \\max(-r_t, 0)`.

    For any :math:`a > 0`: :math:`\\mathbb{P}(X \\ge a) \\le \\min(\\mathbb{E}[X] / a, 1)`.
    """
    arr = _to_clean_array(returns, name="returns")
    x = np.maximum(-arr, 0.0)
    mean_x = float(np.mean(x))

    if thresholds is None:
        thresh_arr = np.array([0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06], dtype=float)
    else:
        thresh_arr = np.asarray(thresholds, dtype=float).ravel()
        if thresh_arr.size == 0 or np.any(thresh_arr <= 0.0) or not np.all(np.isfinite(thresh_arr)):
            raise ValueError("All Markov thresholds must be finite and strictly positive.")

    rows: list[dict[str, float | bool]] = []
    for a in thresh_arr:
        a_f = float(a)
        bound = float(min(mean_x / a_f, 1.0))
        emp_prob = float(np.mean(x >= a_f))
        holds = bool(emp_prob <= bound + 1e-12)
        tightness = float(emp_prob / bound) if bound > 0.0 else float(np.nan)
        mult = float(a_f / mean_x) if mean_x > 0.0 else float(np.nan)
        rows.append(
            {
                "threshold": a_f,
                "mean_nonneg_loss": mean_x,
                "multiple_of_mean": mult,
                "markov_bound": bound,
                "empirical_prob": emp_prob,
                "bound_holds": holds,
                "tightness_ratio": tightness,
            }
        )

    return pd.DataFrame(rows)


def chebyshev_bound_analysis(
    returns: pd.Series | np.ndarray | Sequence[float],
    ks: Sequence[float] = (1, 2, 3, 4, 5),
) -> pd.DataFrame:
    """Verify Chebyshev's inequality vs empirical tail probabilities and Gaussian predictions.

    Uses exact finite-sample population standard deviation (``ddof=0``) so that
    :math:`\\mathbb{P}(|r_t - \\bar{r}| \\ge k \\sigma) \\le 1 / k^2` holds mathematically
    on every finite sample.
    """
    arr = _to_clean_array(returns, name="returns")
    mu = float(np.mean(arr))
    sigma = float(np.std(arr, ddof=0))
    if sigma <= 0.0:
        raise ValueError("Return series has zero variance; Chebyshev analysis is undefined.")

    abs_dev = np.abs(arr - mu)
    k_arr = np.asarray(ks, dtype=float).ravel()
    if k_arr.size == 0 or np.any(k_arr <= 0.0) or not np.all(np.isfinite(k_arr)):
        raise ValueError("All k multipliers must be finite and strictly positive.")

    rows: list[dict[str, float | int | bool]] = []
    for k in k_arr:
        k_f = float(k)
        cheb_bound = float(min(1.0 / (k_f * k_f), 1.0))
        gauss_prob = float(2.0 * stats.norm.sf(k_f))
        exceedances = abs_dev >= (k_f * sigma)
        emp_count = int(np.sum(exceedances))
        emp_prob = float(np.mean(exceedances))
        ratio = float(emp_prob / gauss_prob) if gauss_prob > 0.0 else float(np.nan)
        holds = bool(emp_prob <= cheb_bound + 1e-12)
        rows.append(
            {
                "k": k_f,
                "chebyshev_bound": cheb_bound,
                "gaussian_prob": gauss_prob,
                "empirical_prob": emp_prob,
                "empirical_count": emp_count,
                "empirical_vs_gaussian_ratio": ratio,
                "bound_holds": holds,
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Cauchy-Schwarz Audit & Positive Semi-Definite (PSD) Covariance Repair
# ---------------------------------------------------------------------------


def cauchy_schwarz_audit(returns_df: pd.DataFrame) -> pd.DataFrame:
    """Audit the Cauchy-Schwarz inequality :math:`|\\text{Cov}(X, Y)| \\le \\sigma_X \\sigma_Y` across all asset pairs."""
    if not isinstance(returns_df, pd.DataFrame) or returns_df.shape[1] < 2:
        raise ValueError("returns_df must be a pandas DataFrame with at least 2 asset columns.")

    clean = returns_df.dropna()
    if len(clean) < 2:
        raise ValueError("At least 2 aligned rows are required for Cauchy-Schwarz audit.")

    assets = list(clean.columns)
    cov_mat = clean.cov(ddof=1).to_numpy(dtype=float)
    stds = np.sqrt(np.diag(cov_mat))

    rows: list[dict[str, Any]] = []
    n_assets = len(assets)
    for i in range(n_assets):
        for j in range(i + 1, n_assets):
            cov_ij = float(cov_mat[i, j])
            sx = float(stds[i])
            sy = float(stds[j])
            abs_cov = abs(cov_ij)
            sig_prod = float(sx * sy)
            holds = bool(abs_cov <= sig_prod + 1e-12)
            corr = float(cov_ij / sig_prod) if sig_prod > 0.0 else float(np.nan)
            angle_rad = float(np.arccos(np.clip(corr, -1.0, 1.0))) if np.isfinite(corr) else float(np.nan)
            angle_deg = float(np.degrees(angle_rad)) if np.isfinite(angle_rad) else float(np.nan)
            rows.append(
                {
                    "asset_x": assets[i],
                    "asset_y": assets[j],
                    "cov": cov_ij,
                    "std_x": sx,
                    "std_y": sy,
                    "abs_cov": abs_cov,
                    "sigma_product": sig_prod,
                    "cs_holds": holds,
                    "corr": corr,
                    "angle_rad": angle_rad,
                    "angle_deg": angle_deg,
                }
            )

    return pd.DataFrame(rows)


def spectral_clip_psd(matrix: np.ndarray, min_eig: float = 1e-8) -> np.ndarray:
    """Project a symmetric matrix onto the PSD cone by clipping eigenvalues below ``min_eig``."""
    sym = _symmetrize(matrix)
    eigvals, eigvecs = np.linalg.eigh(sym)
    clipped = np.maximum(eigvals, float(min_eig))
    repaired = (eigvecs * clipped) @ eigvecs.T
    return _symmetrize(repaired)


def higham_nearest_correlation(
    corr_matrix: np.ndarray,
    tol: float = 1e-10,
    max_iter: int = 500,
    min_eig: float = 1e-8,
) -> np.ndarray:
    """Compute the nearest valid correlation matrix via Higham (2002) alternating projections.

    Uses Dykstra's correction alternating between the symmetric PSD cone :math:`\\mathcal{S}_+^n`
    and the unit-diagonal affine subspace :math:`\\mathcal{U}`, followed by minimal diagonal
    convex shrinkage if needed to strictly enforce :math:`\\lambda_{\\min} \\ge \\text{min\\_eig}`
    while preserving an exact unit diagonal.
    """
    y = _symmetrize(corr_matrix).copy()
    n = y.shape[0]
    ds = np.zeros_like(y)

    for _ in range(int(max_iter)):
        r = y - ds
        # Project onto PSD cone (P_S)
        eigvals, eigvecs = np.linalg.eigh(_symmetrize(r))
        x = _symmetrize((eigvecs * np.maximum(eigvals, 0.0)) @ eigvecs.T)
        ds = x - r

        # Project onto unit-diagonal subspace (P_U)
        y_new = x.copy()
        np.fill_diagonal(y_new, 1.0)
        y_new = _symmetrize(y_new)

        denom = max(float(np.linalg.norm(y_new, ord="fro")), 1e-15)
        dy = float(np.linalg.norm(y_new - y, ord="fro")) / denom
        dx = float(np.linalg.norm(x - y_new, ord="fro")) / denom
        y = y_new
        if dy < tol and dx < tol:
            break

    # Final exact PSD floor while strictly preserving unit diagonal
    min_eig_f = float(min_eig)
    eig_min = float(np.linalg.eigvalsh(y).min())
    if eig_min < min_eig_f:
        if eig_min >= 1.0:
            shrink = 0.0
        else:
            shrink = (min_eig_f - eig_min) / (1.0 - eig_min)
            shrink = min(max(shrink, 0.0), 1.0)
        y = (1.0 - shrink) * y + shrink * np.eye(n)
        y = _symmetrize(y)
        np.fill_diagonal(y, 1.0)

    return y


def repair_covariance_psd(
    cov_matrix: np.ndarray,
    method: PSDRepairMethod = "higham",
    min_eig: float = 1e-8,
) -> np.ndarray:
    """Repair a non-PSD covariance matrix via Higham nearest correlation or spectral clipping."""
    cov = _symmetrize(cov_matrix)
    if method == "spectral":
        return spectral_clip_psd(cov, min_eig=min_eig)
    if method == "higham":
        diag_var = np.maximum(np.diag(cov), float(min_eig))
        stds = np.sqrt(diag_var)
        outer_std = np.outer(stds, stds)
        corr = cov / outer_std
        corr = _symmetrize(np.clip(corr, -1.0, 1.0))
        np.fill_diagonal(corr, 1.0)
        corr_repaired = higham_nearest_correlation(corr, min_eig=min_eig)
        return _symmetrize(corr_repaired * outer_std)
    raise ValueError(f"Unsupported PSD repair method {method!r}; choose 'higham' or 'spectral'.")


def _cov_to_corr(cov_matrix: np.ndarray) -> np.ndarray:
    """Convert a PSD covariance matrix to its corresponding correlation matrix."""
    cov = _symmetrize(cov_matrix)
    stds = np.sqrt(np.maximum(np.diag(cov), 1e-15))
    corr = cov / np.outer(stds, stds)
    corr = _symmetrize(corr)
    np.fill_diagonal(corr, 1.0)
    return corr


def demonstrate_psd_violation_and_repair(
    returns_df: pd.DataFrame,
    shock_magnitude: float = 0.35,
    annualize: bool = True,
    trading_days: int = 252,
) -> dict[str, Any]:
    """Construct a realistic non-PSD correlation perturbation and compare Spectral vs Higham repair.

    Mimics asynchronous pairwise correlation estimation by introducing a triangle
    inconsistency across three assets (e.g. ``NVDA``, ``QQQ``, ``BTC-USD`` if present)
    while keeping the matrix symmetric, unit-diagonal, and bounded in ``[-0.98, 0.98]``.
    Computes the resulting negative-variance eigenportfolio and verifies that both
    Spectral Clipping and Higham (2002) restore full positive semi-definiteness.
    """
    if not isinstance(returns_df, pd.DataFrame) or returns_df.shape[1] < 3:
        raise ValueError("returns_df must be a pandas DataFrame with at least 3 asset columns.")

    clean = returns_df.dropna()
    if len(clean) < 10:
        raise ValueError("At least 10 aligned observations are required for PSD audit.")

    assets = list(clean.columns)
    scale_factor = float(trading_days) if annualize else 1.0
    cov_emp = _symmetrize(clean.cov(ddof=1).to_numpy(dtype=float) * scale_factor)
    corr_emp = _symmetrize(clean.corr().to_numpy(dtype=float))
    np.fill_diagonal(corr_emp, 1.0)
    stds = np.sqrt(np.diag(cov_emp))
    outer_std = np.outer(stds, stds)

    # Choose a realistic inconsistent triangle (a, b, c)
    if all(t in assets for t in ("NVDA", "QQQ", "BTC-USD")):
        idx_a = assets.index("NVDA")
        idx_b = assets.index("QQQ")
        idx_c = assets.index("BTC-USD")
    else:
        corr_no_diag = corr_emp.copy()
        np.fill_diagonal(corr_no_diag, -np.inf)
        flat_max = int(np.argmax(corr_no_diag))
        idx_a, idx_b = divmod(flat_max, len(assets))
        # Pick third asset with lowest average correlation to (a, b)
        candidates = [k for k in range(len(assets)) if k not in (idx_a, idx_b)]
        idx_c = min(candidates, key=lambda k: corr_emp[idx_a, k] + corr_emp[idx_b, k])

    # Apply realistic pairwise-stale shock and escalate cleanly if needed so min_eig < -0.05
    corr_broken = corr_emp.copy()
    applied_shock = float(shock_magnitude)
    for step in range(12):
        step_shock = applied_shock + 0.08 * step
        cand = corr_emp.copy()
        # Push (a, b) close to +1, push (a, c) strongly positive, push (b, c) strongly negative
        ab_val = float(np.clip(corr_emp[idx_a, idx_b] + step_shock, -0.98, 0.98))
        ac_val = float(np.clip(corr_emp[idx_a, idx_c] + step_shock, -0.98, 0.98))
        bc_val = float(np.clip(corr_emp[idx_b, idx_c] - step_shock, -0.98, 0.98))
        cand[idx_a, idx_b] = cand[idx_b, idx_a] = ab_val
        cand[idx_a, idx_c] = cand[idx_c, idx_a] = ac_val
        cand[idx_b, idx_c] = cand[idx_c, idx_b] = bc_val
        np.fill_diagonal(cand, 1.0)
        cand = _symmetrize(cand)
        corr_broken = cand
        applied_shock = step_shock
        if float(np.linalg.eigvalsh(corr_broken).min()) < -0.05:
            break

    cov_broken = _symmetrize(corr_broken * outer_std)

    # Aberrant negative-variance eigenportfolio (L1-normalized gross leverage = 1)
    eigvals_broken_asc, eigvecs_broken = np.linalg.eigh(cov_broken)
    w_raw = eigvecs_broken[:, 0]
    w_neg = w_raw / float(np.sum(np.abs(w_raw)))
    aberrant_var = float(w_neg @ cov_broken @ w_neg)

    # Repair via Spectral Clipping (covariance space + raw correlation space) and Higham (2002)
    cov_spectral = repair_covariance_psd(cov_broken, method="spectral")
    cov_higham = repair_covariance_psd(cov_broken, method="higham")
    corr_spectral = _cov_to_corr(cov_spectral)
    corr_spectral_raw = spectral_clip_psd(corr_broken)
    cov_spectral_corr_raw = _symmetrize(corr_spectral_raw * outer_std)
    corr_higham = higham_nearest_correlation(corr_broken)

    var_after_spectral = float(w_neg @ cov_spectral @ w_neg)
    var_after_higham = float(w_neg @ cov_higham @ w_neg)

    # Eigenvalues sorted descending
    eig_cov_emp = np.linalg.eigvalsh(cov_emp)[::-1]
    eig_cov_broken = eigvals_broken_asc[::-1]
    eig_cov_spectral = np.linalg.eigvalsh(cov_spectral)[::-1]
    eig_cov_higham = np.linalg.eigvalsh(cov_higham)[::-1]

    eig_corr_emp = np.linalg.eigvalsh(corr_emp)[::-1]
    eig_corr_broken = np.linalg.eigvalsh(corr_broken)[::-1]
    eig_corr_spectral = np.linalg.eigvalsh(corr_spectral)[::-1]
    eig_corr_higham = np.linalg.eigvalsh(corr_higham)[::-1]

    return {
        "assets": assets,
        "annualized": bool(annualize),
        "perturbed_triangle": (assets[idx_a], assets[idx_b], assets[idx_c]),
        "applied_shock": applied_shock,
        "perturbed_pairs": {
            f"{assets[idx_a]}__{assets[idx_b]}": {
                "before": float(corr_emp[idx_a, idx_b]),
                "after": float(corr_broken[idx_a, idx_b]),
            },
            f"{assets[idx_a]}__{assets[idx_c]}": {
                "before": float(corr_emp[idx_a, idx_c]),
                "after": float(corr_broken[idx_a, idx_c]),
            },
            f"{assets[idx_b]}__{assets[idx_c]}": {
                "before": float(corr_emp[idx_b, idx_c]),
                "after": float(corr_broken[idx_b, idx_c]),
            },
        },
        "cov_empirical": cov_emp,
        "cov_broken": cov_broken,
        "cov_spectral": cov_spectral,
        "cov_higham": cov_higham,
        "corr_empirical": corr_emp,
        "corr_broken": corr_broken,
        "corr_spectral": corr_spectral,
        "corr_spectral_raw": corr_spectral_raw,
        "corr_higham": corr_higham,
        "eigenvalues_cov": {
            "empirical": eig_cov_emp,
            "broken": eig_cov_broken,
            "spectral": eig_cov_spectral,
            "higham": eig_cov_higham,
        },
        "eigenvalues_corr": {
            "empirical": eig_corr_emp,
            "broken": eig_corr_broken,
            "spectral": eig_corr_spectral,
            "higham": eig_corr_higham,
        },
        "min_eigenvalue_cov": {
            "empirical": float(eig_cov_emp[-1]),
            "broken": float(eig_cov_broken[-1]),
            "spectral": float(eig_cov_spectral[-1]),
            "higham": float(eig_cov_higham[-1]),
        },
        "min_eigenvalue_corr": {
            "empirical": float(eig_corr_emp[-1]),
            "broken": float(eig_corr_broken[-1]),
            "spectral": float(eig_corr_spectral[-1]),
            "higham": float(eig_corr_higham[-1]),
        },
        "aberrant_weights": {asset: float(w) for asset, w in zip(assets, w_neg)},
        "aberrant_weights_array": w_neg,
        "aberrant_portfolio_variance": aberrant_var,
        "portfolio_variance_after_spectral": var_after_spectral,
        "portfolio_variance_after_higham": var_after_higham,
        "frobenius_cov": {
            "broken_to_spectral": float(np.linalg.norm(cov_spectral - cov_broken, ord="fro")),
            "broken_to_spectral_corr_raw": float(
                np.linalg.norm(cov_spectral_corr_raw - cov_broken, ord="fro")
            ),
            "broken_to_higham": float(np.linalg.norm(cov_higham - cov_broken, ord="fro")),
            "empirical_to_spectral": float(np.linalg.norm(cov_spectral - cov_emp, ord="fro")),
            "empirical_to_higham": float(np.linalg.norm(cov_higham - cov_emp, ord="fro")),
        },
        "frobenius_corr": {
            "broken_to_spectral": float(np.linalg.norm(corr_spectral - corr_broken, ord="fro")),
            "broken_to_spectral_raw": float(
                np.linalg.norm(corr_spectral_raw - corr_broken, ord="fro")
            ),
            "broken_to_higham": float(np.linalg.norm(corr_higham - corr_broken, ord="fro")),
            "empirical_to_spectral": float(np.linalg.norm(corr_spectral - corr_emp, ord="fro")),
            "empirical_to_higham": float(np.linalg.norm(corr_higham - corr_emp, ord="fro")),
        },
    }
