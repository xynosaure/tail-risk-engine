"""Deterministic unit and integration tests for ``tail-risk-engine`` mathematical invariants."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (
    BENCHMARK,
    TICKERS,
    compute_returns,
    load_aligned_returns,
    load_all_prices,
    load_pair_returns,
)
from src.diagnostics import (
    cauchy_schwarz_audit,
    chebyshev_bound_analysis,
    demonstrate_psd_violation_and_repair,
    jarque_bera_test,
    ljung_box_test,
    markov_bound_analysis,
)
from src.distributions import (
    analyze_lognormal_prices,
    hill_estimator_grid,
    select_optimal_k,
)
from src.risk_metrics import (
    DEFAULT_ALPHAS,
    compute_beta_regime_breakdown,
    compute_max_drawdown,
    compute_ols_beta,
    compute_rolling_beta,
    compute_var_es_table,
    gaussian_es,
    gaussian_var,
    student_t_es_from_params,
    student_t_var_from_params,
)


@pytest.fixture(scope="module")
def all_prices() -> dict[str, pd.Series]:
    """Load all cached price series once per test module."""
    return load_all_prices(TICKERS)


@pytest.fixture(scope="module")
def all_log_returns(all_prices: dict[str, pd.Series]) -> dict[str, pd.Series]:
    """Compute daily log returns for each cached ticker."""
    return {t: compute_returns(p)["log_return"] for t, p in all_prices.items()}


@pytest.fixture(scope="module")
def aligned_log_returns() -> pd.DataFrame:
    """Load joint inner-aligned daily log returns across all 6 assets."""
    return load_aligned_returns(TICKERS, return_type="log")


def test_es_ge_var_all_methods_and_assets(
    all_log_returns: dict[str, pd.Series],
) -> None:
    """Verify ES >= VaR across historical, gaussian, and student_t for all assets and alphas."""
    for ticker in TICKERS:
        table = compute_var_es_table(all_log_returns[ticker], alphas=DEFAULT_ALPHAS)
        df_hat = table["student_t_params"]["df"]
        assert df_hat > 1.0, f"{ticker} fitted Student-t df={df_hat} <= 1"

        for method in ("historical", "gaussian", "student_t"):
            for alpha in DEFAULT_ALPHAS:
                var_val = table["var"][method][alpha]
                es_val = table["es"][method][alpha]
                assert np.isfinite(var_val), f"Non-finite VaR for {ticker}/{method}/{alpha}"
                assert np.isfinite(es_val), f"Non-finite ES for {ticker}/{method}/{alpha}"
                assert es_val >= var_val, (
                    f"ES < VaR for {ticker} ({method}, alpha={alpha}): "
                    f"ES={es_val} < VaR={var_val}"
                )


def test_max_drawdown_bounds_and_synthetic(
    all_prices: dict[str, pd.Series],
) -> None:
    """Verify 0 <= MDD <= 1 on all real assets and exact metrics on a synthetic series."""
    for ticker in TICKERS:
        mdd = compute_max_drawdown(all_prices[ticker])
        assert 0.0 <= mdd["max_drawdown"] <= 1.0
        assert mdd["peak_price"] >= mdd["trough_price"] > 0.0
        assert mdd["peak_to_trough_trading_days"] >= 0

    dates = pd.date_range("2020-01-01", periods=7, freq="D")
    synth_prices = pd.Series([100.0, 120.0, 90.0, 60.0, 80.0, 120.0, 130.0], index=dates)
    res = compute_max_drawdown(synth_prices)

    assert res["max_drawdown"] == pytest.approx(0.50, abs=1e-12)
    assert res["peak_price"] == pytest.approx(120.0, abs=1e-12)
    assert res["trough_price"] == pytest.approx(60.0, abs=1e-12)
    assert res["peak_date"] == "2020-01-02"
    assert res["trough_date"] == "2020-01-04"
    assert res["recovery_date"] == "2020-01-06"
    assert res["recovered"] is True
    assert res["peak_to_trough_trading_days"] == 2
    assert res["recovery_trading_days"] == 2
    assert res["total_drawdown_duration_trading_days"] == 4
    assert res["max_underwater_duration_trading_days"] == 4


def test_max_drawdown_unrecovered_series() -> None:
    """Verify unrecovered declining synthetic series marks recovered=False and recovery_date=None."""
    dates = pd.date_range("2022-01-01", periods=6, freq="D")
    declining = pd.Series([100.0, 95.0, 80.0, 70.0, 75.0, 85.0], index=dates)
    res = compute_max_drawdown(declining)

    assert res["max_drawdown"] == pytest.approx(0.30, abs=1e-12)
    assert res["peak_date"] == "2022-01-01"
    assert res["trough_date"] == "2022-01-04"
    assert res["recovered"] is False
    assert res["recovery_date"] is None
    assert res["recovery_trading_days"] is None
    assert res["total_drawdown_duration_trading_days"] is None
    assert res["max_underwater_recovered"] is False
    assert res["max_underwater_duration_trading_days"] == 5


def test_cauchy_schwarz_and_psd_repair(aligned_log_returns: pd.DataFrame) -> None:
    """Verify Cauchy-Schwarz across all 15 pairs and PSD violation + Spectral/Higham repairs."""
    cs_df = cauchy_schwarz_audit(aligned_log_returns)
    assert len(cs_df) == 15
    assert bool(cs_df["cs_holds"].all())
    assert np.all(cs_df["abs_cov"].to_numpy() <= cs_df["sigma_product"].to_numpy() + 1e-12)
    assert np.all((cs_df["corr"].to_numpy() >= -1.0 - 1e-12) & (cs_df["corr"].to_numpy() <= 1.0 + 1e-12))

    psd = demonstrate_psd_violation_and_repair(aligned_log_returns)
    assert psd["min_eigenvalue_corr"]["broken"] < 0.0
    assert psd["min_eigenvalue_cov"]["broken"] < 0.0
    assert psd["aberrant_portfolio_variance"] < 0.0

    for key in ("spectral", "higham"):
        assert psd["min_eigenvalue_cov"][key] >= -1e-10
        assert psd["min_eigenvalue_corr"][key] >= -1e-10
        assert np.all(psd["eigenvalues_cov"][key] >= -1e-10)
        assert np.all(psd["eigenvalues_corr"][key] >= -1e-10)

    assert psd["portfolio_variance_after_spectral"] >= 0.0
    assert psd["portfolio_variance_after_higham"] >= 0.0
    assert np.allclose(np.diag(psd["corr_higham"]), 1.0, atol=1e-12)


def test_markov_bound_never_violated(all_log_returns: dict[str, pd.Series]) -> None:
    """Verify Markov inequality holds across all thresholds on real and synthetic heavy-tailed data."""
    for ticker in TICKERS:
        df = markov_bound_analysis(all_log_returns[ticker])
        assert bool(df["bound_holds"].all())
        assert np.all(df["empirical_prob"].to_numpy() <= df["markov_bound"].to_numpy() + 1e-12)

    rng = np.random.default_rng(123)
    # Synthetic heavy-tailed Student-t(df=2.5) returns scaled to daily volatility
    synth_returns = 0.015 * rng.standard_t(df=2.5, size=20000)
    df_synth = markov_bound_analysis(synth_returns, thresholds=[0.005, 0.01, 0.02, 0.05, 0.10, 0.25])
    assert bool(df_synth["bound_holds"].all())
    assert np.all(df_synth["empirical_prob"].to_numpy() <= df_synth["markov_bound"].to_numpy() + 1e-12)


def test_chebyshev_bound_never_violated(all_log_returns: dict[str, pd.Series]) -> None:
    """Verify Chebyshev bounds (1/k^2) hold for k=1..5 on real data and synthetic Student-t(df=3)."""
    ks = (1, 2, 3, 4, 5)
    for ticker in TICKERS:
        df = chebyshev_bound_analysis(all_log_returns[ticker], ks=ks)
        assert bool(df["bound_holds"].all())
        assert np.all(df["empirical_prob"].to_numpy() <= df["chebyshev_bound"].to_numpy() + 1e-12)

    rng = np.random.default_rng(7)
    synth_t3 = 0.01 * rng.standard_t(df=3.0, size=30000)
    df_t3 = chebyshev_bound_analysis(synth_t3, ks=ks)
    assert bool(df_t3["bound_holds"].all())

    bound_at_2 = float(df_t3.loc[df_t3["k"] == 2.0, "chebyshev_bound"].iloc[0])
    bound_at_3 = float(df_t3.loc[df_t3["k"] == 3.0, "chebyshev_bound"].iloc[0])
    assert bound_at_2 == pytest.approx(0.25, abs=1e-12)
    assert bound_at_3 == pytest.approx(1.0 / 9.0, abs=1e-12)


def test_student_t_converges_to_gaussian_var_and_es() -> None:
    """Verify Student-t VaR/ES converge to Gaussian VaR/ES for large df, and ES=inf when df <= 1."""
    rng = np.random.default_rng(99)
    synth_norm = rng.normal(loc=0.0004, scale=0.012, size=5000)
    mu = float(np.mean(synth_norm))
    sigma = float(np.std(synth_norm, ddof=1))

    for alpha in DEFAULT_ALPHAS:
        g_var = gaussian_var(synth_norm, alpha=alpha)
        g_es = gaussian_es(synth_norm, alpha=alpha)
        t_var = student_t_var_from_params(mu=mu, scale=sigma, df=1e6, alpha=alpha)
        t_es = student_t_es_from_params(mu=mu, scale=sigma, df=1e6, alpha=alpha)

        assert abs(t_var - g_var) < 1e-4
        assert abs(t_es - g_es) < 1e-4

    assert np.isinf(student_t_es_from_params(mu=0.0, scale=0.01, df=1.0, alpha=0.99))
    assert np.isinf(student_t_es_from_params(mu=0.0, scale=0.01, df=0.75, alpha=0.95))


def test_jarque_bera_matches_scipy(all_log_returns: dict[str, pd.Series]) -> None:
    """Verify manual jarque_bera_test matches scipy.stats.jarque_bera to < 1e-8."""
    for ticker in TICKERS:
        arr = all_log_returns[ticker].to_numpy(dtype=float)
        res = jarque_bera_test(arr)
        sp_res = stats.jarque_bera(arr)
        assert abs(res["jb_stat"] - float(sp_res.statistic)) < 1e-8
        assert abs(res["p_value"] - float(sp_res.pvalue)) < 1e-8

    rng = np.random.default_rng(2024)
    normal_arr = rng.normal(loc=0.0, scale=0.02, size=4000)
    res_norm = jarque_bera_test(normal_arr)
    sp_norm = stats.jarque_bera(normal_arr)
    assert abs(res_norm["jb_stat"] - float(sp_norm.statistic)) < 1e-8
    assert abs(res_norm["p_value"] - float(sp_norm.pvalue)) < 1e-8


def test_ljung_box_matches_statsmodels(all_log_returns: dict[str, pd.Series]) -> None:
    """Verify manual ljung_box_test matches statsmodels.acorr_ljungbox to < 1e-8 on r_t and r_t^2."""
    for ticker in ("^GSPC", "BTC-USD"):
        r = all_log_returns[ticker].to_numpy(dtype=float)
        for series in (r, r ** 2):
            manual = ljung_box_test(series, max_lag=20)
            sm_df = acorr_ljungbox(series, lags=20, return_df=True)
            assert np.max(np.abs(manual["q_stat"].to_numpy() - sm_df["lb_stat"].to_numpy())) < 1e-8
            assert np.max(np.abs(manual["p_value"].to_numpy() - sm_df["lb_pvalue"].to_numpy())) < 1e-8


def test_hill_estimator_recovers_synthetic_pareto_alpha() -> None:
    """Verify Hill estimator recovers true Pareto tail index alpha=2.5 within +-0.15 on N=50000."""
    rng = np.random.default_rng(42)
    n = 50000
    true_alpha = 2.5
    u = rng.uniform(0.0, 1.0, size=n)
    pareto_losses = (1.0 - u) ** (-1.0 / true_alpha)

    grid = hill_estimator_grid(pareto_losses, is_losses=True, k_min=100, k_max=5000)
    opt = select_optimal_k(grid, n_pos_losses=n)

    assert abs(opt["alpha_star"] - true_alpha) <= 0.15
    # Also check midpoint of the Hill stability grid
    mid_alpha = float(grid.loc[grid["k"] == 2500, "alpha_hat"].iloc[0])
    assert abs(mid_alpha - true_alpha) <= 0.15


def test_lognormal_mean_exceeds_median(all_prices: dict[str, pd.Series]) -> None:
    """Verify Lognormal theoretical mean > median, exact ratio e^(sigma^2/2), and real asset execution."""
    for ticker in ("BTC-USD", "^GSPC"):
        res = analyze_lognormal_prices(all_prices[ticker], horizon_days=252)
        sigma_h = res["sigma_horizon"]
        assert sigma_h > 0.0
        assert res["theoretical_mean"] > res["theoretical_median"]
        expected_ratio = float(np.exp(0.5 * sigma_h * sigma_h))
        assert res["theoretical_mean_to_median_ratio"] == pytest.approx(expected_ratio, rel=1e-12)
        assert res["empirical_rolling_n"] > 0
        assert res["empirical_nonoverlap_n"] > 0


def test_beta_regime_breakdown_consistency(
    all_log_returns: dict[str, pd.Series],
) -> None:
    """Verify self-beta of ^GSPC is 1.0 and regime breakdowns + rolling betas work for NVDA, QQQ, BTC-USD."""
    gspc_ret = all_log_returns[BENCHMARK]
    self_ols = compute_ols_beta(gspc_ret, gspc_ret)
    assert self_ols["beta"] == pytest.approx(1.0, abs=1e-12)
    assert self_ols["alpha"] == pytest.approx(0.0, abs=1e-12)
    assert self_ols["r_squared"] == pytest.approx(1.0, abs=1e-12)

    for ticker in ("NVDA", "QQQ", "BTC-USD"):
        pair = load_pair_returns(ticker, BENCHMARK, return_type="log")
        breakdown = compute_beta_regime_breakdown(pair[ticker], pair[BENCHMARK])
        for regime in ("full", "normal", "stress"):
            assert regime in breakdown["regimes"]
            assert np.isfinite(breakdown["regimes"][regime]["beta"])
            assert -1.0 - 1e-12 <= breakdown["regimes"][regime]["correlation"] <= 1.0 + 1e-12

        rolling_60 = compute_rolling_beta(pair[ticker], pair[BENCHMARK], window=60)
        assert not rolling_60.empty
        assert np.all(np.isfinite(rolling_60["rolling_beta"].to_numpy()))
