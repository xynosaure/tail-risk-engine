"""End-to-end quantitative tail-risk pipeline runner.

Loads all 6 cached assets, computes per-asset risk, distribution, and diagnostic
metrics plus portfolio-wide Cauchy-Schwarz and PSD covariance diagnostics,
persists ``data/processed/results_summary.json``, and optionally generates all
publication figures via ``src.plotting.generate_all_figures``.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (
    BENCHMARK,
    DEFAULT_RAW_DIR,
    TICKERS,
    compute_returns,
    load_aligned_returns,
    load_all_prices,
    load_pair_returns,
)
from src.diagnostics import (
    analyze_volatility_clustering,
    cauchy_schwarz_audit,
    chebyshev_bound_analysis,
    demonstrate_psd_violation_and_repair,
    jarque_bera_test,
    markov_bound_analysis,
)
from src.distributions import (
    analyze_hill_tail,
    analyze_lognormal_prices,
    fit_student_t,
)
from src.risk_metrics import (
    DEFAULT_ALPHAS,
    compute_beta_regime_breakdown,
    compute_max_drawdown,
    compute_rolling_beta,
    compute_var_es_table,
)

DEFAULT_OUTPUT_JSON = PROJECT_ROOT / "data" / "processed" / "results_summary.json"
MARKOV_SAMPLE_THRESHOLDS: tuple[float, ...] = (0.01, 0.02, 0.03, 0.05)


def to_json_safe(obj: Any) -> Any:
    """Recursively convert NumPy/Pandas/Path/non-finite values into strict RFC-8259 JSON types."""
    if obj is None:
        return None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (str,)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, np.ndarray):
        return [to_json_safe(item) for item in obj.tolist()]
    if isinstance(obj, pd.DataFrame):
        return [to_json_safe(row) for row in obj.to_dict(orient="records")]
    if isinstance(obj, pd.Series):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_safe(item) for item in obj]
    return str(obj)


def _summarize_rolling_beta(
    asset_returns: pd.Series,
    market_returns: pd.Series,
    window: int,
) -> dict[str, Any]:
    """Compute summary statistics for rolling OLS beta and correlation."""
    rb = compute_rolling_beta(asset_returns, market_returns, window=window)
    return {
        "window": int(window),
        "n_windows": int(len(rb)),
        "latest_date": rb.index[-1].date().isoformat(),
        "latest_beta": float(rb["rolling_beta"].iloc[-1]),
        "mean_beta": float(rb["rolling_beta"].mean()),
        "min_beta": float(rb["rolling_beta"].min()),
        "max_beta": float(rb["rolling_beta"].max()),
        "latest_corr": float(rb["rolling_corr"].iloc[-1]),
        "mean_corr": float(rb["rolling_corr"].mean()),
    }


def compute_asset_summary(
    ticker: str,
    prices: pd.Series,
    benchmark_returns: pd.Series,
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> dict[str, Any]:
    """Compute the full suite of tail-risk, distribution, and diagnostic metrics for one asset."""
    ret_df = compute_returns(prices)
    log_ret = ret_df["log_return"]
    arr = log_ret.to_numpy(dtype=float)

    daily_mean = float(np.mean(arr))
    daily_std = float(np.std(arr, ddof=1))
    annualized_return = float(daily_mean * 252.0)
    annualized_volatility = float(daily_std * np.sqrt(252.0))

    start_dt = prices.index.min()
    end_dt = prices.index.max()
    cal_days = max(int((end_dt - start_dt).days), 1)
    years = cal_days / 365.25
    cagr = float((float(prices.iloc[-1]) / float(prices.iloc[0])) ** (1.0 / years) - 1.0)

    # Fit Student-t MLE once and reuse parameters in VaR/ES table
    student_t_fit = fit_student_t(arr)
    t_params = (student_t_fit["df"], student_t_fit["loc"], student_t_fit["scale"])
    var_es = compute_var_es_table(arr, alphas=DEFAULT_ALPHAS, student_t_params=t_params)

    # Drawdown & underwater analytics
    drawdown = compute_max_drawdown(prices)

    # Beta & correlation breakdown vs benchmark (using pairwise inner alignment)
    if ticker == BENCHMARK:
        pair_asset = log_ret
        pair_bench = log_ret
    else:
        pair = load_pair_returns(ticker, BENCHMARK, return_type="log", raw_dir=raw_dir)
        pair_asset = pair[ticker]
        pair_bench = pair[BENCHMARK]

    beta_regimes = compute_beta_regime_breakdown(pair_asset, pair_bench)
    rolling_60d = _summarize_rolling_beta(pair_asset, pair_bench, window=60)
    rolling_252d = _summarize_rolling_beta(pair_asset, pair_bench, window=252)

    # Lognormal compounding & volatility drag wedge
    lognormal = analyze_lognormal_prices(prices, horizon_days=252)

    # Hill tail index & Pareto VaR extrapolations
    hill_raw = analyze_hill_tail(arr, alphas=(0.99, 0.995))
    hill_summary = {
        "n_total": hill_raw["n_total"],
        "n_pos_losses": hill_raw["n_pos_losses"],
        "optimal": hill_raw["optimal"],
        "var_extrapolations": hill_raw["var_extrapolations"],
    }

    # Jarque-Bera & Ljung-Box volatility clustering
    jb = jarque_bera_test(arr)
    vol_clust = analyze_volatility_clustering(arr, max_lag=20)
    ljung_box_summary = {
        "n_obs": vol_clust["n_obs"],
        "max_lag": vol_clust["max_lag"],
        "conf_bound_95": vol_clust["conf_bound_95"],
        "headline": vol_clust["headline"],
    }

    # Distribution-free Chebyshev & Markov bounds
    chebyshev_df = chebyshev_bound_analysis(arr, ks=(1, 2, 3, 4, 5))
    markov_df = markov_bound_analysis(arr, thresholds=MARKOV_SAMPLE_THRESHOLDS)

    return {
        "ticker": ticker,
        "overview": {
            "start_date": start_dt.date().isoformat(),
            "end_date": end_dt.date().isoformat(),
            "n_prices": int(len(prices)),
            "n_returns": int(len(log_ret)),
            "calendar_days": cal_days,
            "start_price": float(prices.iloc[0]),
            "end_price": float(prices.iloc[-1]),
            "daily_mean": daily_mean,
            "daily_std": daily_std,
            "annualized_return": annualized_return,
            "annualized_volatility": annualized_volatility,
            "cagr": cagr,
        },
        "var_es": var_es,
        "drawdown": drawdown,
        "beta_analysis": {
            "benchmark": BENCHMARK,
            "n_aligned_obs": int(len(pair_asset)),
            "regime_breakdown": beta_regimes,
            "rolling_60d": rolling_60d,
            "rolling_252d": rolling_252d,
        },
        "lognormal": lognormal,
        "student_t_fit": student_t_fit,
        "hill_pareto": hill_summary,
        "jarque_bera": jb,
        "ljung_box": ljung_box_summary,
        "chebyshev": chebyshev_df,
        "markov": markov_df,
    }


def compute_portfolio_summary(aligned_returns: pd.DataFrame) -> dict[str, Any]:
    """Compute portfolio-wide Cauchy-Schwarz pairwise audit and PSD covariance repair diagnostics."""
    cs_df = cauchy_schwarz_audit(aligned_returns)
    psd = demonstrate_psd_violation_and_repair(aligned_returns)

    return {
        "aligned_returns": {
            "tickers": list(aligned_returns.columns),
            "n_obs": int(len(aligned_returns)),
            "start_date": aligned_returns.index.min().date().isoformat(),
            "end_date": aligned_returns.index.max().date().isoformat(),
        },
        "cauchy_schwarz": {
            "n_pairs": int(len(cs_df)),
            "all_hold": bool(cs_df["cs_holds"].all()),
            "pairs": cs_df,
        },
        "psd_repair": {
            "assets": psd["assets"],
            "annualized": psd["annualized"],
            "perturbed_triangle": list(psd["perturbed_triangle"]),
            "applied_shock": psd["applied_shock"],
            "perturbed_pairs": psd["perturbed_pairs"],
            "eigenvalues_cov": psd["eigenvalues_cov"],
            "eigenvalues_corr": psd["eigenvalues_corr"],
            "min_eigenvalue_cov": psd["min_eigenvalue_cov"],
            "min_eigenvalue_corr": psd["min_eigenvalue_corr"],
            "aberrant_weights": psd["aberrant_weights"],
            "aberrant_portfolio_variance": psd["aberrant_portfolio_variance"],
            "portfolio_variance_after_spectral": psd["portfolio_variance_after_spectral"],
            "portfolio_variance_after_higham": psd["portfolio_variance_after_higham"],
            "frobenius_cov": psd["frobenius_cov"],
            "frobenius_corr": psd["frobenius_corr"],
            "corr_empirical": psd["corr_empirical"],
            "corr_broken": psd["corr_broken"],
            "corr_spectral": psd["corr_spectral"],
            "corr_higham": psd["corr_higham"],
        },
    }


def run_pipeline(
    raw_dir: Path = DEFAULT_RAW_DIR,
    output_json: Path = DEFAULT_OUTPUT_JSON,
    force_refresh: bool = False,
    skip_plots: bool = False,
) -> dict[str, Any]:
    """Execute full data-to-metrics-to-JSON (and optional plots) pipeline."""
    prices_map = load_all_prices(TICKERS, raw_dir=raw_dir, force_refresh=force_refresh)
    benchmark_returns = compute_returns(prices_map[BENCHMARK])["log_return"]
    aligned_returns = load_aligned_returns(
        TICKERS, return_type="log", raw_dir=raw_dir, force_refresh=force_refresh
    )

    assets_summary = {
        ticker: compute_asset_summary(
            ticker=ticker,
            prices=prices_map[ticker],
            benchmark_returns=benchmark_returns,
            raw_dir=raw_dir,
        )
        for ticker in TICKERS
    }
    portfolio_summary = compute_portfolio_summary(aligned_returns)

    payload = to_json_safe(
        {
            "metadata": {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "tickers": TICKERS,
                "benchmark": BENCHMARK,
                "alphas": list(DEFAULT_ALPHAS),
                "markov_thresholds": list(MARKOV_SAMPLE_THRESHOLDS),
            },
            "assets": assets_summary,
            "portfolio": portfolio_summary,
        }
    )

    output_json = Path(output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_json.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    tmp_path.replace(output_json)

    if not skip_plots:
        from src.plotting import generate_all_figures

        sig = inspect.signature(generate_all_figures)
        candidate_kwargs: dict[str, Any] = {
            "prices": prices_map,
            "prices_map": prices_map,
            "aligned_returns": aligned_returns,
            "summary": payload,
            "results_summary": payload,
            "raw_dir": raw_dir,
            "output_json": output_json,
        }
        accepted_kwargs = {
            k: v for k, v in candidate_kwargs.items() if k in sig.parameters
        }
        generate_all_figures(**accepted_kwargs)

    return payload


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full tail-risk-engine pipeline.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory containing cached raw CSV price files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_JSON,
        help="Output path for results_summary.json.",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Re-download raw prices via yfinance instead of reading cache.",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Compute metrics and write JSON summary without generating figures.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    payload = run_pipeline(
        raw_dir=args.raw_dir,
        output_json=args.output,
        force_refresh=args.force_refresh,
        skip_plots=args.skip_plots,
    )
    n_assets = len(payload["assets"])
    n_pairs = payload["portfolio"]["cauchy_schwarz"]["n_pairs"]
    out_size = Path(args.output).stat().st_size
    print(
        f"Pipeline completed: {n_assets} assets, {n_pairs} Cauchy-Schwarz pairs | "
        f"wrote {args.output} ({out_size:,} bytes)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
