"""Market data loading, caching, and return-computation utilities."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

TICKERS: list[str] = ["^GSPC", "^FCHI", "QQQ", "NVDA", "BTC-USD", "TLT"]
BENCHMARK: str = "^GSPC"

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"

ReturnType = Literal["log", "simple"]


def ticker_to_filename(ticker: str) -> str:
    """Convert a Yahoo Finance ticker symbol into a deterministic CSV filename.

    Examples:
        ``"^GSPC"`` -> ``"GSPC.csv"``
        ``"^FCHI"`` -> ``"FCHI.csv"``
        ``"BTC-USD"`` -> ``"BTC-USD.csv"``
    """
    cleaned = ticker.lstrip("^").strip()
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", cleaned)
    if not sanitized:
        raise ValueError(f"Cannot derive filename from ticker {ticker!r}")
    return f"{sanitized}.csv"


def _normalize_price_series(series: pd.Series, ticker: str) -> pd.Series:
    """Ensure a DatetimeIndex (tz-naive), sorted, deduplicated, clean numeric Series."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    idx = pd.to_datetime(s.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    # Normalize to date precision in case timestamps include intraday hours/tz offsets
    idx = idx.normalize()
    s = pd.Series(s.to_numpy(dtype=float), index=idx, name=ticker)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s.index.name = "Date"
    s = s[s > 0]
    if s.empty:
        raise ValueError(f"Price series for {ticker!r} is empty after normalization.")
    return s


def _extract_close_series(df: pd.DataFrame, ticker: str) -> pd.Series:
    """Extract a 1-D adjusted/close price Series from a yfinance DataFrame."""
    if df is None or df.empty:
        raise ValueError(f"Empty DataFrame returned for {ticker!r}.")

    if isinstance(df.columns, pd.MultiIndex):
        level0 = df.columns.get_level_values(0)
        for col_name in ("Adj Close", "Close"):
            if col_name in level0:
                sub = df.xs(col_name, axis=1, level=0)
                if isinstance(sub, pd.DataFrame):
                    if ticker in sub.columns:
                        raw_series = sub[ticker]
                    else:
                        raw_series = sub.iloc[:, 0]
                else:
                    raw_series = sub
                return _normalize_price_series(raw_series, ticker)
        raise KeyError(
            f"Neither 'Adj Close' nor 'Close' found in MultiIndex columns for {ticker!r}: "
            f"{list(df.columns)}"
        )

    for col_name in ("Adj Close", "Close"):
        if col_name in df.columns:
            return _normalize_price_series(df[col_name], ticker)

    raise KeyError(
        f"Neither 'Adj Close' nor 'Close' found in columns for {ticker!r}: "
        f"{list(df.columns)}"
    )


def _read_cached_csv(csv_path: Path, ticker: str) -> pd.Series:
    """Read a cached single-ticker CSV file into a normalized price Series."""
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    if df.empty:
        raise ValueError(f"Cached CSV {csv_path} is empty.")
    col = "price" if "price" in df.columns else df.columns[0]
    return _normalize_price_series(df[col], ticker)


def _write_cached_csv(series: pd.Series, csv_path: Path) -> None:
    """Persist a price Series to CSV atomically via a temporary file."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = csv_path.with_suffix(".csv.tmp")
    out_df = series.rename("price").to_frame()
    out_df.to_csv(tmp_path, index_label="Date")
    tmp_path.replace(csv_path)


def load_price_series(
    ticker: str,
    raw_dir: Path = DEFAULT_RAW_DIR,
    period: str = "10y",
    force_refresh: bool = False,
) -> pd.Series:
    """Load daily adjusted close prices for ``ticker``, using cache-first persistence.

    If ``force_refresh`` is False and a valid non-empty CSV exists in ``raw_dir``,
    the series is loaded locally. Otherwise it downloads via ``yfinance`` and writes
    the CSV cache. If downloading fails and a valid cache exists, it falls back to
    the cached CSV automatically.
    """
    raw_dir = Path(raw_dir)
    csv_path = raw_dir / ticker_to_filename(ticker)
    has_cache = csv_path.exists() and csv_path.stat().st_size > 0

    if not force_refresh and has_cache:
        return _read_cached_csv(csv_path, ticker)

    try:
        df = yf.download(
            tickers=ticker,
            period=period,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        series = _extract_close_series(df, ticker)
        _write_cached_csv(series, csv_path)
        return series
    except Exception as exc:
        if has_cache:
            logger.warning(
                "Download failed for %s (%s); falling back to cached file %s.",
                ticker,
                exc,
                csv_path,
            )
            return _read_cached_csv(csv_path, ticker)
        raise RuntimeError(
            f"Failed to download {ticker!r} and no local cache exists at {csv_path}."
        ) from exc


def load_all_prices(
    tickers: list[str] = TICKERS,
    raw_dir: Path = DEFAULT_RAW_DIR,
    period: str = "10y",
    force_refresh: bool = False,
) -> dict[str, pd.Series]:
    """Load daily adjusted price Series for all requested tickers."""
    return {
        ticker: load_price_series(
            ticker=ticker,
            raw_dir=raw_dir,
            period=period,
            force_refresh=force_refresh,
        )
        for ticker in tickers
    }


def compute_returns(prices: pd.Series) -> pd.DataFrame:
    """Compute daily simple and log returns from a positive price Series.

    Returns a DataFrame with columns ``["price", "simple_return", "log_return"]``
    and no NaN values (the initial observation without a prior price is dropped).
    """
    clean_prices = prices.sort_index().astype(float)
    simple_ret = clean_prices.pct_change()
    log_ret = np.log(clean_prices / clean_prices.shift(1))
    df = pd.DataFrame(
        {
            "price": clean_prices,
            "simple_return": simple_ret,
            "log_return": log_ret,
        },
        index=clean_prices.index,
    )
    return df.dropna()


def _select_return_column(return_type: str) -> str:
    if return_type == "log":
        return "log_return"
    if return_type == "simple":
        return "simple_return"
    raise ValueError(f"Unsupported return_type={return_type!r}; expected 'log' or 'simple'.")


def load_aligned_returns(
    tickers: list[str] = TICKERS,
    return_type: ReturnType = "log",
    raw_dir: Path = DEFAULT_RAW_DIR,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Return an inner-joined DataFrame of aligned daily returns across ``tickers``."""
    col = _select_return_column(return_type)
    prices_map = load_all_prices(
        tickers=tickers,
        raw_dir=raw_dir,
        force_refresh=force_refresh,
    )
    series_list = [
        compute_returns(prices_map[t])[col].rename(t) for t in tickers
    ]
    aligned = pd.concat(series_list, axis=1, join="inner").dropna()
    return aligned.sort_index()


def load_pair_returns(
    asset: str,
    benchmark: str = BENCHMARK,
    return_type: ReturnType = "log",
    raw_dir: Path = DEFAULT_RAW_DIR,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Return an inner-joined 2-column DataFrame ``[asset, benchmark]`` of daily returns.

    Pairwise inner joining preserves maximum overlapping history (for instance,
    when pairing 24/7 crypto assets like ``BTC-USD`` with 5-day equity benchmarks).
    """
    col = _select_return_column(return_type)
    asset_prices = load_price_series(
        asset, raw_dir=raw_dir, force_refresh=force_refresh
    )
    bench_prices = load_price_series(
        benchmark, raw_dir=raw_dir, force_refresh=force_refresh
    )
    asset_ret = compute_returns(asset_prices)[col].rename(asset)
    bench_ret = compute_returns(bench_prices)[col].rename(benchmark)
    paired = pd.concat([asset_ret, bench_ret], axis=1, join="inner").dropna()
    return paired.sort_index()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    prices = load_all_prices(TICKERS)
    print("=== Cached Raw Price Series ===")
    for ticker, series in prices.items():
        csv_file = DEFAULT_RAW_DIR / ticker_to_filename(ticker)
        nan_count = int(series.isna().sum())
        print(
            f"{ticker:8s} | {csv_file.name:12s} | rows={len(series):4d} | "
            f"start={series.index.min().date()} | end={series.index.max().date()} | "
            f"nans={nan_count}"
        )

    aligned = load_aligned_returns(TICKERS, return_type="log")
    print(
        f"\nJoint aligned log returns: shape={aligned.shape}, "
        f"range={aligned.index.min().date()}..{aligned.index.max().date()}, "
        f"nans={int(aligned.isna().sum().sum())}"
    )

    print("\n=== Pairwise Log Returns vs Benchmark ===")
    for ticker in TICKERS:
        if ticker == BENCHMARK:
            continue
        pair = load_pair_returns(ticker, BENCHMARK, return_type="log")
        print(
            f"{ticker:8s} vs {BENCHMARK}: rows={len(pair):4d} | "
            f"start={pair.index.min().date()} | end={pair.index.max().date()} | "
            f"nans={int(pair.isna().sum().sum())}"
        )
