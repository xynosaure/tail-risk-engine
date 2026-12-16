"""Interactive quantitative risk dashboard for the Tail Risk Engine."""

from __future__ import annotations

import io
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from scipy import stats

# Ensure repository root is importable regardless of working directory.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import (
    BENCHMARK,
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
    hill_pareto_var,
    lognormal_pdf,
    compute_qq_data,
)
from src.risk_metrics import (
    NAMED_CRISIS_WINDOWS,
    compute_beta_regime_breakdown,
    compute_drawdown_series,
    compute_es_suite,
    compute_max_drawdown,
    compute_rolling_beta,
    compute_var_es_table,
    gaussian_es,
    gaussian_var,
    historical_es,
    historical_var,
    student_t_es,
    student_t_var,
)

# ---------------------------------------------------------------------------
# Theme & Styling Constants
# ---------------------------------------------------------------------------

COLORS = {
    "bg": "#0F1115",
    "card": "#161920",
    "border": "#252A34",
    "grid": "#252A34",
    "text": "#E6E8EC",
    "muted": "#9AA3B2",
    "cyan": "#4E80B0",
    "slate": "#6B7A90",
    "coral": "#C85A53",
    "amber": "#D49A4A",
    "emerald": "#5B9A78",
    "violet": "#9A8FB8",
}

TICKER_LABELS: dict[str, str] = {
    "^GSPC": "^GSPC — S&P 500 Index",
    "^FCHI": "^FCHI — CAC 40 Index",
    "QQQ": "QQQ — Nasdaq-100 ETF",
    "NVDA": "NVDA — NVIDIA Corp.",
    "BTC-USD": "BTC-USD — Bitcoin",
    "TLT": "TLT — 20+ Yr Treasury ETF",
}

CRISIS_DISPLAY_NAMES: dict[str, str] = {
    "covid_2020": "COVID-19 Crash (2020)",
    "bear_2022": "2022 Rate-Hike Bear",
}


def _inject_custom_css() -> None:
    """Apply institutional dark quantitative styling for KPI cards, tabs, and sidebar."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {COLORS["bg"]};
            color: {COLORS["text"]};
            font-family: 'Inter', 'DejaVu Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        }}
        [data-testid="stSidebar"] {{
            background-color: {COLORS["card"]};
            border-right: 1px solid {COLORS["border"]};
        }}
        [data-testid="stMetric"] {{
            background-color: {COLORS["card"]};
            border: 1px solid {COLORS["border"]};
            border-radius: 8px;
            padding: 12px 14px;
            box-shadow: none;
        }}
        [data-testid="stMetricLabel"] {{
            font-size: 0.78rem;
            color: {COLORS["muted"]};
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}
        [data-testid="stMetricValue"] {{
            font-size: 1.45rem;
            font-weight: 700;
            color: {COLORS["text"]};
        }}
        .kpi-sub {{
            font-size: 0.75rem;
            color: {COLORS["muted"]};
            margin-top: -6px;
            margin-bottom: 10px;
            padding-left: 4px;
        }}
        .section-card {{
            background-color: {COLORS["card"]};
            border: 1px solid {COLORS["border"]};
            border-radius: 8px;
            padding: 14px 16px;
            margin-bottom: 12px;
        }}
        .badge-danger {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            background-color: rgba(200, 90, 83, 0.16);
            color: {COLORS["coral"]};
            border: 1px solid rgba(200, 90, 83, 0.40);
        }}
        .badge-warn {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            background-color: rgba(212, 154, 74, 0.16);
            color: {COLORS["amber"]};
            border: 1px solid rgba(212, 154, 74, 0.40);
        }}
        .badge-ok {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            background-color: rgba(91, 154, 120, 0.16);
            color: {COLORS["emerald"]};
            border: 1px solid rgba(91, 154, 120, 0.40);
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
            border-bottom: 1px solid {COLORS["border"]};
        }}
        .stTabs [data-baseweb="tab"] {{
            background-color: {COLORS["card"]};
            border: 1px solid {COLORS["border"]};
            border-radius: 6px 6px 0 0;
            padding: 8px 16px;
            color: {COLORS["muted"]};
            font-weight: 600;
        }}
        .stTabs [aria-selected="true"] {{
            color: {COLORS["text"]} !important;
            border-color: {COLORS["cyan"]} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _apply_quant_layout(
    fig: go.Figure,
    title: str = "",
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 420,
    hovermode: str = "closest",
) -> go.Figure:
    """Apply consistent institutional dark Plotly layout across all charts."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=COLORS["bg"],
        plot_bgcolor=COLORS["card"],
        font=dict(family="Inter, DejaVu Sans, sans-serif", color=COLORS["text"], size=12),
        title=dict(text=title, font=dict(size=15, color=COLORS["text"]), x=0.01, xanchor="left"),
        height=height,
        hovermode=hovermode,
        margin=dict(l=52, r=24, t=54, b=46),
        legend=dict(
            bgcolor="rgba(22, 25, 32, 0.92)",
            bordercolor=COLORS["border"],
            borderwidth=1,
            font=dict(size=11, color=COLORS["text"]),
        ),
    )
    fig.update_xaxes(
        title_text=xaxis_title,
        gridcolor=COLORS["grid"],
        zerolinecolor=COLORS["border"],
        showline=True,
        linecolor=COLORS["border"],
        tickfont=dict(color=COLORS["muted"]),
    )
    fig.update_yaxes(
        title_text=yaxis_title,
        gridcolor=COLORS["grid"],
        zerolinecolor=COLORS["border"],
        showline=True,
        linecolor=COLORS["border"],
        tickfont=dict(color=COLORS["muted"]),
    )
    return fig


# ---------------------------------------------------------------------------
# Cached Data & Analytics Loaders
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def get_all_prices() -> dict[str, pd.Series]:
    """Load daily adjusted price Series for all configured tickers."""
    return load_all_prices(TICKERS, force_refresh=False)


@st.cache_data(show_spinner=False)
def get_aligned_returns() -> pd.DataFrame:
    """Load inner-joined daily log returns across all tickers."""
    return load_aligned_returns(TICKERS, return_type="log", force_refresh=False)


@st.cache_data(show_spinner=False)
def get_pair_returns(asset: str, benchmark: str = BENCHMARK) -> pd.DataFrame:
    """Load pairwise aligned daily log returns against benchmark."""
    return load_pair_returns(asset=asset, benchmark=benchmark, return_type="log", force_refresh=False)


@st.cache_data(show_spinner=False)
def get_asset_analytics(ticker: str) -> dict[str, Any]:
    """Compute and cache ticker-level distribution, drawdown, and diagnostic models."""
    prices_map = get_all_prices()
    prices = prices_map[ticker]
    ret_df = compute_returns(prices)
    log_ret = ret_df["log_return"]

    drawdown_df = compute_drawdown_series(prices)
    max_dd = compute_max_drawdown(prices)
    t_fit = fit_student_t(log_ret)
    t_params = (t_fit["df"], t_fit["loc"], t_fit["scale"])
    qq_data = compute_qq_data(log_ret, student_t_params=t_params)
    hill_info = analyze_hill_tail(log_ret, alphas=(0.95, 0.99, 0.995))
    lognormal_info = analyze_lognormal_prices(prices, horizon_days=252, is_log_returns=False)
    jb_info = jarque_bera_test(log_ret)
    vol_cluster = analyze_volatility_clustering(log_ret, max_lag=20)
    markov_df = markov_bound_analysis(log_ret)
    chebyshev_df = chebyshev_bound_analysis(log_ret, ks=(1, 2, 3, 4, 5))

    return {
        "prices": prices,
        "ret_df": ret_df,
        "log_ret": log_ret,
        "drawdown_df": drawdown_df,
        "max_dd": max_dd,
        "t_fit": t_fit,
        "t_params": t_params,
        "qq_data": qq_data,
        "hill_info": hill_info,
        "lognormal_info": lognormal_info,
        "jb_info": jb_info,
        "vol_cluster": vol_cluster,
        "markov_df": markov_df,
        "chebyshev_df": chebyshev_df,
    }


def _refresh_market_data() -> tuple[bool, str]:
    """Attempt live market data refresh with graceful offline fallback."""
    st.cache_data.clear()
    log_buffer = io.StringIO()
    data_logger = logging.getLogger("src.data_loader")
    handler = logging.StreamHandler(log_buffer)
    handler.setLevel(logging.WARNING)
    data_logger.addHandler(handler)
    try:
        load_all_prices(TICKERS, force_refresh=True)
        warn_text = log_buffer.getvalue().strip()
        if warn_text:
            return False, "Network unavailable during refresh — using locally cached market data."
        return True, "Market data refreshed from Yahoo Finance."
    except Exception as exc:
        return False, f"Market data refresh failed ({exc}). Using cached data if available."
    finally:
        data_logger.removeHandler(handler)


def _format_p_value(p: float | None) -> str:
    """Format very small p-values legibly."""
    if p is None or not np.isfinite(p):
        return "N/A"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


# ---------------------------------------------------------------------------
# Tab 1: Risk & Drawdown
# ---------------------------------------------------------------------------


def _render_tab_risk_drawdown(
    ticker: str,
    analytics: dict[str, Any],
    alpha: float,
    k_used: int,
    rolling_window: int,
) -> None:
    """Render return distribution, VaR/ES suite, drawdowns, and beta regime breakdown."""
    log_ret: pd.Series = analytics["log_ret"]
    ret_arr = log_ret.to_numpy(dtype=float)
    t_fit = analytics["t_fit"]
    t_params = analytics["t_params"]
    drawdown_df: pd.DataFrame = analytics["drawdown_df"]
    max_dd: dict[str, Any] = analytics["max_dd"]

    # Point estimates at selected alpha
    var_gauss = gaussian_var(ret_arr, alpha=alpha)
    var_emp = historical_var(ret_arr, alpha=alpha)
    var_t = student_t_var(ret_arr, alpha=alpha, params=t_params)
    hill_res = hill_pareto_var(ret_arr, confidence=alpha, k=k_used)
    var_hill = float(hill_res["var_hill"])

    es_gauss = gaussian_es(ret_arr, alpha=alpha)
    es_emp = historical_es(ret_arr, alpha=alpha)
    es_t = student_t_es(ret_arr, alpha=alpha, params=t_params)

    # 1. Return Distribution + Fitted Curves + VaR / ES Thresholds
    x_min = float(np.percentile(ret_arr, 0.1)) * 1.25
    x_max = float(np.percentile(ret_arr, 99.9)) * 1.25
    x_bound = max(abs(x_min), abs(x_max), var_hill * 1.15, es_t * 1.1)
    x_grid = np.linspace(-x_bound, x_bound, 500)

    gauss_pdf = stats.norm.pdf(x_grid, loc=float(np.mean(ret_arr)), scale=float(np.std(ret_arr, ddof=1)))
    t_pdf = stats.t.pdf(x_grid, df=t_fit["df"], loc=t_fit["loc"], scale=t_fit["scale"])

    hist_counts_dist, _ = np.histogram(ret_arr * 100.0, bins=90, density=True)
    y_max_dist = float(
        max(
            float(np.max(hist_counts_dist)) if hist_counts_dist.size > 0 else 0.0,
            float(np.max(gauss_pdf / 100.0)),
            float(np.max(t_pdf / 100.0)),
        )
    ) * 1.06

    fig_dist = go.Figure()
    fig_dist.add_trace(
        go.Histogram(
            x=ret_arr * 100.0,
            nbinsx=90,
            histnorm="probability density",
            name="Empirical Daily Log Returns",
            marker=dict(
                color="rgba(107, 122, 144, 0.45)",
                line=dict(color="rgba(107, 122, 144, 0.72)", width=0.6),
            ),
        )
    )
    fig_dist.add_trace(
        go.Scatter(
            x=x_grid * 100.0,
            y=gauss_pdf / 100.0,
            mode="lines",
            name="Gaussian Fit",
            line=dict(color=COLORS["amber"], width=2.0, dash="dash"),
        )
    )
    fig_dist.add_trace(
        go.Scatter(
            x=x_grid * 100.0,
            y=t_pdf / 100.0,
            mode="lines",
            name=f"Student-t MLE (ν={t_fit['df']:.2f})",
            line=dict(color=COLORS["cyan"], width=2.2),
        )
    )

    risk_lines = [
        (-var_gauss * 100.0, f"Gauss VaR: -{var_gauss:.2%}", COLORS["amber"], "dash", 1.8),
        (-var_emp * 100.0, f"Emp VaR: -{var_emp:.2%}", COLORS["violet"], "dashdot", 1.8),
        (-var_hill * 100.0, f"Hill VaR: -{var_hill:.2%}", COLORS["coral"], "solid", 2.0),
        (-es_emp * 100.0, f"Emp ES: -{es_emp:.2%}", COLORS["coral"], "dot", 2.0),
        (-es_t * 100.0, f"Student-t ES: -{es_t:.2%}", COLORS["emerald"], "dot", 1.8),
    ]
    for x_pos, label, color, dash_style, width in risk_lines:
        fig_dist.add_trace(
            go.Scatter(
                x=[x_pos, x_pos],
                y=[0.0, y_max_dist],
                mode="lines",
                name=label,
                line=dict(color=color, width=width, dash=dash_style),
                hovertemplate=f"{label}<extra></extra>",
            )
        )

    _apply_quant_layout(
        fig_dist,
        title=f"{ticker} Daily Log-Return Distribution & Left-Tail Risk Thresholds (α = {alpha:.1%})",
        xaxis_title="Daily Log Return (%)",
        yaxis_title="Density",
        height=430,
    )
    st.plotly_chart(fig_dist, width="stretch", theme=None)

    # 2. VaR & ES Comparison Table across 95%, 99%, 99.5%
    st.markdown("#### Tail Risk Comparison Matrix (95%, 99%, 99.5%)")
    suite = compute_var_es_table(ret_arr, alphas=(0.95, 0.99, 0.995), student_t_params=t_params)
    hill_95 = hill_pareto_var(ret_arr, confidence=0.95, k=k_used)
    hill_99 = hill_pareto_var(ret_arr, confidence=0.99, k=k_used)
    hill_995 = hill_pareto_var(ret_arr, confidence=0.995, k=k_used)
    hill_by_alpha = {0.95: hill_95, 0.99: hill_99, 0.995: hill_995}

    table_rows: list[dict[str, str]] = []
    for a_val in (0.95, 0.99, 0.995):
        h_info = hill_by_alpha[a_val]
        table_rows.append(
            {
                "Confidence": f"{a_val:.1%}",
                "Gaussian VaR": f"{suite['var']['gaussian'][a_val]:.2%}",
                "Historical VaR": f"{suite['var']['historical'][a_val]:.2%}",
                "Student-t VaR": f"{suite['var']['student_t'][a_val]:.2%}",
                "Hill/Pareto VaR": f"{h_info['var_hill']:.2%}",
                "Hidden Risk Gap (Hill - Gauss)": f"{h_info['hidden_risk_gap_abs']:+.2%} ({h_info['hidden_risk_gap_pct']:+.1f}%)",
                "Gaussian ES": f"{suite['es']['gaussian'][a_val]:.2%}",
                "Historical ES": f"{suite['es']['historical'][a_val]:.2%}",
                "Student-t ES": f"{suite['es']['student_t'][a_val]:.2%}",
                "Hist ES / VaR": f"{suite['es_to_var_ratio']['historical'][a_val]:.2f}x",
            }
        )
    st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

    # 3. Price + Running Peak AND Underwater Drawdown Curve
    st.markdown("#### Price Trajectory, Running Peak & Underwater Drawdown")
    dd_col1, dd_col2, dd_col3, dd_col4 = st.columns(4)
    dd_col1.metric("Max Drawdown", f"-{max_dd['max_drawdown']:.2%}")
    dd_col2.metric("Peak → Trough", f"{max_dd['peak_to_trough_trading_days']} trading days")
    rec_text = (
        f"{max_dd['recovery_trading_days']} trading days"
        if max_dd["recovered"]
        else "Unrecovered"
    )
    dd_col3.metric("Trough → Recovery", rec_text)
    dd_col4.metric(
        "Longest Underwater Spell",
        f"{max_dd['max_underwater_duration_trading_days']} trading days",
    )

    fig_dd = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.55, 0.45],
        subplot_titles=(f"{ticker} Adjusted Price vs Running Peak", "Underwater Drawdown (%)"),
    )
    fig_dd.add_trace(
        go.Scatter(
            x=drawdown_df.index,
            y=drawdown_df["running_peak"],
            mode="lines",
            name="Running Peak",
            line=dict(color=COLORS["amber"], width=1.6, dash="dot"),
        ),
        row=1,
        col=1,
    )
    fig_dd.add_trace(
        go.Scatter(
            x=drawdown_df.index,
            y=drawdown_df["price"],
            mode="lines",
            name="Adjusted Price",
            line=dict(color=COLORS["cyan"], width=2.0),
        ),
        row=1,
        col=1,
    )
    fig_dd.add_trace(
        go.Scatter(
            x=drawdown_df.index,
            y=drawdown_df["underwater"] * 100.0,
            mode="lines",
            name="Underwater (%)",
            fill="tozeroy",
            fillcolor="rgba(200, 90, 83, 0.24)",
            line=dict(color=COLORS["coral"], width=1.8),
        ),
        row=2,
        col=1,
    )

    # Highlight peak and trough dates on the drawdown chart
    fig_dd.add_trace(
        go.Scatter(
            x=[pd.Timestamp(max_dd["peak_date"]), pd.Timestamp(max_dd["trough_date"])],
            y=[max_dd["peak_price"], max_dd["trough_price"]],
            mode="markers",
            name="Max DD Peak / Trough",
            marker=dict(color=[COLORS["emerald"], COLORS["coral"]], size=9, symbol="diamond"),
        ),
        row=1,
        col=1,
    )

    _apply_quant_layout(fig_dd, title="", height=520, hovermode="x unified")
    fig_dd.update_yaxes(title_text="Price", row=1, col=1)
    fig_dd.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
    fig_dd.update_xaxes(title_text="Date", row=2, col=1)
    st.plotly_chart(fig_dd, width="stretch", theme=None)

    # 4. Beta & Correlation Breakdown vs ^GSPC
    st.markdown("#### Conditional Beta & Correlation Breakdown")
    beta_asset = "NVDA" if ticker == BENCHMARK else ticker
    if ticker == BENCHMARK:
        st.info(
            f"`{BENCHMARK}` is the market benchmark itself (self-beta = 1.00, correlation = 1.00). "
            f"Showing `{beta_asset}` vs `{BENCHMARK}` below to illustrate stress-regime beta behavior."
        )

    pair_df = get_pair_returns(beta_asset, BENCHMARK)
    regime_info = compute_beta_regime_breakdown(pair_df[beta_asset], pair_df[BENCHMARK], stress_quantile=0.05)
    rolling_df = compute_rolling_beta(pair_df[beta_asset], pair_df[BENCHMARK], window=rolling_window)

    stress_thresh = float(regime_info["stress_threshold"])
    stress_mask = pair_df[BENCHMARK] <= stress_thresh
    normal_mask = ~stress_mask

    regimes = regime_info["regimes"]
    x_norm = pair_df.loc[normal_mask, BENCHMARK].to_numpy(dtype=float)
    x_stress = pair_df.loc[stress_mask, BENCHMARK].to_numpy(dtype=float)

    col_scat, col_roll = st.columns(2)
    with col_scat:
        fig_scat = go.Figure()
        fig_scat.add_trace(
            go.Scattergl(
                x=x_norm * 100.0,
                y=pair_df.loc[normal_mask, beta_asset].to_numpy(dtype=float) * 100.0,
                mode="markers",
                name="Normal Days (> q5%)",
                marker=dict(color=COLORS["cyan"], size=4.5, opacity=0.45),
            )
        )
        fig_scat.add_trace(
            go.Scattergl(
                x=x_stress * 100.0,
                y=pair_df.loc[stress_mask, beta_asset].to_numpy(dtype=float) * 100.0,
                mode="markers",
                name="Stress Days (≤ q5%)",
                marker=dict(color=COLORS["coral"], size=6, opacity=0.8),
            )
        )

        # OLS regression lines for Normal vs Stress regimes
        norm_line_x = np.linspace(float(np.min(x_norm)), float(np.max(x_norm)), 50)
        norm_line_y = regimes["normal"]["alpha"] + regimes["normal"]["beta"] * norm_line_x
        fig_scat.add_trace(
            go.Scatter(
                x=norm_line_x * 100.0,
                y=norm_line_y * 100.0,
                mode="lines",
                name=f"Normal OLS (β={regimes['normal']['beta']:.2f})",
                line=dict(color=COLORS["emerald"], width=2.2, dash="dash"),
            )
        )
        stress_line_x = np.linspace(float(np.min(x_stress)), float(np.max(x_stress)), 50)
        stress_line_y = regimes["stress"]["alpha"] + regimes["stress"]["beta"] * stress_line_x
        fig_scat.add_trace(
            go.Scatter(
                x=stress_line_x * 100.0,
                y=stress_line_y * 100.0,
                mode="lines",
                name=f"Stress OLS (β={regimes['stress']['beta']:.2f})",
                line=dict(color=COLORS["amber"], width=2.5),
            )
        )
        fig_scat.add_vline(
            x=stress_thresh * 100.0,
            line_color=COLORS["coral"],
            line_dash="dot",
            line_width=1.4,
            annotation_text=f"5% Stress Cutoff ({stress_thresh:.2%})",
            annotation_font=dict(color=COLORS["coral"], size=10),
        )
        _apply_quant_layout(
            fig_scat,
            title=f"{beta_asset} vs {BENCHMARK}: Normal vs Stress Regression",
            xaxis_title=f"{BENCHMARK} Daily Log Return (%)",
            yaxis_title=f"{beta_asset} Daily Log Return (%)",
            height=400,
        )
        st.plotly_chart(fig_scat, width="stretch", theme=None)

    with col_roll:
        fig_roll = go.Figure()
        fig_roll.add_trace(
            go.Scatter(
                x=rolling_df.index,
                y=rolling_df["rolling_beta"],
                mode="lines",
                name=f"{rolling_window}d Rolling Beta",
                line=dict(color=COLORS["cyan"], width=2.0),
            )
        )
        fig_roll.add_hline(
            y=float(regimes["full"]["beta"]),
            line_color=COLORS["amber"],
            line_dash="dash",
            line_width=1.5,
            annotation_text=f"Full-Sample β = {regimes['full']['beta']:.2f}",
            annotation_font=dict(color=COLORS["amber"], size=11),
        )
        for cname, (c_start, c_end) in NAMED_CRISIS_WINDOWS.items():
            if cname in regime_info["crisis_windows"]:
                fig_roll.add_vrect(
                    x0=c_start,
                    x1=c_end,
                    fillcolor="rgba(200, 90, 83, 0.14)",
                    line_width=0,
                    annotation_text=CRISIS_DISPLAY_NAMES.get(cname, cname),
                    annotation_position="top left",
                    annotation_font=dict(color=COLORS["coral"], size=10),
                )
        _apply_quant_layout(
            fig_roll,
            title=f"{beta_asset} {rolling_window}-Day Rolling Beta vs {BENCHMARK}",
            xaxis_title="Date",
            yaxis_title="Rolling OLS Beta",
            height=400,
            hovermode="x unified",
        )
        st.plotly_chart(fig_roll, width="stretch", theme=None)

    regime_rows = []
    for key, label in [
        ("full", "Full Sample"),
        ("normal", "Normal Regime (> q5%)"),
        ("stress", "Stress Tail (≤ q5%)"),
        ("covid_2020", "COVID-19 Crash (2020)"),
        ("bear_2022", "2022 Bear Market"),
    ]:
        if key in regimes:
            r_stat = regimes[key]
            regime_rows.append(
                {
                    "Regime": label,
                    "Observations": int(r_stat["n_obs"]),
                    "Beta (β)": f"{r_stat['beta']:.3f}",
                    "Correlation (ρ)": f"{r_stat['correlation']:.3f}",
                    "R²": f"{r_stat['r_squared']:.3f}",
                    "Daily Alpha": f"{r_stat['alpha']:.4%}",
                }
            )
    st.dataframe(pd.DataFrame(regime_rows), hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Tab 2: Fat Tails & Hill
# ---------------------------------------------------------------------------


def _render_tab_fat_tails(
    ticker: str,
    analytics: dict[str, Any],
    k_used: int,
) -> None:
    """Render Hill tail plot, Pareto VaR extrapolation, tail log-density, QQ, and Lognormal wedge."""
    log_ret: pd.Series = analytics["log_ret"]
    ret_arr = log_ret.to_numpy(dtype=float)
    hill_info = analytics["hill_info"]
    hill_grid: pd.DataFrame = hill_info["hill_grid"]
    optimal: dict[str, Any] = hill_info["optimal"]
    t_fit = analytics["t_fit"]
    qq_data = analytics["qq_data"]
    lognormal_info = analytics["lognormal_info"]

    selected_rows = hill_grid.loc[hill_grid["k"] == k_used]
    if not selected_rows.empty:
        sel_row = selected_rows.iloc[0]
        sel_alpha = float(sel_row["alpha_hat"])
    else:
        sel_alpha = float(hill_pareto_var(ret_arr, confidence=0.99, k=k_used)["alpha_star"])

    col_hill, col_extrap = st.columns([1.25, 1.0])

    # 1. Interactive Hill Plot
    with col_hill:
        fig_hill = go.Figure()
        fig_hill.add_vrect(
            x0=optimal["stability_k_min"],
            x1=optimal["stability_k_max"],
            fillcolor="rgba(91, 154, 120, 0.12)",
            line_width=0,
            annotation_text="Stability Zone (3%–10% losses)",
            annotation_position="top left",
            annotation_font=dict(color=COLORS["emerald"], size=10),
        )
        fig_hill.add_trace(
            go.Scatter(
                x=hill_grid["k"],
                y=hill_grid["ci_high"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig_hill.add_trace(
            go.Scatter(
                x=hill_grid["k"],
                y=hill_grid["ci_low"],
                mode="lines",
                line=dict(width=0),
                fill="tonexty",
                fillcolor="rgba(78, 128, 176, 0.18)",
                name="95% Asymptotic CI",
            )
        )
        fig_hill.add_trace(
            go.Scatter(
                x=hill_grid["k"],
                y=hill_grid["alpha_hat"],
                mode="lines",
                name="Hill Estimator α̂(k)",
                line=dict(color=COLORS["cyan"], width=2.2),
            )
        )
        fig_hill.add_trace(
            go.Scatter(
                x=[k_used],
                y=[sel_alpha],
                mode="markers",
                name=f"Selected k={k_used} (α̂={sel_alpha:.2f})",
                marker=dict(color=COLORS["coral"], size=11, symbol="star"),
            )
        )
        if k_used != optimal["k_star"]:
            fig_hill.add_trace(
                go.Scatter(
                    x=[optimal["k_star"]],
                    y=[optimal["alpha_star"]],
                    mode="markers",
                    name=f"Auto Optimal k*={optimal['k_star']} (α*={optimal['alpha_star']:.2f})",
                    marker=dict(color=COLORS["emerald"], size=9, symbol="diamond"),
                )
            )
        fig_hill.add_hline(
            y=2.0,
            line_color=COLORS["coral"],
            line_dash="dash",
            line_width=1.4,
            annotation_text="α = 2 (Infinite Variance)",
            annotation_font=dict(color=COLORS["coral"], size=10),
        )
        fig_hill.add_hline(
            y=4.0,
            line_color=COLORS["amber"],
            line_dash="dash",
            line_width=1.4,
            annotation_text="α = 4 (Infinite Kurtosis)",
            annotation_font=dict(color=COLORS["amber"], size=10),
        )
        _apply_quant_layout(
            fig_hill,
            title=f"{ticker} Hill Tail-Index Stability Plot",
            xaxis_title="Tail Order Statistics (k)",
            yaxis_title="Estimated Tail Index α̂(k)",
            height=420,
            hovermode="x unified",
        )
        st.plotly_chart(fig_hill, width="stretch", theme=None)

    # 2. VaR Extrapolation Bar Chart (99% & 99.5%)
    with col_extrap:
        h99 = hill_pareto_var(ret_arr, confidence=0.99, k=k_used)
        h995 = hill_pareto_var(ret_arr, confidence=0.995, k=k_used)
        t_99 = student_t_var(ret_arr, alpha=0.99, params=analytics["t_params"])
        t_995 = student_t_var(ret_arr, alpha=0.995, params=analytics["t_params"])

        labels = ["99.0% VaR", "99.5% VaR"]
        fig_bar = go.Figure()
        fig_bar.add_trace(
            go.Bar(
                name="Gaussian",
                x=labels,
                y=[h99["var_gaussian"] * 100.0, h995["var_gaussian"] * 100.0],
                marker_color=COLORS["amber"],
                text=[f"{h99['var_gaussian']:.2%}", f"{h995['var_gaussian']:.2%}"],
                textposition="outside",
            )
        )
        fig_bar.add_trace(
            go.Bar(
                name="Empirical",
                x=labels,
                y=[h99["var_empirical"] * 100.0, h995["var_empirical"] * 100.0],
                marker_color=COLORS["violet"],
                text=[f"{h99['var_empirical']:.2%}", f"{h995['var_empirical']:.2%}"],
                textposition="outside",
            )
        )
        fig_bar.add_trace(
            go.Bar(
                name="Student-t MLE",
                x=labels,
                y=[t_99 * 100.0, t_995 * 100.0],
                marker_color=COLORS["cyan"],
                text=[f"{t_99:.2%}", f"{t_995:.2%}"],
                textposition="outside",
            )
        )
        fig_bar.add_trace(
            go.Bar(
                name="Hill / Pareto",
                x=labels,
                y=[h99["var_hill"] * 100.0, h995["var_hill"] * 100.0],
                marker_color=COLORS["coral"],
                text=[f"{h99['var_hill']:.2%}", f"{h995['var_hill']:.2%}"],
                textposition="outside",
            )
        )
        fig_bar.update_layout(barmode="group")
        _apply_quant_layout(
            fig_bar,
            title=f"Extreme VaR Extrapolation (Gap @99.5%: {h995['hidden_risk_gap_pct']:+.1f}%)",
            xaxis_title="Confidence Level",
            yaxis_title="Daily Loss VaR (%)",
            height=420,
        )
        fig_bar.update_yaxes(range=[0, max(h995["var_hill"], h995["var_empirical"]) * 122.0])
        st.plotly_chart(fig_bar, width="stretch", theme=None)

    # 3. Log-Scale Density Tail Comparison + Interactive QQ-Plot
    col_logpdf, col_qq = st.columns(2)
    with col_logpdf:
        losses = -ret_arr
        pos_losses = losses[losses > 0.0]
        max_loss = float(np.max(pos_losses))
        bins = np.linspace(0.0, max_loss * 1.02, 42)
        hist_vals, bin_edges = np.histogram(pos_losses, bins=bins, density=True)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        valid_bins = hist_vals > 0.0

        loss_grid = np.linspace(float(bin_centers[0]), max_loss * 1.05, 300)
        # Convert return distribution to loss distribution L = -R
        mu_r = float(np.mean(ret_arr))
        sigma_r = float(np.std(ret_arr, ddof=1))
        gauss_loss_pdf = stats.norm.pdf(-loss_grid, loc=mu_r, scale=sigma_r)
        t_loss_pdf = stats.t.pdf(-loss_grid, df=t_fit["df"], loc=t_fit["loc"], scale=t_fit["scale"])

        fig_tail = go.Figure()
        fig_tail.add_trace(
            go.Scatter(
                x=bin_centers[valid_bins] * 100.0,
                y=hist_vals[valid_bins],
                mode="markers",
                name="Empirical Loss Density",
                marker=dict(color=COLORS["emerald"], size=7, symbol="circle"),
            )
        )
        fig_tail.add_trace(
            go.Scatter(
                x=loss_grid * 100.0,
                y=np.maximum(gauss_loss_pdf, 1e-12),
                mode="lines",
                name="Gaussian Tail Density",
                line=dict(color=COLORS["amber"], width=2.2, dash="dash"),
            )
        )
        fig_tail.add_trace(
            go.Scatter(
                x=loss_grid * 100.0,
                y=np.maximum(t_loss_pdf, 1e-12),
                mode="lines",
                name=f"Student-t Tail Density (ν={t_fit['df']:.2f})",
                line=dict(color=COLORS["cyan"], width=2.2),
            )
        )
        _apply_quant_layout(
            fig_tail,
            title="Left-Tail Log-Scale Density (Empirical vs Gaussian vs Student-t)",
            xaxis_title="Daily Loss Size (%)",
            yaxis_title="Probability Density (Log Scale)",
            height=410,
        )
        fig_tail.update_yaxes(type="log", range=[-3, np.log10(max(float(np.max(hist_vals)), 10.0)) + 0.5])
        st.plotly_chart(fig_tail, width="stretch", theme=None)

    with col_qq:
        emp_std = qq_data["empirical_std"]
        norm_std = qq_data["normal_theoretical_std"]
        t_std = qq_data["student_t_theoretical_std"]

        # Downsample interior points if series is very large while keeping all extreme tails
        n_pts = len(emp_std)
        if n_pts > 1200:
            tail_n = 150
            mid_idx = np.linspace(tail_n, n_pts - tail_n - 1, 600, dtype=int)
            idx_keep = np.unique(
                np.concatenate([np.arange(tail_n), mid_idx, np.arange(n_pts - tail_n, n_pts)])
            )
        else:
            idx_keep = np.arange(n_pts)

        qq_min = float(min(np.min(emp_std), np.min(norm_std)))
        qq_max = float(max(np.max(emp_std), np.max(norm_std)))

        fig_qq = go.Figure()
        fig_qq.add_trace(
            go.Scatter(
                x=[qq_min, qq_max],
                y=[qq_min, qq_max],
                mode="lines",
                name="45° Perfect Fit",
                line=dict(color=COLORS["muted"], width=1.5, dash="dash"),
            )
        )
        fig_qq.add_trace(
            go.Scattergl(
                x=norm_std[idx_keep],
                y=emp_std[idx_keep],
                mode="markers",
                name="Normal QQ",
                marker=dict(color=COLORS["amber"], size=4.5, opacity=0.72),
            )
        )
        fig_qq.add_trace(
            go.Scattergl(
                x=t_std[idx_keep],
                y=emp_std[idx_keep],
                mode="markers",
                name=f"Student-t QQ (ν={t_fit['df']:.2f})",
                marker=dict(color=COLORS["cyan"], size=4.5, opacity=0.8),
            )
        )
        _apply_quant_layout(
            fig_qq,
            title="Standardized QQ-Plot: Normal vs Student-t",
            xaxis_title="Theoretical Standardized Quantiles",
            yaxis_title="Empirical Standardized Returns",
            height=410,
        )
        st.plotly_chart(fig_qq, width="stretch", theme=None)

    # 4. Lognormal Annualized Mean vs Median Wedge
    st.markdown("#### Lognormal Compounding: Annualized Mean vs. Median Wedge (H = 252 Trading Days)")
    prices: pd.Series = analytics["prices"]
    p_vals = prices.to_numpy(dtype=float)
    gross_252 = p_vals[252:] / p_vals[:-252] if p_vals.size > 252 else np.array([], dtype=float)

    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    m_col1.metric("Theoretical Mean (252d)", f"{lognormal_info['theoretical_mean']:.3f}x")
    m_col2.metric("Theoretical Median (252d)", f"{lognormal_info['theoretical_median']:.3f}x")
    m_col3.metric(
        "Theoretical Mean/Median Wedge",
        f"{lognormal_info['theoretical_wedge_pct']:+.2f}%",
        delta=f"Vol drag σ²/2 = {lognormal_info['volatility_drag']:.3f}",
        delta_color="off",
    )
    emp_wedge = lognormal_info["empirical_rolling_wedge_pct"]
    m_col4.metric(
        "Empirical Rolling Wedge",
        f"{emp_wedge:+.2f}%" if np.isfinite(emp_wedge) else "N/A",
        delta=f"n = {lognormal_info['empirical_rolling_n']} windows",
        delta_color="off",
    )

    mu_h = float(lognormal_info["mu_horizon"])
    sigma_h = float(lognormal_info["sigma_horizon"])
    x_upper = max(
        float(lognormal_info["theoretical_mean"]) * 1.8,
        float(np.percentile(gross_252, 99)) if gross_252.size > 0 else 2.5,
    )
    x_ln = np.linspace(0.05, x_upper, 400)
    y_ln = lognormal_pdf(x_ln, mu=mu_h, sigma=sigma_h)

    hist_peak_ln = 0.0
    if gross_252.size > 0:
        ln_counts, _ = np.histogram(gross_252, bins=55, density=True)
        if ln_counts.size > 0:
            hist_peak_ln = float(np.max(ln_counts))
    y_max_ln = max(float(np.max(y_ln)), hist_peak_ln) * 1.08

    fig_ln = go.Figure()
    if gross_252.size > 0:
        fig_ln.add_trace(
            go.Histogram(
                x=gross_252,
                nbinsx=55,
                histnorm="probability density",
                name="Empirical Rolling 252d Gross Returns",
                marker=dict(
                    color="rgba(107, 122, 144, 0.45)",
                    line=dict(color="rgba(107, 122, 144, 0.72)", width=0.6),
                ),
            )
        )
    fig_ln.add_trace(
        go.Scatter(
            x=x_ln,
            y=y_ln,
            mode="lines",
            name="Theoretical Lognormal PDF",
            line=dict(color=COLORS["cyan"], width=2.2),
        )
    )
    mean_v = float(lognormal_info["theoretical_mean"])
    med_v = float(lognormal_info["theoretical_median"])
    mode_v = float(lognormal_info["theoretical_mode"])
    for val, lbl, clr, dsh in [
        (mean_v, f"Mean: {mean_v:.3f}x", COLORS["amber"], "solid"),
        (med_v, f"Median: {med_v:.3f}x", COLORS["emerald"], "dash"),
        (mode_v, f"Mode: {mode_v:.3f}x", COLORS["violet"], "dot"),
    ]:
        fig_ln.add_trace(
            go.Scatter(
                x=[val, val],
                y=[0.0, y_max_ln],
                mode="lines",
                name=lbl,
                line=dict(color=clr, width=2.0, dash=dsh),
                hovertemplate=f"{lbl}<extra></extra>",
            )
        )

    _apply_quant_layout(
        fig_ln,
        title=f"{ticker} 252-Day Gross Return Distribution (Volatility Drag & Skewness Wedge)",
        xaxis_title="252-Trading-Day Gross Return (P<sub>t+252</sub> / P<sub>t</sub>)",
        yaxis_title="Density",
        height=390,
    )
    st.plotly_chart(fig_ln, width="stretch", theme=None)


# ---------------------------------------------------------------------------
# Tab 3: Diagnostics & Bounds
# ---------------------------------------------------------------------------


def _render_tab_diagnostics(ticker: str, analytics: dict[str, Any]) -> None:
    """Render Jarque-Bera normality tests, Ljung-Box ACF diagnostics, and Markov/Chebyshev bounds."""
    jb_info = analytics["jb_info"]
    vol_cluster = analytics["vol_cluster"]
    markov_df: pd.DataFrame = analytics["markov_df"]
    chebyshev_df: pd.DataFrame = analytics["chebyshev_df"]

    # 1. Jarque-Bera Normality Summary Cards & Stats Table
    st.markdown("#### Jarque-Bera Normality Test")
    jb1, jb2, jb3, jb4, jb5 = st.columns(5)
    jb1.metric("Observations", f"{jb_info['n_obs']:,}")
    jb2.metric("Skewness", f"{jb_info['skewness']:.3f}")
    jb3.metric(
        "Excess Kurtosis",
        f"{jb_info['excess_kurtosis']:.2f}",
        delta="Gaussian = 0.00",
        delta_color="off",
    )
    jb4.metric("JB Statistic", f"{jb_info['jb_stat']:,.1f}")
    jb5.metric(
        "p-value",
        _format_p_value(float(jb_info["p_value"])),
        delta="Reject Normality" if jb_info["reject_normality_5pct"] else "Cannot Reject",
        delta_color="off",
    )

    jb_table = pd.DataFrame(
        [
            {
                "Metric": "Sample Mean (Daily)",
                "Value": f"{jb_info['mean']:.5f} ({jb_info['mean']*100:.3f}%)",
                "Gaussian Benchmark": "—",
            },
            {
                "Metric": "Sample Std Dev (Daily)",
                "Value": f"{jb_info['std']:.5f} ({jb_info['std']*100:.3f}%)",
                "Gaussian Benchmark": "—",
            },
            {
                "Metric": "Skewness",
                "Value": f"{jb_info['skewness']:.4f}",
                "Gaussian Benchmark": "0.0000",
            },
            {
                "Metric": "Total Kurtosis / Excess Kurtosis",
                "Value": f"{jb_info['kurtosis']:.2f} / {jb_info['excess_kurtosis']:.2f}",
                "Gaussian Benchmark": "3.00 / 0.00",
            },
            {
                "Metric": "Jarque-Bera χ²(2) Stat & p-value",
                "Value": f"{jb_info['jb_stat']:,.2f} (p = {_format_p_value(float(jb_info['p_value']))})",
                "Gaussian Benchmark": "p ≥ 0.05",
            },
        ]
    )
    st.dataframe(jb_table, hide_index=True, width="stretch")

    # 2. Ljung-Box ACF Bar Charts (Raw Returns vs Squared Returns)
    st.markdown("#### Ljung-Box Serial Dependence & Volatility Clustering")
    hl = vol_cluster["headline"]
    lb1, lb2, lb3, lb4 = st.columns(4)
    lb1.metric(
        "Raw Returns Q(10)",
        f"{hl['lag_10_returns_q']:.2f}",
        delta=f"p = {_format_p_value(hl['lag_10_returns_p'])}",
        delta_color="off",
    )
    lb2.metric(
        "Raw Returns Q(20)",
        f"{hl['lag_20_returns_q']:.2f}",
        delta=f"p = {_format_p_value(hl['lag_20_returns_p'])}",
        delta_color="off",
    )
    lb3.metric(
        "Squared Returns r² Q(10)",
        f"{hl['lag_10_squared_q']:,.1f}",
        delta=f"p = {_format_p_value(hl['lag_10_squared_p'])}",
        delta_color="off",
    )
    lb4.metric(
        "Squared Returns r² Q(20)",
        f"{hl['lag_20_squared_q']:,.1f}",
        delta="Volatility Clustering" if hl["volatility_clustering_detected"] else "No Clustering",
        delta_color="off",
    )

    ret_tbl: pd.DataFrame = vol_cluster["returns_table"]
    sq_tbl: pd.DataFrame = vol_cluster["squared_returns_table"]
    conf_band = float(vol_cluster["conf_bound_95"])

    col_acf1, col_acf2 = st.columns(2)
    with col_acf1:
        fig_acf_r = go.Figure()
        fig_acf_r.add_trace(
            go.Bar(
                x=ret_tbl["lag"],
                y=ret_tbl["acf"],
                name="ACF(r<sub>t</sub>)",
                marker_color=COLORS["cyan"],
            )
        )
        fig_acf_r.add_hline(y=conf_band, line_color=COLORS["amber"], line_dash="dash", line_width=1.4)
        fig_acf_r.add_hline(
            y=-conf_band,
            line_color=COLORS["amber"],
            line_dash="dash",
            line_width=1.4,
            annotation_text=f"±1.96/√T = ±{conf_band:.4f}",
            annotation_font=dict(color=COLORS["amber"], size=10),
        )
        _apply_quant_layout(
            fig_acf_r,
            title=f"{ticker} Raw Returns ACF (r<sub>t</sub>)",
            xaxis_title="Lag (Trading Days)",
            yaxis_title="Autocorrelation",
            height=380,
        )
        st.plotly_chart(fig_acf_r, width="stretch", theme=None)

    with col_acf2:
        fig_acf_sq = go.Figure()
        fig_acf_sq.add_trace(
            go.Bar(
                x=sq_tbl["lag"],
                y=sq_tbl["acf"],
                name="ACF(r<sub>t</sub>²)",
                marker_color=COLORS["coral"],
            )
        )
        fig_acf_sq.add_hline(y=conf_band, line_color=COLORS["amber"], line_dash="dash", line_width=1.4)
        fig_acf_sq.add_hline(
            y=-conf_band,
            line_color=COLORS["amber"],
            line_dash="dash",
            line_width=1.4,
            annotation_text=f"±1.96/√T = ±{conf_band:.4f}",
            annotation_font=dict(color=COLORS["amber"], size=10),
        )
        _apply_quant_layout(
            fig_acf_sq,
            title=f"{ticker} Squared Returns ACF (r<sub>t</sub>² — ARCH Effect)",
            xaxis_title="Lag (Trading Days)",
            yaxis_title="Autocorrelation",
            height=380,
        )
        st.plotly_chart(fig_acf_sq, width="stretch", theme=None)

    # 3. Markov & Chebyshev Distribution-Free Tail Bounds
    st.markdown("#### Distribution-Free Tail Inequalities: Markov & Chebyshev Bounds")
    col_markov, col_cheb = st.columns(2)
    with col_markov:
        fig_mk = go.Figure()
        fig_mk.add_trace(
            go.Scatter(
                x=markov_df["threshold"] * 100.0,
                y=markov_df["markov_bound"] * 100.0,
                mode="lines+markers",
                name="Markov Upper Bound E[X]/a",
                line=dict(color=COLORS["amber"], width=2.0, dash="dash"),
                marker=dict(size=7),
            )
        )
        fig_mk.add_trace(
            go.Scatter(
                x=markov_df["threshold"] * 100.0,
                y=markov_df["empirical_prob"] * 100.0,
                mode="lines+markers",
                name="Empirical P(max(-r<sub>t</sub>, 0) ≥ a)",
                line=dict(color=COLORS["cyan"], width=2.2),
                marker=dict(size=7),
            )
        )
        _apply_quant_layout(
            fig_mk,
            title="Markov Inequality on Non-Negative Daily Losses",
            xaxis_title="Loss Threshold a (%)",
            yaxis_title="Exceedance Probability (%)",
            height=390,
            hovermode="x unified",
        )
        st.plotly_chart(fig_mk, width="stretch", theme=None)

    with col_cheb:
        fig_ch = go.Figure()
        fig_ch.add_trace(
            go.Scatter(
                x=chebyshev_df["k"],
                y=chebyshev_df["chebyshev_bound"],
                mode="lines+markers",
                name="Chebyshev Bound (1 / k²)",
                line=dict(color=COLORS["amber"], width=2.0, dash="dash"),
                marker=dict(size=7),
            )
        )
        fig_ch.add_trace(
            go.Scatter(
                x=chebyshev_df["k"],
                y=np.maximum(chebyshev_df["empirical_prob"], 1e-8),
                mode="lines+markers",
                name="Empirical P(|r<sub>t</sub> - r̄| ≥ kσ)",
                line=dict(color=COLORS["coral"], width=2.2),
                marker=dict(size=7),
            )
        )
        fig_ch.add_trace(
            go.Scatter(
                x=chebyshev_df["k"],
                y=chebyshev_df["gaussian_prob"],
                mode="lines+markers",
                name="Gaussian Prediction 2·Φ(-k)",
                line=dict(color=COLORS["cyan"], width=2.0, dash="dot"),
                marker=dict(size=7),
            )
        )
        _apply_quant_layout(
            fig_ch,
            title="Chebyshev 1/k² vs Empirical vs Gaussian Tail Probabilities",
            xaxis_title="Standard Deviation Multiplier (k)",
            yaxis_title="Two-Sided Exceedance Probability (Log Scale)",
            height=390,
            hovermode="x unified",
        )
        fig_ch.update_yaxes(type="log")
        st.plotly_chart(fig_ch, width="stretch", theme=None)

    with st.expander("View Exact Markov & Chebyshev Audit Tables"):
        t_c1, t_c2 = st.columns(2)
        with t_c1:
            mk_disp = pd.DataFrame(
                {
                    "Threshold": markov_df["threshold"].map(lambda v: f"{v:.2%}"),
                    "Markov Bound": markov_df["markov_bound"].map(lambda v: f"{v:.2%}"),
                    "Empirical Prob": markov_df["empirical_prob"].map(lambda v: f"{v:.2%}"),
                    "Tightness": markov_df["tightness_ratio"].map(lambda v: f"{v:.3f}"),
                    "Holds": markov_df["bound_holds"].map(lambda b: "PASS" if b else "FAIL"),
                }
            )
            st.dataframe(mk_disp, hide_index=True, width="stretch")
        with t_c2:
            ch_disp = pd.DataFrame(
                {
                    "k (σ)": chebyshev_df["k"].map(lambda v: f"{v:.0f}σ"),
                    "Chebyshev 1/k²": chebyshev_df["chebyshev_bound"].map(lambda v: f"{v:.4%}"),
                    "Empirical": chebyshev_df["empirical_prob"].map(lambda v: f"{v:.4%}"),
                    "Gaussian": chebyshev_df["gaussian_prob"].map(lambda v: f"{v:.5%}"),
                    "Emp / Gauss": chebyshev_df["empirical_vs_gaussian_ratio"].map(
                        lambda v: f"{v:,.1f}x" if np.isfinite(v) else "N/A"
                    ),
                    "Holds": chebyshev_df["bound_holds"].map(lambda b: "PASS" if b else "FAIL"),
                }
            )
            st.dataframe(ch_disp, hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Tab 4: Covariance & PSD
# ---------------------------------------------------------------------------


def _build_cauchy_schwarz_figure(
    corr_mat: pd.DataFrame,
    ref_asset: str,
) -> go.Figure:
    """Build an interactive Plotly unit-semicircle vector plot for ρ = cos(θ)."""
    fig = go.Figure()

    # Unit semicircle boundary (0° to 180°)
    arc_theta = np.linspace(0.0, np.pi, 180)
    fig.add_trace(
        go.Scatter(
            x=np.cos(arc_theta),
            y=np.sin(arc_theta),
            mode="lines",
            line=dict(color=COLORS["border"], width=1.6),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    # Baseline (-1 to +1) and orthogonal axis (θ = 90°, ρ = 0)
    fig.add_trace(
        go.Scatter(
            x=[-1.05, 1.05],
            y=[0.0, 0.0],
            mode="lines",
            line=dict(color=COLORS["border"], width=1.2),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0.0, 0.0],
            y=[0.0, 1.05],
            mode="lines",
            line=dict(color=COLORS["border"], width=1.2, dash="dot"),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    # Reference benchmark vector along θ = 0° (ρ = +1)
    fig.add_trace(
        go.Scatter(
            x=[0.0, 1.0],
            y=[0.0, 0.0],
            mode="lines+markers",
            name=f"{ref_asset} (ref, θ=0.0°)",
            line=dict(color=COLORS["text"], width=2.4),
            marker=dict(size=[4, 8], color=COLORS["text"]),
            hovertemplate=f"{ref_asset} (Reference)<br>ρ = +1.000 | θ = 0.0°<extra></extra>",
        )
    )

    vector_palette = [
        COLORS["cyan"],
        COLORS["amber"],
        COLORS["coral"],
        COLORS["emerald"],
        COLORS["violet"],
    ]
    other_assets = [a for a in corr_mat.columns if a != ref_asset]
    entries = []
    for idx, asset in enumerate(other_assets):
        rho = float(np.clip(corr_mat.loc[ref_asset, asset], -1.0, 1.0))
        theta_rad = float(np.arccos(rho))
        theta_deg = float(np.degrees(theta_rad))
        entries.append((theta_deg, asset, rho, theta_rad, vector_palette[idx % len(vector_palette)]))
    entries.sort(key=lambda item: item[0])

    # Stagger radial label distance slightly when adjacent vectors are close in angle
    prev_deg: float | None = None
    stagger_idx = 0
    for theta_deg, asset, rho, theta_rad, color in entries:
        x_tip = float(np.cos(theta_rad))
        y_tip = float(np.sin(theta_rad))

        if prev_deg is not None and abs(theta_deg - prev_deg) < 16.0:
            stagger_idx = (stagger_idx + 1) % 2
        else:
            stagger_idx = 0
        prev_deg = theta_deg
        r_lbl = 1.15 if stagger_idx == 0 else 1.29

        # Dashed projection drop to correlation axis
        fig.add_trace(
            go.Scatter(
                x=[x_tip, x_tip],
                y=[0.0, y_tip],
                mode="lines",
                line=dict(color=color, width=1.1, dash="dot"),
                opacity=0.55,
                showlegend=False,
                hoverinfo="skip",
            )
        )
        # Main correlation vector
        fig.add_trace(
            go.Scatter(
                x=[0.0, x_tip],
                y=[0.0, y_tip],
                mode="lines+markers",
                name=f"{asset}: ρ={rho:+.2f} ({theta_deg:.1f}°)",
                line=dict(color=color, width=2.2),
                marker=dict(size=[4, 8], color=color),
                hovertemplate=(
                    f"<b>{asset} vs {ref_asset}</b><br>"
                    f"ρ = cos(θ) = {rho:+.3f}<br>"
                    f"θ = {theta_deg:.1f}°<extra></extra>"
                ),
            )
        )
        fig.add_annotation(
            x=r_lbl * x_tip,
            y=r_lbl * y_tip,
            text=f"{asset} ({rho:+.2f})",
            showarrow=False,
            font=dict(size=10, color=color),
        )

    fig.add_annotation(
        x=0.0,
        y=1.11,
        text="θ = 90° (ρ = 0)",
        showarrow=False,
        font=dict(size=10, color=COLORS["muted"]),
    )

    _apply_quant_layout(
        fig,
        title=f"Cauchy-Schwarz Correlation Geometry (ρ = cos θ) Relative to {ref_asset}",
        xaxis_title="Correlation Projection cos(θ) = ρ",
        yaxis_title="Orthogonal Component sin(θ)",
        height=400,
    )
    fig.update_xaxes(range=[-1.28, 1.38], zeroline=False)
    fig.update_yaxes(range=[-0.12, 1.38], scaleanchor="x", scaleratio=1, zeroline=False)
    return fig


def _render_tab_covariance_psd(default_ref: str = BENCHMARK) -> None:
    """Render Cauchy-Schwarz geometry, correlation heatmap, audit table, and live PSD repair."""
    aligned_returns = get_aligned_returns()
    assets = list(aligned_returns.columns)
    corr_mat = aligned_returns.corr()

    # 1. Interactive Cauchy-Schwarz Geometric Vector Semicircle (ρ = cos θ)
    st.markdown("#### Cauchy-Schwarz Correlation Geometry (`|Cov(X, Y)| ≤ σ_X σ_Y ⇔ ρ = cos θ ∈ [-1, 1]`)")
    ref_idx = assets.index(default_ref) if default_ref in assets else 0
    cs_ref = st.selectbox(
        "Reference Benchmark Vector (θ = 0°)",
        options=assets,
        index=ref_idx,
        key="cs_geometry_ref_asset",
    )
    fig_cs_geom = _build_cauchy_schwarz_figure(corr_mat, ref_asset=cs_ref)
    st.plotly_chart(fig_cs_geom, width="stretch", theme=None)

    col_heat, col_cs = st.columns([1.0, 1.15])

    # 1. Multi-asset Correlation Heatmap
    with col_heat:
        fig_heat = go.Figure(
            data=go.Heatmap(
                z=corr_mat.to_numpy(dtype=float),
                x=assets,
                y=assets,
                zmin=-1.0,
                zmax=1.0,
                colorscale=[
                    [0.0, COLORS["coral"]],
                    [0.5, COLORS["card"]],
                    [1.0, COLORS["cyan"]],
                ],
                text=np.round(corr_mat.to_numpy(dtype=float), 2),
                texttemplate="%{text:.2f}",
                textfont=dict(size=11, color=COLORS["text"]),
                hovertemplate="%{y} vs %{x}: ρ = %{z:.3f}<extra></extra>",
            )
        )
        _apply_quant_layout(
            fig_heat,
            title=f"Multi-Asset Aligned Correlation Matrix (N = {len(aligned_returns):,} shared days)",
            height=430,
        )
        fig_heat.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_heat, width="stretch", theme=None)

    # 2. Cauchy-Schwarz Pairwise Audit Table
    with col_cs:
        st.markdown("#### Pairwise Cauchy-Schwarz Audit (`|Cov(X,Y)| ≤ σ_X σ_Y`)")
        cs_df = cauchy_schwarz_audit(aligned_returns)
        cs_display = pd.DataFrame(
            {
                "Asset X": cs_df["asset_x"],
                "Asset Y": cs_df["asset_y"],
                "Daily Cov": cs_df["cov"].map(lambda v: f"{v:.6f}"),
                "Corr (ρ)": cs_df["corr"].map(lambda v: f"{v:.3f}"),
                "Angle (°)": cs_df["angle_deg"].map(lambda v: f"{v:.1f}°"),
                "|Cov| ≤ σ_X σ_Y": cs_df["cs_holds"].map(lambda b: "PASS" if b else "FAIL"),
            }
        )
        st.dataframe(cs_display, hide_index=True, height=365, width="stretch")

    # 3. Interactive PSD Shock & Repair Demonstration
    st.markdown("#### Non-PSD Correlation Shock & Matrix Repair (Spectral Clip vs. Higham 2002)")
    shock_mag = st.slider(
        "Correlation Triangle Shock Magnitude",
        min_value=0.15,
        max_value=0.55,
        value=0.35,
        step=0.05,
        key="psd_shock_slider",
        help="Simulates asynchronous pairwise correlation estimation causing an inconsistent triangle.",
    )

    psd_res = demonstrate_psd_violation_and_repair(
        aligned_returns,
        shock_magnitude=shock_mag,
        annualize=True,
    )

    tri = psd_res["perturbed_triangle"]
    st.caption(
        f"Perturbed triangle: **{tri[0]} — {tri[1]} — {tri[2]}** | "
        f"Effective shock applied: `{psd_res['applied_shock']:.2f}` | "
        f"Empirical corr min λ: `{psd_res['min_eigenvalue_corr']['empirical']:.4f}`"
    )

    p1, p2, p3, p4 = st.columns(4)
    p1.metric(
        "Broken Corr Min λ",
        f"{psd_res['min_eigenvalue_corr']['broken']:.4f}",
        delta="Non-PSD Violation (< 0)",
        delta_color="inverse",
    )
    p2.metric(
        "Aberrant Eigenportfolio Var",
        f"{psd_res['aberrant_portfolio_variance']:.5f}",
        delta="Negative Variance!",
        delta_color="inverse",
    )
    p3.metric(
        "Var After Spectral Clip",
        f"{psd_res['portfolio_variance_after_spectral']:.5f}",
        delta=f"Min Corr λ = {psd_res['min_eigenvalue_corr']['spectral']:.4f}",
        delta_color="off",
    )
    p4.metric(
        "Var After Higham (2002)",
        f"{psd_res['portfolio_variance_after_higham']:.5f}",
        delta=f"Min Corr λ = {psd_res['min_eigenvalue_corr']['higham']:.4f}",
        delta_color="off",
    )

    # 4. Eigenvalue Spectrum Comparison Chart
    eig_corr = psd_res["eigenvalues_corr"]
    eig_idx = [f"λ{i + 1}" for i in range(len(assets))]

    col_eig, col_frob = st.columns([1.22, 1.0])
    with col_eig:
        fig_eig = go.Figure()
        for key, label, color, dash in [
            ("empirical", "Original Empirical", COLORS["emerald"], "solid"),
            ("broken", "Broken (Non-PSD)", COLORS["coral"], "dash"),
            ("spectral", "Spectral Clipping", COLORS["amber"], "dot"),
            ("higham", "Higham (2002) Nearest Corr", COLORS["cyan"], "solid"),
        ]:
            fig_eig.add_trace(
                go.Scatter(
                    x=eig_idx,
                    y=eig_corr[key],
                    mode="lines+markers",
                    name=label,
                    line=dict(color=color, width=2.2, dash=dash),
                    marker=dict(size=8),
                )
            )
        fig_eig.add_hline(
            y=0.0,
            line_color=COLORS["coral"],
            line_dash="dot",
            line_width=1.4,
            annotation_text="PSD Boundary (λ = 0)",
            annotation_position="top left",
            annotation_font=dict(color=COLORS["coral"], size=10),
        )
        _apply_quant_layout(
            fig_eig,
            title="Correlation Matrix Eigenvalue Spectrum (Original vs Broken vs Repaired)",
            xaxis_title="Eigenvalue Rank",
            yaxis_title="Eigenvalue (λ)",
            height=400,
            hovermode="x unified",
        )
        st.plotly_chart(fig_eig, width="stretch", theme=None)

    with col_frob:
        st.markdown("##### Perturbed Pairwise Correlations & Repair Distance")
        pair_rows = []
        for pair_key, vals in psd_res["perturbed_pairs"].items():
            a_name, b_name = pair_key.split("__")
            pair_rows.append(
                {
                    "Pair": f"{a_name} / {b_name}",
                    "Empirical ρ": f"{vals['before']:.3f}",
                    "Broken ρ": f"{vals['after']:.3f}",
                }
            )
        st.dataframe(pd.DataFrame(pair_rows), hide_index=True, width="stretch")

        frob_corr = psd_res["frobenius_corr"]
        frob_cov = psd_res["frobenius_cov"]
        frob_df = pd.DataFrame(
            [
                {
                    "Method": "Spectral Clip (Cov)",
                    "||ΔCorr||_F": f"{frob_corr['broken_to_spectral']:.4f}",
                    "||ΔCov||_F": f"{frob_cov['broken_to_spectral']:.4f}",
                    "Unit Diag": "Rescaled",
                },
                {
                    "Method": "Spectral Clip (Corr)",
                    "||ΔCorr||_F": f"{frob_corr['broken_to_spectral_raw']:.4f}",
                    "||ΔCov||_F": f"{frob_cov['broken_to_spectral_corr_raw']:.4f}",
                    "Unit Diag": "Approx",
                },
                {
                    "Method": "Higham (2002)",
                    "||ΔCorr||_F": f"{frob_corr['broken_to_higham']:.4f}",
                    "||ΔCov||_F": f"{frob_cov['broken_to_higham']:.4f}",
                    "Unit Diag": "Exact",
                },
            ]
        )
        st.dataframe(frob_df, hide_index=True, width="stretch")


# ---------------------------------------------------------------------------
# Main Application Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="Tail Risk Engine",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()

    # Sidebar Controls
    with st.sidebar:
        st.markdown("## Tail Risk Engine")
        st.caption("Parametric, Extreme-Value & Matrix Diagnostics")

        if st.button("Refresh Market Data", width="stretch"):
            ok, msg = _refresh_market_data()
            st.session_state["refresh_notice"] = (ok, msg)

        if "refresh_notice" in st.session_state:
            ok, msg = st.session_state["refresh_notice"]
            if ok:
                st.success(msg)
            else:
                st.warning(msg)

        st.divider()

        ticker = st.selectbox(
            "Select Asset",
            options=TICKERS,
            index=0,
            format_func=lambda t: TICKER_LABELS.get(t, t),
            key="selected_ticker",
        )

        alpha = float(
            st.slider(
                "Confidence Level (α)",
                min_value=0.900,
                max_value=0.995,
                value=0.990,
                step=0.005,
                format="%.3f",
                key="confidence_alpha",
            )
        )

        # Load analytics for selected ticker to bound Hill k slider dynamically
        analytics = get_asset_analytics(ticker)
        hill_grid: pd.DataFrame = analytics["hill_info"]["hill_grid"]
        optimal_k = int(analytics["hill_info"]["optimal"]["k_star"])
        k_min_bound = int(hill_grid["k"].min())
        k_max_bound = int(hill_grid["k"].max())

        use_auto_k = st.checkbox(
            "Use automatic optimal k*",
            value=True,
            key="use_auto_k",
        )
        slider_k = int(
            st.slider(
                "Hill Tail Order Statistics (k)",
                min_value=k_min_bound,
                max_value=k_max_bound,
                value=min(max(optimal_k, k_min_bound), k_max_bound),
                step=1,
                disabled=use_auto_k,
                key=f"hill_k_slider_{ticker}",
                help=f"Valid Hill grid range for {ticker}: [{k_min_bound}, {k_max_bound}]. Auto k* = {optimal_k}.",
            )
        )
        k_used = optimal_k if use_auto_k else slider_k

        rolling_window = int(
            st.slider(
                "Rolling Beta Window (Trading Days)",
                min_value=20,
                max_value=252,
                value=60,
                step=5,
                key="rolling_beta_window",
            )
        )

        st.divider()
        prices = analytics["prices"]
        st.caption(
            f"**{ticker}** sample: `{len(prices):,}` prices  \n"
            f"Range: `{prices.index.min().date()}` → `{prices.index.max().date()}`"
        )

    # Top Header
    st.markdown(
        f"<h1 style='margin-bottom:0.2rem;'>Tail Risk & Extreme-Value Engine "
        f"<span style='color:{COLORS['cyan']};'>{ticker}</span></h1>",
        unsafe_allow_html=True,
    )
    st.caption(
        f"Quantitative tail diagnostics comparing Gaussian assumptions against Empirical, "
        f"Student-t MLE, and Hill-Pareto EVT scaling (α = {alpha:.1%}, k = {k_used})."
    )

    # Top KPI Strip (6 metrics)
    log_ret = analytics["log_ret"]
    ret_arr = log_ret.to_numpy(dtype=float)
    t_fit = analytics["t_fit"]
    t_params = analytics["t_params"]
    max_dd = analytics["max_dd"]

    var_gauss = gaussian_var(ret_arr, alpha=alpha)
    var_emp = historical_var(ret_arr, alpha=alpha)
    hill_kpi = hill_pareto_var(ret_arr, confidence=alpha, k=k_used)
    var_hill = float(hill_kpi["var_hill"])
    gap_pct = float(hill_kpi["hidden_risk_gap_pct"])
    gap_abs = float(hill_kpi["hidden_risk_gap_abs"])

    es_emp = historical_es(ret_arr, alpha=alpha)
    es_t = student_t_es(ret_arr, alpha=alpha, params=t_params)

    # Hill row lookup for CI
    hill_row = hill_grid.loc[hill_grid["k"] == k_used]
    if not hill_row.empty:
        r0 = hill_row.iloc[0]
        alpha_hat = float(r0["alpha_hat"])
        ci_low = float(r0["ci_low"])
        ci_high = float(r0["ci_high"])
        se_alpha = float(r0["se_alpha"])
        tail_frac = float(r0["tail_fraction"])
    else:
        alpha_hat = float(hill_kpi["alpha_star"])
        se_alpha = alpha_hat / np.sqrt(float(k_used))
        ci_low = max(0.0, alpha_hat - 1.96 * se_alpha)
        ci_high = alpha_hat + 1.96 * se_alpha
        tail_frac = float(k_used) / float(len(ret_arr))

    # Beta KPI vs ^GSPC
    if ticker == BENCHMARK:
        nvda_pair = get_pair_returns("NVDA", BENCHMARK)
        nvda_reg = compute_beta_regime_breakdown(nvda_pair["NVDA"], nvda_pair[BENCHMARK])
        beta_val_str = "1.00"
        beta_delta_str = "Self-Benchmark"
        beta_sub = f"Ref NVDA stress shift: {nvda_reg['beta_shift_stress_minus_normal']:+.2f}"
    else:
        pair_df = get_pair_returns(ticker, BENCHMARK)
        reg = compute_beta_regime_breakdown(pair_df[ticker], pair_df[BENCHMARK])
        full_b = float(reg["regimes"]["full"]["beta"])
        shift_b = float(reg["beta_shift_stress_minus_normal"])
        norm_b = float(reg["regimes"]["normal"]["beta"])
        stress_b = float(reg["regimes"]["stress"]["beta"])
        beta_val_str = f"{full_b:.2f}"
        beta_delta_str = f"{shift_b:+.2f} stress shift"
        beta_sub = f"Normal: {norm_b:.2f} | Stress: {stress_b:.2f}"

    k1, k2, k3, k4, k5, k6 = st.columns(6)

    with k1:
        st.metric(
            f"Hill VaR ({alpha:.1%})",
            f"{var_hill:.2%}",
            delta=f"{gap_pct:+.1f}% vs Gauss",
            delta_color="inverse",
        )
        st.markdown(
            f"<div class='kpi-sub'>Gauss: {var_gauss:.2%} | Emp: {var_emp:.2%}</div>",
            unsafe_allow_html=True,
        )

    with k2:
        st.metric(
            f"Empirical ES ({alpha:.1%})",
            f"{es_emp:.2%}",
            delta=f"Student-t: {es_t:.2%}",
            delta_color="off",
        )
        es_ratio = es_emp / var_emp if var_emp > 0 else np.nan
        st.markdown(
            f"<div class='kpi-sub'>ES / Emp VaR: {es_ratio:.2f}x</div>",
            unsafe_allow_html=True,
        )

    with k3:
        rec_delta = (
            f"Recovered ({max_dd['recovery_trading_days']}d)"
            if max_dd["recovered"]
            else "Unrecovered"
        )
        st.metric(
            "Max Drawdown",
            f"-{max_dd['max_drawdown']:.2%}",
            delta=rec_delta,
            delta_color="normal" if max_dd["recovered"] else "inverse",
        )
        st.markdown(
            f"<div class='kpi-sub'>{max_dd['peak_date']} → {max_dd['trough_date']}</div>",
            unsafe_allow_html=True,
        )

    with k4:
        st.metric(
            f"Beta vs {BENCHMARK}",
            beta_val_str,
            delta=beta_delta_str,
            delta_color="off",
        )
        st.markdown(f"<div class='kpi-sub'>{beta_sub}</div>", unsafe_allow_html=True)

    with k5:
        st.metric(
            "Hill Tail Index (alpha)",
            f"{alpha_hat:.2f}",
            delta=f"CI [{ci_low:.2f}, {ci_high:.2f}]",
            delta_color="off",
        )
        st.markdown(
            f"<div class='kpi-sub'>k = {k_used} ({tail_frac:.1%} tail) | SE = {se_alpha:.2f}</div>",
            unsafe_allow_html=True,
        )

    with k6:
        df_val = float(t_fit["df"])
        if t_fit["infinite_variance"]:
            badge_html = "<span class='badge-danger'>Infinite Variance & Kurtosis (ν ≤ 2)</span>"
            nu_delta = "nu <= 2: inf var"
        elif t_fit["infinite_kurtosis"]:
            badge_html = "<span class='badge-warn'>Infinite Kurtosis (2 < ν ≤ 4)</span>"
            nu_delta = "nu <= 4: inf kurt"
        else:
            badge_html = "<span class='badge-ok'>Finite 4th Moment (ν > 4)</span>"
            nu_delta = "nu > 4: fin kurt"
        st.metric(
            "Student-t df (nu)",
            f"{df_val:.2f}",
            delta=nu_delta,
            delta_color="off",
        )
        st.markdown(
            f"<div class='kpi-sub'>{badge_html}</div>",
            unsafe_allow_html=True,
        )

    # Four Interactive Tabs
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Risk & Drawdown",
            "Fat Tails & Hill",
            "Diagnostics & Bounds",
            "Covariance & PSD",
        ]
    )

    with tab1:
        _render_tab_risk_drawdown(
            ticker=ticker,
            analytics=analytics,
            alpha=alpha,
            k_used=k_used,
            rolling_window=rolling_window,
        )

    with tab2:
        _render_tab_fat_tails(
            ticker=ticker,
            analytics=analytics,
            k_used=k_used,
        )

    with tab3:
        _render_tab_diagnostics(
            ticker=ticker,
            analytics=analytics,
        )

    with tab4:
        _render_tab_covariance_psd(default_ref=ticker)


if __name__ == "__main__":
    main()
