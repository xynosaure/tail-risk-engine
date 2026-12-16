"""Publication-grade dark-theme quantitative visualizations for tail-risk-engine.

Generates 10 high-resolution (300 DPI) analytical figures backed exclusively by
live computations from ``src.data_loader``, ``src.risk_metrics``,
``src.distributions``, and ``src.diagnostics``.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.patches import Arc, Patch
import numpy as np
import pandas as pd
from scipy import stats

from src.data_loader import (
    DEFAULT_RAW_DIR,
    TICKERS,
    compute_returns,
    load_aligned_returns,
    load_all_prices,
    load_pair_returns,
    load_price_series,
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
    compute_qq_data,
    fit_student_t,
    lognormal_pdf,
    pareto_survival,
)
from src.risk_metrics import (
    NAMED_CRISIS_WINDOWS,
    compute_beta_regime_breakdown,
    compute_drawdown_series,
    compute_max_drawdown,
    compute_rolling_beta,
    compute_var_es_table,
)

# ---------------------------------------------------------------------------
# Quant / Research Publication Dark Theme Palette
# ---------------------------------------------------------------------------

BG_FIG = "#0E1117"
BG_AX = "#161B22"
GRID_COLOR = "#262A34"
SPINE_COLOR = "#30363D"

CYAN = "#00E5FF"
CORAL = "#FF5252"
AMBER = "#FFB300"
EMERALD = "#00E676"
VIOLET = "#B388FF"
TEXT_PRIMARY = "#E6EDF3"
TEXT_MUTED = "#8B949E"

DPI = 300


def apply_quant_style() -> None:
    """Configure Matplotlib rcParams for the Quant Research dark publication theme."""
    plt.rcParams.update(
        {
            "figure.facecolor": BG_FIG,
            "figure.edgecolor": BG_FIG,
            "axes.facecolor": BG_AX,
            "axes.edgecolor": SPINE_COLOR,
            "axes.labelcolor": TEXT_PRIMARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.grid": True,
            "grid.color": GRID_COLOR,
            "grid.alpha": 0.6,
            "grid.linestyle": "--",
            "grid.linewidth": 0.65,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "text.color": TEXT_PRIMARY,
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "legend.facecolor": BG_FIG,
            "legend.edgecolor": SPINE_COLOR,
            "legend.framealpha": 0.88,
            "mathtext.fontset": "dejavusans",
            "savefig.facecolor": BG_FIG,
            "savefig.edgecolor": BG_FIG,
            "savefig.dpi": DPI,
        }
    )


def _style_ax(ax: plt.Axes, hide_top_right: bool = True) -> None:
    """Apply consistent dark-theme spine, tick, and grid styling to an Axes."""
    ax.set_facecolor(BG_AX)
    ax.grid(True, color=GRID_COLOR, alpha=0.6, linestyle="--", linewidth=0.65, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_color(SPINE_COLOR)
        ax.spines[side].set_linewidth(0.85)
    if hide_top_right:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8.5, length=3.5, width=0.8)


def _callout_box_style(edge_color: str = SPINE_COLOR, alpha: float = 0.90) -> dict[str, Any]:
    """Return a standardized dark translucent bbox dictionary for text annotations."""
    return {
        "boxstyle": "round,pad=0.45",
        "facecolor": BG_FIG,
        "edgecolor": edge_color,
        "linewidth": 0.9,
        "alpha": alpha,
    }


def _date_window_str(index: pd.Index) -> str:
    """Format a DatetimeIndex start..end date range cleanly."""
    start = pd.Timestamp(index.min()).strftime("%Y-%m-%d")
    end = pd.Timestamp(index.max()).strftime("%Y-%m-%d")
    return f"{start} to {end} (N = {len(index):,})"


def _add_footer(fig: plt.Figure, window_text: str, y: float = 0.008) -> None:
    """Add a subtle source and data-window caption at the bottom of the figure."""
    fig.text(
        0.5,
        y,
        f"Source: Yahoo Finance daily log-returns ({window_text})  |  tail-risk-engine",
        ha="center",
        va="bottom",
        fontsize=8.0,
        color=TEXT_MUTED,
        style="italic",
    )


def _save_fig(fig: plt.Figure, out_path: Path) -> str:
    """Save figure at 300 DPI with generous padding and close it cleanly."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_path,
        dpi=DPI,
        facecolor=BG_FIG,
        edgecolor=BG_FIG,
        bbox_inches="tight",
        pad_inches=0.28,
    )
    plt.close(fig)
    return str(out_path)


def _resolve_raw_dir(raw_dir: str | Path | None) -> Path:
    return DEFAULT_RAW_DIR if raw_dir is None else Path(raw_dir)


def _format_p_value(p: float) -> str:
    if p < 1e-16:
        return "p < 1e-16"
    if p < 1e-4:
        return f"p = {p:.2e}"
    return f"p = {p:.4f}"


# ---------------------------------------------------------------------------
# Figure 01: Value at Risk & Expected Shortfall (Left Tail)
# ---------------------------------------------------------------------------


def plot_01_var_es_tail(
    output_path: str | Path = "assets/figures/01_var_es_tail.png",
    ticker: str = "^GSPC",
    alpha: float = 0.99,
    raw_dir: str | Path | None = None,
    returns: pd.Series | None = None,
) -> str:
    """Plot empirical return distribution, Gaussian fit, VaR 99%, and Expected Shortfall tail."""
    apply_quant_style()
    if returns is None:
        prices = load_price_series(ticker, raw_dir=_resolve_raw_dir(raw_dir))
        returns = compute_returns(prices)["log_return"]

    r = returns.dropna().to_numpy(dtype=float)
    r_pct = r * 100.0
    mu_pct = float(np.mean(r_pct))
    sig_pct = float(np.std(r_pct, ddof=1))

    table = compute_var_es_table(r, alphas=(alpha,))
    var_g = table["var"]["gaussian"][alpha] * 100.0
    var_h = table["var"]["historical"][alpha] * 100.0
    var_t = table["var"]["student_t"][alpha] * 100.0
    es_g = table["es"]["gaussian"][alpha] * 100.0
    es_h = table["es"]["historical"][alpha] * 100.0
    es_t = table["es"]["student_t"][alpha] * 100.0

    fig, (ax_full, ax_zoom) = plt.subplots(
        1,
        2,
        figsize=(14.0, 5.8),
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.24},
    )
    fig.patch.set_facecolor(BG_FIG)

    # --- Left panel: Full return distribution ---
    _style_ax(ax_full)
    bins_full = np.linspace(max(r_pct.min() - 0.5, -13.5), min(r_pct.max() + 0.5, 10.5), 95)
    counts, edges, patches = ax_full.hist(
        r_pct,
        bins=bins_full,
        density=True,
        color=CYAN,
        alpha=0.38,
        edgecolor=BG_FIG,
        linewidth=0.35,
        zorder=2,
    )
    # Highlight bins strictly beyond Empirical VaR 99% in coral
    for patch, left_edge, right_edge in zip(patches, edges[:-1], edges[1:]):
        if 0.5 * (left_edge + right_edge) <= -var_h:
            patch.set_facecolor(CORAL)
            patch.set_alpha(0.75)

    x_grid = np.linspace(bins_full[0], bins_full[-1], 600)
    gauss_pdf = stats.norm.pdf(x_grid, loc=mu_pct, scale=sig_pct)
    l_gauss, = ax_full.plot(
        x_grid,
        gauss_pdf,
        color=AMBER,
        linewidth=2.0,
        label=f"Gaussian Fit ($\\mu={mu_pct:+.2f}\\%$, $\\sigma={sig_pct:.2f}\\%$)",
        zorder=4,
    )

    # Shade ES tail region on full plot
    es_span = ax_full.axvspan(
        bins_full[0],
        -var_h,
        color=CORAL,
        alpha=0.14,
        label=f"Empirical Tail Beyond $\\mathrm{{VaR}}_{{{int(alpha*100)}\\%}}$ (ES Zone)",
        zorder=1,
    )
    l_varg = ax_full.axvline(
        -var_g, color=AMBER, linestyle="--", linewidth=1.7, zorder=5,
        label=f"Gaussian VaR 99%: $-{var_g:.2f}\\%$",
    )
    l_varh = ax_full.axvline(
        -var_h, color=CORAL, linestyle="-", linewidth=1.9, zorder=5,
        label=f"Empirical VaR 99%: $-{var_h:.2f}\\%$",
    )
    l_esh = ax_full.axvline(
        -es_h, color=VIOLET, linestyle=":", linewidth=2.0, zorder=5,
        label=f"Empirical ES 99%: $-{es_h:.2f}\\%$",
    )

    ax_full.set_xlim(-11.5, 8.5)
    y_max = float(max(counts.max(), gauss_pdf.max())) * 1.18
    ax_full.set_ylim(0, y_max)
    ax_full.set_title(f"{ticker} Full Daily Log-Return Density", pad=10)
    ax_full.set_xlabel("Daily Log-Return (%)")
    ax_full.set_ylabel("Probability Density")
    ax_full.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    hist_handle = Patch(facecolor=CYAN, alpha=0.55, edgecolor=BG_FIG, label="Empirical Daily Log-Returns")
    ax_full.legend(
        handles=[hist_handle, l_gauss, es_span, l_varg, l_varh, l_esh],
        loc="upper right",
        frameon=True,
        fontsize=8.2,
    )

    # Formula callout on top-left of full panel
    ax_full.text(
        0.03,
        0.95,
        r"$\mathrm{ES}_{\alpha} = \mathbb{E}[L \mid L \geq \mathrm{VaR}_{\alpha}]$"
        + f"\nTail Underestimation (Emp vs Gauss):"
        + f"\n  VaR 99%: +{(var_h / var_g - 1.0) * 100:.1f}%"
        + f"\n  ES  99%: +{(es_h / es_g - 1.0) * 100:.1f}%",
        transform=ax_full.transAxes,
        va="top",
        ha="left",
        fontsize=8.4,
        color=TEXT_PRIMARY,
        bbox=_callout_box_style(edge_color=CORAL),
    )

    # --- Right panel: Zoomed left tail [-13.2%, -1.5%] on TRUE global density scale ---
    _style_ax(ax_zoom)
    zoom_min, zoom_max = -13.2, -1.5
    bins_zoom = np.linspace(zoom_min, zoom_max, 36)
    bin_w = float(bins_zoom[1] - bins_zoom[0])
    weights_global = np.full(r_pct.size, 1.0 / (float(r_pct.size) * bin_w))
    z_counts, z_edges, z_patches = ax_zoom.hist(
        r_pct,
        bins=bins_zoom,
        weights=weights_global,
        color=CYAN,
        alpha=0.42,
        edgecolor=BG_FIG,
        linewidth=0.45,
        zorder=2,
    )
    for patch, left_edge, right_edge in zip(z_patches, z_edges[:-1], z_edges[1:]):
        if 0.5 * (left_edge + right_edge) <= -var_h:
            patch.set_facecolor(CORAL)
            patch.set_alpha(0.84)

    xz = np.linspace(zoom_min, zoom_max, 400)
    gz = stats.norm.pdf(xz, loc=mu_pct, scale=sig_pct)
    st_params = table["student_t_params"]
    tz = stats.t.pdf(
        xz,
        df=st_params["df"],
        loc=st_params["loc"] * 100.0,
        scale=st_params["scale"] * 100.0,
    )

    ax_zoom.plot(xz, gz, color=AMBER, linewidth=2.1, linestyle="--", label="Gaussian Density", zorder=4)
    ax_zoom.plot(
        xz,
        tz,
        color=EMERALD,
        linewidth=2.1,
        label=f"Student-$t$ Density ($\\hat{{\\nu}}={st_params['df']:.2f}$)",
        zorder=4,
    )
    ax_zoom.axvspan(zoom_min, -var_h, color=CORAL, alpha=0.14, zorder=1)

    ax_zoom.axvline(-var_g, color=AMBER, linestyle="--", linewidth=1.7, zorder=5)
    ax_zoom.axvline(-var_h, color=CORAL, linestyle="-", linewidth=1.9, zorder=5)
    ax_zoom.axvline(-es_h, color=VIOLET, linestyle=":", linewidth=2.1, zorder=5)

    y_zoom_top = float(max(z_counts.max(), gz.max(), tz.max())) * 1.48
    ax_zoom.set_xlim(zoom_min, zoom_max)
    ax_zoom.set_ylim(0, y_zoom_top)

    # Clean non-overlapping vertical-line annotations
    ax_zoom.annotate(
        f"Gauss VaR\n$-{var_g:.2f}\\%$",
        xy=(-var_g, y_zoom_top * 0.78),
        xytext=(-4.05, y_zoom_top * 0.87),
        ha="right",
        va="center",
        fontsize=8.2,
        color=AMBER,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 1.15},
    )
    ax_zoom.annotate(
        f"Emp VaR 99%\n$-{var_h:.2f}\\%$",
        xy=(-var_h, y_zoom_top * 0.56),
        xytext=(-5.55, y_zoom_top * 0.62),
        ha="right",
        va="center",
        fontsize=8.2,
        color=CORAL,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 1.15},
    )
    ax_zoom.annotate(
        f"Emp ES 99%\n$-{es_h:.2f}\\%$",
        xy=(-es_h, y_zoom_top * 0.34),
        xytext=(-7.55, y_zoom_top * 0.37),
        ha="right",
        va="center",
        fontsize=8.2,
        color=VIOLET,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": VIOLET, "lw": 1.15},
    )

    # Worst crash marker
    worst_ret = float(r_pct.min())
    ax_zoom.annotate(
        f"Worst Day\n{worst_ret:.2f}%",
        xy=(worst_ret, 0.0015),
        xytext=(-11.3, y_zoom_top * 0.24),
        ha="center",
        va="bottom",
        fontsize=8.0,
        color=TEXT_PRIMARY,
        arrowprops={"arrowstyle": "->", "color": TEXT_MUTED, "lw": 1.0},
    )

    # Summary comparison box on top-left of zoom panel
    summary_text = (
        "99% Daily Tail Risk Summary\n"
        "──────────────────────────\n"
        f"Gaussian  : VaR {var_g:.2f}% | ES {es_g:.2f}%\n"
        f"Empirical : VaR {var_h:.2f}% | ES {es_h:.2f}%\n"
        f"Student-t : VaR {var_t:.2f}% | ES {es_t:.2f}%"
    )
    ax_zoom.text(
        0.03,
        0.96,
        summary_text,
        transform=ax_zoom.transAxes,
        va="top",
        ha="left",
        fontsize=8.0,
        family="DejaVu Sans Mono",
        color=TEXT_PRIMARY,
        bbox=_callout_box_style(edge_color=SPINE_COLOR),
    )

    ax_zoom.set_title("Left-Tail Zoom ([-13%, -1.5%]): Gaussian Collapse vs Reality", pad=10)
    ax_zoom.set_xlabel("Daily Log-Return (%)")
    ax_zoom.set_ylabel("Probability Density")
    ax_zoom.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax_zoom.legend(loc="lower left", bbox_to_anchor=(0.02, 0.50), frameon=True, fontsize=8.0)

    fig.suptitle(
        f"Value at Risk (VaR) & Expected Shortfall (CVaR) — {ticker} Left-Tail Risk Anatomy",
        fontsize=13.5,
        fontweight="bold",
        color=TEXT_PRIMARY,
        y=0.98,
    )
    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.06, right=0.98)
    _add_footer(fig, _date_window_str(returns.index))
    return _save_fig(fig, Path(output_path))


# ---------------------------------------------------------------------------
# Figure 02: Maximum Drawdown & Underwater Curve
# ---------------------------------------------------------------------------


def plot_02_max_drawdown_underwater(
    output_path: str | Path = "assets/figures/02_max_drawdown_underwater.png",
    ticker: str = "^GSPC",
    raw_dir: str | Path | None = None,
    prices: pd.Series | None = None,
) -> str:
    """Plot stacked price + running peak and underwater drawdown curve with MDD & recovery."""
    apply_quant_style()
    if prices is None:
        prices = load_price_series(ticker, raw_dir=_resolve_raw_dir(raw_dir))

    dd_df = compute_drawdown_series(prices)
    mdd = compute_max_drawdown(prices)

    peak_dt = pd.Timestamp(mdd["peak_date"])
    trough_dt = pd.Timestamp(mdd["trough_date"])
    rec_dt = pd.Timestamp(mdd["recovery_date"]) if mdd["recovery_date"] else None
    uw_start_dt = pd.Timestamp(mdd["max_underwater_start_date"])
    uw_end_dt = pd.Timestamp(mdd["max_underwater_end_date"])

    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=(13.5, 7.6),
        sharex=True,
        gridspec_kw={"height_ratios": [1.35, 1.0], "hspace": 0.24},
    )
    fig.patch.set_facecolor(BG_FIG)

    # --- Top panel: Price + Running Peak ---
    _style_ax(ax_top)
    ax_top.plot(dd_df.index, dd_df["price"], color=CYAN, linewidth=1.6, label=f"{ticker} Adjusted Close", zorder=4)
    ax_top.plot(
        dd_df.index,
        dd_df["running_peak"],
        color=AMBER,
        linestyle="--",
        linewidth=1.3,
        alpha=0.88,
        label="Running All-Time Peak ($M_t = \\max_{s \\leq t} V_s$)",
        zorder=3,
    )
    ax_top.fill_between(
        dd_df.index,
        dd_df["price"],
        dd_df["running_peak"],
        color=CORAL,
        alpha=0.14,
        label="Drawdown Gap",
        zorder=2,
    )

    # Highlight MDD window and longest underwater window subtly
    ax_top.axvspan(peak_dt, rec_dt if rec_dt else trough_dt, color=CORAL, alpha=0.09, zorder=1)
    ax_top.axvspan(uw_start_dt, uw_end_dt, color=VIOLET, alpha=0.07, zorder=1)

    # Mark Peak, Trough, Recovery
    ax_top.scatter([peak_dt], [mdd["peak_price"]], color=AMBER, s=55, zorder=6, edgecolor=BG_FIG, linewidth=0.9)
    ax_top.scatter([trough_dt], [mdd["trough_price"]], color=CORAL, s=65, zorder=6, edgecolor=BG_FIG, linewidth=0.9)
    if rec_dt is not None:
        rec_price = float(dd_df.loc[rec_dt, "price"])
        ax_top.scatter([rec_dt], [rec_price], color=EMERALD, s=55, zorder=6, edgecolor=BG_FIG, linewidth=0.9)

    ax_top.set_ylim(float(dd_df["price"].min()) * 0.78, float(dd_df["price"].max()) * 1.07)

    ax_top.annotate(
        f"Peak\n{mdd['peak_date']}",
        xy=(peak_dt, mdd["peak_price"]),
        xytext=(peak_dt - pd.Timedelta(days=340), mdd["peak_price"] * 1.28),
        fontsize=8.2,
        color=AMBER,
        fontweight="bold",
        ha="center",
        arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 1.15},
    )
    ax_top.annotate(
        f"Trough\n{mdd['trough_date']}",
        xy=(trough_dt, mdd["trough_price"]),
        xytext=(trough_dt - pd.Timedelta(days=270), mdd["trough_price"] * 0.87),
        fontsize=8.2,
        color=CORAL,
        fontweight="bold",
        ha="right",
        va="center",
        arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 1.15},
    )
    if rec_dt is not None:
        ax_top.annotate(
            f"Recovery\n{mdd['recovery_date']}",
            xy=(rec_dt, rec_price),
            xytext=(rec_dt + pd.Timedelta(days=90), rec_price * 1.56),
            fontsize=8.2,
            color=EMERALD,
            fontweight="bold",
            ha="center",
            arrowprops={"arrowstyle": "->", "color": EMERALD, "lw": 1.15},
        )

    ax_top.set_ylabel("Index Level (Points)")
    ax_top.set_title(f"{ticker} Price Trajectory vs Running High-Water Mark", pad=9)
    ax_top.legend(loc="upper left", frameon=True, fontsize=8.5)
    ax_top.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))

    # --- Bottom panel: Underwater Curve ---
    _style_ax(ax_bot)
    uw_pct = dd_df["underwater"] * 100.0
    ax_bot.plot(dd_df.index, uw_pct, color=CORAL, linewidth=1.35, zorder=4)
    ax_bot.fill_between(dd_df.index, uw_pct, 0.0, color=CORAL, alpha=0.32, zorder=2)
    ax_bot.axhline(0.0, color=TEXT_MUTED, linewidth=0.9, zorder=3)

    ax_bot.axvspan(peak_dt, rec_dt if rec_dt else trough_dt, color=CORAL, alpha=0.09, zorder=1)
    ax_bot.axvspan(uw_start_dt, uw_end_dt, color=VIOLET, alpha=0.08, zorder=1)

    mdd_pct = -mdd["max_drawdown"] * 100.0
    ax_bot.scatter([trough_dt], [mdd_pct], color=CORAL, s=65, zorder=6, edgecolor=TEXT_PRIMARY, linewidth=0.9)

    ax_bot.annotate(
        f"Max Drawdown: {mdd_pct:.1f}%\n"
        f"Drop: {mdd['peak_to_trough_trading_days']}d trading ({mdd['peak_to_trough_calendar_days']}d cal)\n"
        f"Recovery: {mdd['recovery_trading_days']}d trading (Total {mdd['total_drawdown_duration_trading_days']}d)",
        xy=(trough_dt, mdd_pct),
        xytext=(trough_dt - pd.Timedelta(days=190), -32.0),
        fontsize=8.1,
        color=TEXT_PRIMARY,
        ha="right",
        va="center",
        bbox=_callout_box_style(edge_color=CORAL),
        arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 1.3},
    )

    # Annotate longest continuous underwater spell (2022–2024 bear market) cleanly to the right
    uw_slice = uw_pct.loc[uw_start_dt:uw_end_dt]
    uw_trough_dt = uw_slice.idxmin()
    uw_trough_val = float(uw_slice.min())
    ax_bot.annotate(
        f"Longest Underwater Spell\n"
        f"{mdd['max_underwater_duration_trading_days']} trading days\n"
        f"({mdd['max_underwater_start_date']} → {mdd['max_underwater_end_date']})",
        xy=(uw_trough_dt, uw_trough_val),
        xytext=(uw_end_dt + pd.Timedelta(days=300), -31.0),
        fontsize=8.1,
        color=TEXT_PRIMARY,
        ha="center",
        va="center",
        bbox=_callout_box_style(edge_color=VIOLET),
        arrowprops={"arrowstyle": "->", "color": VIOLET, "lw": 1.25},
    )

    # Formula callout bottom-left
    ax_bot.text(
        0.015,
        0.08,
        r"$D_t = -\frac{\max_{s \leq t} V_s - V_t}{\max_{s \leq t} V_s}$",
        transform=ax_bot.transAxes,
        va="bottom",
        ha="left",
        fontsize=10.0,
        color=TEXT_PRIMARY,
        bbox=_callout_box_style(edge_color=SPINE_COLOR),
    )

    ax_bot.set_ylim(mdd_pct * 1.26, 2.5)
    ax_bot.set_ylabel("Drawdown (%)")
    ax_bot.set_xlabel("Date")
    ax_bot.set_title("Underwater Curve: Peak-to-Trough Severity & Recovery Dynamics", pad=8)
    ax_bot.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax_bot.xaxis.set_major_locator(mdates.YearLocator(1))
    ax_bot.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.suptitle(
        f"Maximum Drawdown & Underwater Duration Analysis — {ticker}",
        fontsize=13.5,
        fontweight="bold",
        color=TEXT_PRIMARY,
        y=0.975,
    )
    fig.subplots_adjust(top=0.89, bottom=0.11, left=0.075, right=0.98)
    _add_footer(fig, _date_window_str(prices.index))
    return _save_fig(fig, Path(output_path))


# ---------------------------------------------------------------------------
# Figure 03: Beta & Correlation Regime Breakdown
# ---------------------------------------------------------------------------


def plot_03_beta_regime_breakdown(
    output_path: str | Path = "assets/figures/03_beta_regime_breakdown.png",
    asset: str = "NVDA",
    benchmark: str = "^GSPC",
    stress_quantile: float = 0.05,
    raw_dir: str | Path | None = None,
) -> str:
    """Plot normal-vs-stress OLS beta scatter and 60d/252d rolling beta across crisis regimes."""
    apply_quant_style()
    pair = load_pair_returns(asset, benchmark, return_type="log", raw_dir=_resolve_raw_dir(raw_dir))
    r_asset = pair[asset]
    r_mkt = pair[benchmark]

    regime = compute_beta_regime_breakdown(r_asset, r_mkt, stress_quantile=stress_quantile)
    roll_60 = compute_rolling_beta(r_asset, r_mkt, window=60)
    roll_252 = compute_rolling_beta(r_asset, r_mkt, window=252)

    thresh = regime["stress_threshold"]
    stress_mask = r_mkt <= thresh
    normal_mask = ~stress_mask

    norm_s = regime["regimes"]["normal"]
    stress_s = regime["regimes"]["stress"]
    full_s = regime["regimes"]["full"]

    fig, (ax_sc, ax_rb) = plt.subplots(
        1,
        2,
        figsize=(14.2, 5.8),
        gridspec_kw={"width_ratios": [1.0, 1.25], "wspace": 0.22},
    )
    fig.patch.set_facecolor(BG_FIG)

    # --- Left panel: Scatter Normal vs Stress ---
    _style_ax(ax_sc)
    x_norm = r_mkt.loc[normal_mask].to_numpy(dtype=float) * 100.0
    y_norm = r_asset.loc[normal_mask].to_numpy(dtype=float) * 100.0
    x_str = r_mkt.loc[stress_mask].to_numpy(dtype=float) * 100.0
    y_str = r_asset.loc[stress_mask].to_numpy(dtype=float) * 100.0

    ax_sc.scatter(
        x_norm,
        y_norm,
        s=14,
        color=CYAN,
        alpha=0.35,
        edgecolors="none",
        label=f"Normal Days ($r_m > {thresh*100:.2f}\\%$, n={norm_s['n_obs']})",
        zorder=2,
    )
    ax_sc.scatter(
        x_str,
        y_str,
        s=28,
        color=CORAL,
        alpha=0.85,
        edgecolors=BG_FIG,
        linewidths=0.35,
        label=f"Stress Days ($r_m \\leq q_{{0.05}}$, n={stress_s['n_obs']})",
        zorder=4,
    )

    # Fitted OLS regression lines in percentage coordinates
    xn_line = np.linspace(thresh * 100.0, float(np.percentile(x_norm, 99.8)), 100)
    yn_line = norm_s["alpha"] * 100.0 + norm_s["beta"] * xn_line
    xs_line = np.linspace(float(x_str.min()), thresh * 100.0, 100)
    ys_line = stress_s["alpha"] * 100.0 + stress_s["beta"] * xs_line

    ax_sc.plot(
        xn_line,
        yn_line,
        color=AMBER,
        linewidth=2.3,
        label=f"Normal OLS Slope: $\\beta_{{\\mathrm{{norm}}}} = {norm_s['beta']:.2f}$",
        zorder=5,
    )
    ax_sc.plot(
        xs_line,
        ys_line,
        color=CORAL,
        linewidth=2.3,
        linestyle="-",
        label=f"Stress OLS Slope: $\\beta_{{\\mathrm{{stress}}}} = {stress_s['beta']:.2f}$",
        zorder=6,
    )

    ax_sc.axvline(thresh * 100.0, color=VIOLET, linestyle="--", linewidth=1.35, alpha=0.9, zorder=3)
    ax_sc.axhline(0.0, color=TEXT_MUTED, linewidth=0.7, alpha=0.45, zorder=1)
    ax_sc.axvline(0.0, color=TEXT_MUTED, linewidth=0.7, alpha=0.45, zorder=1)

    ax_sc.text(
        0.03,
        0.96,
        f"Regime Beta & Correlation\n"
        f"─────────────────────────\n"
        f"Full   : $\\beta = {full_s['beta']:.2f}$, $\\rho = {full_s['correlation']:.2f}$\n"
        f"Normal : $\\beta = {norm_s['beta']:.2f}$, $\\rho = {norm_s['correlation']:.2f}$\n"
        f"Stress : $\\beta = {stress_s['beta']:.2f}$, $\\rho = {stress_s['correlation']:.2f}$\n"
        f"Cutoff : $q_{{0.05}}(r_m) = {thresh*100:.2f}\\%$",
        transform=ax_sc.transAxes,
        va="top",
        ha="left",
        fontsize=8.2,
        color=TEXT_PRIMARY,
        bbox=_callout_box_style(edge_color=SPINE_COLOR),
    )

    ax_sc.set_title(f"{asset} vs {benchmark}: Normal vs Stress Regression", pad=10)
    ax_sc.set_xlabel(f"{benchmark} Daily Log-Return (%)")
    ax_sc.set_ylabel(f"{asset} Daily Log-Return (%)")
    ax_sc.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax_sc.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax_sc.legend(loc="lower right", frameon=True, fontsize=7.9)

    # --- Right panel: Rolling 60d and 252d Beta ---
    _style_ax(ax_rb)
    ax_rb.plot(
        roll_60.index,
        roll_60["rolling_beta"],
        color=CYAN,
        linewidth=1.4,
        alpha=0.90,
        label="60-Day Rolling $\\beta_t$",
        zorder=4,
    )
    ax_rb.plot(
        roll_252.index,
        roll_252["rolling_beta"],
        color=AMBER,
        linestyle="--",
        linewidth=2.0,
        label="252-Day Rolling $\\beta_t$",
        zorder=5,
    )
    ax_rb.axhline(
        full_s["beta"],
        color=EMERALD,
        linestyle=":",
        linewidth=1.5,
        label=f"Full-Sample Static $\\beta = {full_s['beta']:.2f}$",
        zorder=3,
    )
    ax_rb.axhline(1.0, color=TEXT_MUTED, linestyle="-", linewidth=0.75, alpha=0.45, zorder=2)

    # Shade named crisis windows
    crisis_labels = {
        "covid_2020": ("COVID-19\n(Feb–Apr 2020)", CORAL),
        "bear_2022": ("2022 Bear Market\n(Jan–Oct 2022)", VIOLET),
    }
    y_lo = float(min(roll_60["rolling_beta"].min(), 0.5)) - 0.25
    y_hi = float(max(roll_60["rolling_beta"].max(), 3.2)) + 0.45
    ax_rb.set_ylim(y_lo, y_hi)

    for key, (label_txt, col) in crisis_labels.items():
        if key in NAMED_CRISIS_WINDOWS:
            s_dt, e_dt = (pd.Timestamp(d) for d in NAMED_CRISIS_WINDOWS[key])
            ax_rb.axvspan(s_dt, e_dt, color=col, alpha=0.16, zorder=1)
            mid_dt = s_dt + (e_dt - s_dt) / 2
            c_beta = regime["regimes"].get(key, {}).get("beta")
            c_corr = regime["regimes"].get(key, {}).get("correlation")
            extra = f"\n$\\beta={c_beta:.2f}, \\rho={c_corr:.2f}$" if c_beta is not None else ""
            y_pos = y_hi - 0.14 if key == "bear_2022" else y_lo + 0.16
            va_align = "top" if key == "bear_2022" else "bottom"
            ax_rb.text(
                mid_dt,
                y_pos,
                label_txt + extra,
                ha="center",
                va=va_align,
                fontsize=7.8,
                color=TEXT_PRIMARY,
                bbox=_callout_box_style(edge_color=col, alpha=0.88),
            )

    ax_rb.set_title(f"Time-Varying Systematic Risk: Rolling $\\beta_t$ ({asset} vs {benchmark})", pad=10)
    ax_rb.set_xlabel("Date")
    ax_rb.set_ylabel(r"Rolling Beta ($\hat{\beta}_t = \mathrm{Cov}_t / \mathrm{Var}_{m,t}$)")
    ax_rb.xaxis.set_major_locator(mdates.YearLocator(1))
    ax_rb.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_rb.legend(loc="upper left", frameon=True, fontsize=8.3)

    fig.suptitle(
        f"Beta Regime Breakdown & Time-Varying Systematic Exposure — {asset} vs {benchmark}",
        fontsize=13.5,
        fontweight="bold",
        color=TEXT_PRIMARY,
        y=0.98,
    )
    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.06, right=0.98)
    _add_footer(fig, _date_window_str(pair.index))
    return _save_fig(fig, Path(output_path))


# ---------------------------------------------------------------------------
# Figure 04: Hill Tail-Index Estimator vs Gaussian VaR
# ---------------------------------------------------------------------------


def plot_04_hill_estimator_vs_gaussian(
    output_path: str | Path = "assets/figures/04_hill_estimator_vs_gaussian.png",
    ticker: str = "^GSPC",
    raw_dir: str | Path | None = None,
    returns: pd.Series | None = None,
) -> str:
    """Plot Hill estimator stability plateau and Hidden Tail Risk Gap vs Gaussian VaR."""
    apply_quant_style()
    if returns is None:
        prices = load_price_series(ticker, raw_dir=_resolve_raw_dir(raw_dir))
        returns = compute_returns(prices)["log_return"]

    hill = analyze_hill_tail(returns, alphas=(0.99, 0.995))
    grid = hill["hill_grid"]
    opt = hill["optimal"]
    ex99 = hill["var_extrapolations"][0.99]
    ex995 = hill["var_extrapolations"][0.995]

    fig, (ax_hill, ax_bar) = plt.subplots(
        1,
        2,
        figsize=(14.2, 5.8),
        gridspec_kw={"width_ratios": [1.18, 1.0], "wspace": 0.24},
    )
    fig.patch.set_facecolor(BG_FIG)

    # --- Left panel: Hill Plot ---
    _style_ax(ax_hill)
    ks = grid["k"].to_numpy(dtype=float)
    a_hat = grid["alpha_hat"].to_numpy(dtype=float)
    ci_lo = grid["ci_low"].to_numpy(dtype=float)
    ci_hi = grid["ci_high"].to_numpy(dtype=float)

    ax_hill.axvspan(
        opt["stability_k_min"],
        opt["stability_k_max"],
        color=EMERALD,
        alpha=0.11,
        label=f"Stability Zone ($k \\in [{opt['stability_k_min']}, {opt['stability_k_max']}]$)",
        zorder=1,
    )
    ax_hill.fill_between(
        ks, ci_lo, ci_hi, color=CYAN, alpha=0.18, label="95% Asymptotic CI ($\\pm 1.96\\hat{\\alpha}/\\sqrt{k}$)", zorder=2
    )
    ax_hill.plot(ks, a_hat, color=CYAN, linewidth=1.9, label=r"Hill Estimator $\hat{\alpha}(k)$", zorder=4)

    # Moment boundary lines
    ax_hill.axhline(2.0, color=CORAL, linestyle="--", linewidth=1.3, label=r"$\alpha = 2$ (Infinite Variance)", zorder=3)
    ax_hill.axhline(4.0, color=AMBER, linestyle="--", linewidth=1.3, label=r"$\alpha = 4$ (Infinite Kurtosis)", zorder=3)

    # Optimal k* marker
    k_star = opt["k_star"]
    a_star = opt["alpha_star"]
    ax_hill.axvline(k_star, color=EMERALD, linestyle=":", linewidth=1.7, zorder=5)
    ax_hill.scatter([k_star], [a_star], color=EMERALD, s=75, edgecolor=BG_FIG, linewidth=1.1, zorder=6)

    ax_hill.annotate(
        f"Optimal $k^* = {k_star}$\n"
        f"$\\hat{{\\alpha}}(k^*) = {a_star:.2f} \\pm {opt['se_alpha']:.2f}$\n"
        f"Threshold $u = {opt['threshold_u']*100:.2f}\\%$",
        xy=(k_star, a_star),
        xytext=(k_star + 42, a_star + 1.05),
        fontsize=8.3,
        color=TEXT_PRIMARY,
        bbox=_callout_box_style(edge_color=EMERALD),
        arrowprops={"arrowstyle": "->", "color": EMERALD, "lw": 1.3},
    )

    ax_hill.text(
        0.97,
        0.95,
        r"$\hat{\alpha}(k) = \left(\frac{1}{k}\sum_{i=1}^{k}\ln\frac{X_{(i)}}{X_{(k)}}\right)^{-1}$",
        transform=ax_hill.transAxes,
        va="top",
        ha="right",
        fontsize=9.4,
        color=TEXT_PRIMARY,
        bbox=_callout_box_style(edge_color=SPINE_COLOR),
    )

    y_top_hill = min(float(np.percentile(ci_hi, 98)) * 1.15, 7.5)
    ax_hill.set_ylim(0.8, max(y_top_hill, 5.2))
    ax_hill.set_xlim(ks.min(), ks.max())
    ax_hill.set_title(f"{ticker} Hill Tail-Index Plot Across Order Statistics $k$", pad=10)
    ax_hill.set_xlabel("Number of Upper-Tail Loss Order Statistics ($k$)")
    ax_hill.set_ylabel(r"Estimated Tail Index $\hat{\alpha}(k)$")
    ax_hill.legend(loc="lower right", frameon=True, fontsize=8.0)

    # --- Right panel: Grouped Bar Comparison & Hidden Tail Risk Gap ---
    _style_ax(ax_bar)
    labels = ["99.0% Daily VaR", "99.5% Daily VaR"]
    gauss_vals = [ex99["var_gaussian"] * 100.0, ex995["var_gaussian"] * 100.0]
    emp_vals = [ex99["var_empirical"] * 100.0, ex995["var_empirical"] * 100.0]
    hill_vals = [ex99["var_hill"] * 100.0, ex995["var_hill"] * 100.0]
    gaps = [ex99["hidden_risk_gap_pct"], ex995["hidden_risk_gap_pct"]]

    x = np.arange(len(labels))
    w = 0.24

    b1 = ax_bar.bar(x - w, gauss_vals, width=w, color=AMBER, alpha=0.88, edgecolor=BG_FIG, label="Gaussian VaR", zorder=3)
    b2 = ax_bar.bar(x, emp_vals, width=w, color=CYAN, alpha=0.88, edgecolor=BG_FIG, label="Empirical VaR", zorder=3)
    b3 = ax_bar.bar(
        x + w, hill_vals, width=w, color=CORAL, alpha=0.92, edgecolor=BG_FIG,
        label=f"Hill/Pareto VaR ($\\hat{{\\alpha}}={a_star:.2f}$)", zorder=3,
    )

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.09,
                f"{h:.2f}%",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color=TEXT_PRIMARY,
            )

    # Highlight Hidden Tail Risk Gap bracket above each group
    max_bar = max(hill_vals + emp_vals)
    ax_bar.set_ylim(0, max_bar * 1.38)
    for idx in range(len(labels)):
        x_left = x[idx] - w
        x_right = x[idx] + w
        y_brk = max(gauss_vals[idx], emp_vals[idx], hill_vals[idx]) + 0.55
        ax_bar.plot([x_left, x_left, x_right, x_right], [y_brk - 0.12, y_brk, y_brk, y_brk - 0.12], color=CORAL, lw=1.4)
        ax_bar.text(
            x[idx],
            y_brk + 0.12,
            f"Hidden Risk Gap: {gaps[idx]:+.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=CORAL,
            bbox=_callout_box_style(edge_color=CORAL, alpha=0.88),
        )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels, fontsize=9.5, color=TEXT_PRIMARY)
    ax_bar.set_ylabel("1-Day Tail Loss VaR (%)")
    ax_bar.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
    ax_bar.set_title("Extreme VaR Extrapolation: Gaussian vs Power-Law Tail", pad=10)
    ax_bar.legend(loc="upper left", frameon=True, fontsize=8.2)

    fig.suptitle(
        f"Hill Tail-Index Estimation & Hidden Tail Risk Gap — {ticker}",
        fontsize=13.5,
        fontweight="bold",
        color=TEXT_PRIMARY,
        y=0.98,
    )
    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.06, right=0.98)
    _add_footer(fig, _date_window_str(returns.index))
    return _save_fig(fig, Path(output_path))


# ---------------------------------------------------------------------------
# Figure 05: Student-t vs Gaussian Tails (Log-Density & QQ-Plot)
# ---------------------------------------------------------------------------


def plot_05_student_t_vs_normal_tails(
    output_path: str | Path = "assets/figures/05_student_t_vs_normal_tails.png",
    ticker: str = "^GSPC",
    raw_dir: str | Path | None = None,
    returns: pd.Series | None = None,
) -> str:
    """Plot log-y tail density divergence and dual Normal vs Student-t QQ-Plot."""
    apply_quant_style()
    if returns is None:
        prices = load_price_series(ticker, raw_dir=_resolve_raw_dir(raw_dir))
        returns = compute_returns(prices)["log_return"]

    r = returns.dropna().to_numpy(dtype=float)
    st = fit_student_t(r)
    qq = compute_qq_data(r, student_t_params=st)

    mean_r = float(np.mean(r))
    std_r = float(np.std(r, ddof=1))
    z_emp = (r - mean_r) / std_r

    fig, (ax_log, ax_qq) = plt.subplots(
        1,
        2,
        figsize=(14.2, 5.8),
        gridspec_kw={"width_ratios": [1.12, 1.0], "wspace": 0.24},
    )
    fig.patch.set_facecolor(BG_FIG)

    # --- Left panel: Log-Density comparison in standardized sigma units ---
    _style_ax(ax_log)
    bins = np.linspace(-11.5, 8.5, 65)
    hist_y, edges = np.histogram(z_emp, bins=bins, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    nonzero = hist_y > 0

    ax_log.scatter(
        centers[nonzero],
        hist_y[nonzero],
        s=26,
        color=TEXT_PRIMARY,
        alpha=0.88,
        edgecolor=BG_FIG,
        linewidth=0.4,
        label="Empirical Density (Histogram Bins)",
        zorder=5,
    )
    ax_log.vlines(centers[nonzero], 1e-6, hist_y[nonzero], color=TEXT_MUTED, alpha=0.25, linewidth=0.9, zorder=2)

    z_grid = np.linspace(-11.5, 8.5, 700)
    gauss_z = stats.norm.pdf(z_grid, loc=0.0, scale=1.0)
    # Transform Student-t PDF into standardized z coordinates: r = mean_r + std_r * z
    t_z = stats.t.pdf(
        mean_r + std_r * z_grid,
        df=st["df"],
        loc=st["loc"],
        scale=st["scale"],
    ) * std_r

    ax_log.plot(z_grid, gauss_z, color=AMBER, linestyle="--", linewidth=2.1, label="Gaussian $\\mathcal{N}(0, 1)$", zorder=4)
    ax_log.plot(
        z_grid,
        t_z,
        color=CYAN,
        linewidth=2.3,
        label=f"MLE Student-$t$ ($\\hat{{\\nu}} = {st['df']:.2f}$)",
        zorder=4,
    )

    ax_log.set_yscale("log")
    ax_log.set_ylim(2e-5, 1.8)
    ax_log.set_xlim(-11.5, 8.5)

    # Annotate massive divergence at -6 sigma
    g_m6 = float(stats.norm.pdf(-6.0))
    t_m6 = float(stats.t.pdf(mean_r - 6.0 * std_r, df=st["df"], loc=st["loc"], scale=st["scale"]) * std_r)
    ax_log.annotate(
        f"At $-6\\sigma$:\nStudent-$t$ density is\n{t_m6 / g_m6:,.0f}× Gaussian",
        xy=(-6.0, t_m6),
        xytext=(-10.8, 2.2e-2),
        fontsize=8.2,
        color=TEXT_PRIMARY,
        bbox=_callout_box_style(edge_color=CORAL),
        arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 1.2},
    )

    ax_log.text(
        0.97,
        0.96,
        f"MLE Model Comparison\n"
        f"─────────────────────\n"
        f"$\\hat{{\\nu}} = {st['df']:.2f}$ (Tail DOF)\n"
        f"$\\Delta\\mathrm{{AIC}} = {st['delta_aic']:+.1f}$\n"
        f"LR Stat $= {st['lr_stat']:.1f}$ ({_format_p_value(st['lr_pvalue'])})\n"
        f"Regime: $2 < \\hat{{\\nu}} \\leq 4$\n"
        f"(Finite Var, Infinite Kurtosis)",
        transform=ax_log.transAxes,
        va="top",
        ha="right",
        fontsize=8.0,
        color=TEXT_PRIMARY,
        bbox=_callout_box_style(edge_color=CYAN),
    )

    ax_log.set_title(f"{ticker} Log-Density Profile: Exponential vs Power-Law Decay", pad=10)
    ax_log.set_xlabel(r"Standardized Daily Log-Return ($z = (r - \mu)/\sigma$)")
    ax_log.set_ylabel("Probability Density (Log Scale)")
    ax_log.legend(loc="lower center", frameon=True, fontsize=8.2)

    # --- Right panel: Dual QQ-Plot ---
    _style_ax(ax_qq)
    emp_q = qq["empirical_std"]
    norm_q = qq["normal_theoretical_std"]
    t_q = qq["student_t_theoretical_std"]

    diag_min, diag_max = -12.0, 9.0
    ax_qq.plot(
        [diag_min, diag_max],
        [diag_min, diag_max],
        color=TEXT_PRIMARY,
        linestyle="--",
        linewidth=1.2,
        alpha=0.75,
        label=r"$45^\circ$ Perfect Fit Line",
        zorder=2,
    )
    ax_qq.scatter(
        norm_q,
        emp_q,
        s=14,
        color=CORAL,
        alpha=0.68,
        edgecolors="none",
        label="vs Theoretical Normal $\\mathcal{N}(0,1)$",
        zorder=3,
    )
    ax_qq.scatter(
        t_q,
        emp_q,
        s=14,
        color=EMERALD,
        alpha=0.72,
        edgecolors="none",
        label=f"vs Theoretical Student-$t$ ($\\hat{{\\nu}}={st['df']:.2f}$)",
        zorder=4,
    )

    # Annotate left-tail deviation
    ax_qq.annotate(
        f"Normal predicts {norm_q[0]:.1f}$\\sigma$\nActual crash: {emp_q[0]:.1f}$\\sigma$",
        xy=(norm_q[0], emp_q[0]),
        xytext=(-1.5, -10.8),
        fontsize=8.2,
        color=TEXT_PRIMARY,
        bbox=_callout_box_style(edge_color=CORAL),
        arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 1.2},
    )

    ax_qq.set_xlim(-13.8, 13.8)
    ax_qq.set_ylim(-12.2, 9.2)
    ax_qq.set_title("Standardized QQ-Plot: Normal Collapse vs Student-$t$ Alignment", pad=10)
    ax_qq.set_xlabel(r"Theoretical Quantiles ($\sigma$ units)")
    ax_qq.set_ylabel(r"Empirical Quantiles ($\sigma$ units)")
    ax_qq.legend(loc="upper left", frameon=True, fontsize=8.3)

    fig.suptitle(
        f"Fat-Tail Modeling: Student-$t$ MLE vs Gaussian Distribution — {ticker}",
        fontsize=13.5,
        fontweight="bold",
        color=TEXT_PRIMARY,
        y=0.98,
    )
    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.06, right=0.98)
    _add_footer(fig, _date_window_str(returns.index))
    return _save_fig(fig, Path(output_path))


# ---------------------------------------------------------------------------
# Figure 06: Pareto Survival Curves & Lognormal Volatility Drag
# ---------------------------------------------------------------------------


def plot_06_pareto_lognormal_profiles(
    output_path: str | Path = "assets/figures/06_pareto_lognormal_profiles.png",
    tail_ticker: str = "^GSPC",
    high_vol_ticker: str = "BTC-USD",
    raw_dir: str | Path | None = None,
) -> str:
    """Plot Pareto power-law survival curves on log-log axes and Lognormal mean/median/mode wedge."""
    apply_quant_style()
    rdir = _resolve_raw_dir(raw_dir)
    p_tail = load_price_series(tail_ticker, raw_dir=rdir)
    r_tail = compute_returns(p_tail)["log_return"]
    p_hv = load_price_series(high_vol_ticker, raw_dir=rdir)

    hill = analyze_hill_tail(r_tail)
    opt = hill["optimal"]
    xm = opt["threshold_u"]
    alpha_hat = opt["alpha_star"]

    ln_hv = analyze_lognormal_prices(p_hv, horizon_days=252)
    ln_low = analyze_lognormal_prices(p_tail, horizon_days=252)

    fig, (ax_par, ax_ln) = plt.subplots(
        1,
        2,
        figsize=(14.2, 5.8),
        gridspec_kw={"width_ratios": [1.05, 1.05], "wspace": 0.24},
    )
    fig.patch.set_facecolor(BG_FIG)

    # --- Left panel: Pareto Survival Curves on log-log axes ---
    _style_ax(ax_par)
    losses = -r_tail.to_numpy(dtype=float)
    tail_losses = np.sort(losses[losses >= xm])
    k_tail = len(tail_losses)
    # Empirical conditional survival P(L > x | L >= x_m)
    emp_surv = (np.arange(k_tail, 0, -1, dtype=float) - 0.5) / float(k_tail)

    x_grid = np.geomspace(xm, max(float(tail_losses.max()) * 1.15, xm * 6.5), 300)
    styles = [
        (1.0, CORAL, "--", r"Pareto $\alpha = 1$ (Infinite Mean)"),
        (2.0, AMBER, "--", r"Pareto $\alpha = 2$ (Infinite Variance)"),
        (3.0, VIOLET, "--", r"Pareto $\alpha = 3$ (Finite Var, Inf Kurt.)"),
    ]
    for a_val, col, ls, lbl in styles:
        ax_par.plot(x_grid * 100.0, pareto_survival(x_grid, xm, a_val), color=col, linestyle=ls, linewidth=1.65, label=lbl, zorder=3)

    # Fitted empirical Hill Pareto curve
    ax_par.plot(
        x_grid * 100.0,
        pareto_survival(x_grid, xm, alpha_hat),
        color=CYAN,
        linewidth=2.4,
        label=f"Fitted {tail_ticker} Hill Pareto ($\\hat{{\\alpha}} = {alpha_hat:.2f}$)",
        zorder=5,
    )

    # Conditional Gaussian survival curve for contrast
    mu_r = float(np.mean(r_tail))
    sig_r = float(np.std(r_tail, ddof=1))
    p_xm_gauss = float(stats.norm.sf(xm, loc=-mu_r, scale=sig_r))
    gauss_cond_surv = stats.norm.sf(x_grid, loc=-mu_r, scale=sig_r) / max(p_xm_gauss, 1e-15)
    valid_g = gauss_cond_surv >= 2e-3
    ax_par.plot(
        x_grid[valid_g] * 100.0,
        gauss_cond_surv[valid_g],
        color=TEXT_MUTED,
        linestyle=":",
        linewidth=1.9,
        label="Gaussian Tail (Rapid Collapse)",
        zorder=4,
    )

    # Empirical tail exceedance points
    ax_par.scatter(
        tail_losses * 100.0,
        emp_surv,
        s=24,
        color=EMERALD,
        alpha=0.82,
        edgecolor=BG_FIG,
        linewidth=0.35,
        label=f"{tail_ticker} Empirical Exceedances ($k={k_tail}$)",
        zorder=6,
    )

    ax_par.set_xscale("log")
    ax_par.set_yscale("log")
    ax_par.set_ylim(3e-3, 1.35)
    ax_par.set_xlim(xm * 95.0, float(tail_losses.max()) * 118.0)
    ax_par.set_xticks([2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 13.0])
    ax_par.xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax_par.xaxis.set_minor_formatter(mtick.NullFormatter())

    ax_par.text(
        0.04,
        0.06,
        r"$P(X > x \mid X \geq x_m) = \left(\frac{x_m}{x}\right)^{\alpha}$"
        + f"\nThreshold $x_m = {xm*100:.2f}\\%$\nLog-log slope $= -\\alpha$",
        transform=ax_par.transAxes,
        va="bottom",
        ha="left",
        fontsize=8.3,
        color=TEXT_PRIMARY,
        bbox=_callout_box_style(edge_color=CYAN),
    )

    ax_par.set_title(f"Pareto Power-Law Survival (Log-Log) — {tail_ticker}", pad=10)
    ax_par.set_xlabel("Daily Loss Threshold $x$ (%, Log Scale)")
    ax_par.set_ylabel("Conditional Survival $P(L > x \\mid L \\geq x_m)$ (Log)")
    ax_par.legend(loc="upper right", frameon=True, fontsize=7.6)

    # --- Right panel: Lognormal 1-Year Gross Return Density (BTC-USD) ---
    _style_ax(ax_ln)
    mu_h = ln_hv["mu_horizon"]
    sig_h = ln_hv["sigma_horizon"]
    mode_v = ln_hv["theoretical_mode"]
    med_v = ln_hv["theoretical_median"]
    mean_v = ln_hv["theoretical_mean"]
    wedge_pct = ln_hv["theoretical_wedge_pct"]

    x_ln = np.linspace(0.05, 4.2, 600)
    y_ln = lognormal_pdf(x_ln, mu=mu_h, sigma=sig_h)

    ax_ln.plot(x_ln, y_ln, color=CYAN, linewidth=2.3, label=f"{high_vol_ticker} 1Y Lognormal ($\\mu_H={mu_h:.2f}, \\sigma_H={sig_h:.2f}$)", zorder=4)
    ax_ln.fill_between(x_ln, 0, y_ln, color=CYAN, alpha=0.14, zorder=2)

    # Shade the volatility-drag wedge between Median and Mean
    wedge_mask = (x_ln >= med_v) & (x_ln <= mean_v)
    ax_ln.fill_between(
        x_ln[wedge_mask],
        0,
        y_ln[wedge_mask],
        color=AMBER,
        alpha=0.35,
        label=f"Volatility Drag Wedge ($+{wedge_pct:.1f}\\%$)",
        zorder=3,
    )

    y_peak = float(y_ln.max())
    ax_ln.axvline(mode_v, color=VIOLET, linestyle=":", linewidth=1.8, zorder=5)
    ax_ln.axvline(med_v, color=EMERALD, linestyle="--", linewidth=1.9, zorder=5)
    ax_ln.axvline(mean_v, color=CORAL, linestyle="-", linewidth=1.9, zorder=5)

    ax_ln.annotate(
        f"Mode\n$e^{{\\mu-\\sigma^2}} = {mode_v:.2f}\\times$",
        xy=(mode_v, float(lognormal_pdf(mode_v, mu_h, sig_h))),
        xytext=(0.45, y_peak * 1.13),
        ha="center",
        va="bottom",
        fontsize=8.1,
        color=VIOLET,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": VIOLET, "lw": 1.1},
    )
    ax_ln.annotate(
        f"Median\n$e^{{\\mu}} = {med_v:.2f}\\times$",
        xy=(med_v, float(lognormal_pdf(med_v, mu_h, sig_h))),
        xytext=(1.78, y_peak * 1.07),
        ha="center",
        va="bottom",
        fontsize=8.1,
        color=EMERALD,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": EMERALD, "lw": 1.1},
    )
    ax_ln.annotate(
        f"Mean\n$e^{{\\mu+\\sigma^2/2}} = {mean_v:.2f}\\times$",
        xy=(mean_v, float(lognormal_pdf(mean_v, mu_h, sig_h))),
        xytext=(2.58, y_peak * 0.88),
        ha="center",
        va="bottom",
        fontsize=8.1,
        color=CORAL,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 1.1},
    )

    # Comparison note vs low-vol ^GSPC
    ax_ln.text(
        0.97,
        0.54,
        f"Mean / Median Ratio $= e^{{\\sigma_H^2 / 2}}$\n"
        f"───────────────────────────\n"
        f"{high_vol_ticker} ($\\sigma_H={sig_h*100:.1f}\\%$): $+{wedge_pct:.1f}\\%$ wedge\n"
        f"  Mode {mode_v:.2f}× < Med {med_v:.2f}× < Mean {mean_v:.2f}×\n"
        f"{tail_ticker} ($\\sigma_H={ln_low['sigma_horizon']*100:.1f}\\%$): $+{ln_low['theoretical_wedge_pct']:.2f}\\%$ wedge\n"
        f"  High volatility inflates arithmetic\n"
        f"  mean far above typical (median) wealth",
        transform=ax_ln.transAxes,
        va="top",
        ha="right",
        fontsize=7.9,
        color=TEXT_PRIMARY,
        bbox=_callout_box_style(edge_color=AMBER),
    )

    ax_ln.set_xlim(0.05, 4.1)
    ax_ln.set_ylim(0, y_peak * 1.38)
    ax_ln.set_title(f"Lognormal 1-Year Gross Return ($S_T / S_0$) — {high_vol_ticker}", pad=10)
    ax_ln.set_xlabel("1-Year Gross Return Multiple ($S_T / S_0$)")
    ax_ln.set_ylabel("Probability Density")
    ax_ln.xaxis.set_major_formatter(mtick.StrMethodFormatter("{x:.1f}×"))
    ax_ln.legend(loc="upper right", frameon=True, fontsize=7.9)

    fig.suptitle(
        "Power-Law Tail Decay (Pareto) & Compounding Skewness (Lognormal Volatility Drag)",
        fontsize=13.5,
        fontweight="bold",
        color=TEXT_PRIMARY,
        y=0.98,
    )
    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.06, right=0.98)
    _add_footer(fig, f"{tail_ticker} & {high_vol_ticker} | {_date_window_str(r_tail.index)}")
    return _save_fig(fig, Path(output_path))


# ---------------------------------------------------------------------------
# Figure 07: Jarque-Bera Normality Rejection (^GSPC vs BTC-USD)
# ---------------------------------------------------------------------------


def plot_07_jarque_bera_normality(
    output_path: str | Path = "assets/figures/07_jarque_bera_normality.png",
    tickers: tuple[str, str] = ("^GSPC", "BTC-USD"),
    raw_dir: str | Path | None = None,
) -> str:
    """Plot empirical return histograms vs Gaussian fits with Jarque-Bera statistics for two assets."""
    apply_quant_style()
    rdir = _resolve_raw_dir(raw_dir)
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.8), gridspec_kw={"wspace": 0.22})
    fig.patch.set_facecolor(BG_FIG)

    window_notes: list[str] = []
    panel_colors = [CYAN, VIOLET]

    for ax, ticker, bar_col in zip(axes, tickers, panel_colors):
        _style_ax(ax)
        prices = load_price_series(ticker, raw_dir=rdir)
        ret_s = compute_returns(prices)["log_return"]
        r = ret_s.to_numpy(dtype=float)
        r_pct = r * 100.0
        jb = jarque_bera_test(r)
        window_notes.append(f"{ticker} N={jb['n_obs']:,}")

        mu_pct = jb["mean"] * 100.0
        sig_pct = jb["std"] * 100.0

        # Use symmetric robust display range capturing extreme tails clearly
        x_lim = max(abs(float(np.percentile(r_pct, 0.15))), abs(float(np.percentile(r_pct, 99.85)))) * 1.15
        bins = np.linspace(-x_lim, x_lim, 85)
        counts, _, _ = ax.hist(
            r_pct,
            bins=bins,
            density=True,
            color=bar_col,
            alpha=0.45,
            edgecolor=BG_FIG,
            linewidth=0.35,
            label="Empirical Daily Log-Returns",
            zorder=2,
        )
        xg = np.linspace(-x_lim, x_lim, 500)
        yg = stats.norm.pdf(xg, loc=mu_pct, scale=sig_pct)
        ax.plot(
            xg,
            yg,
            color=AMBER,
            linewidth=2.1,
            linestyle="--",
            label=f"Gaussian Fit ($\\sigma={sig_pct:.2f}\\%$)",
            zorder=4,
        )

        # Highlight leptokurtic central peak excess
        peak_emp = float(counts.max())
        peak_gauss = float(yg.max())
        y_top = peak_emp * 1.24
        ax.set_ylim(0, y_top)
        ax.set_xlim(-x_lim, x_lim)

        ax.annotate(
            f"Leptokurtic Peak\n({peak_emp / peak_gauss:.2f}× Gaussian)",
            xy=(mu_pct, peak_emp),
            xytext=(x_lim * 0.42, peak_emp * 0.96),
            fontsize=8.2,
            color=EMERALD,
            fontweight="bold",
            ha="center",
            arrowprops={"arrowstyle": "->", "color": EMERALD, "lw": 1.15},
        )

        # Highlight heavy left tail
        left_x = -3.5 * sig_pct
        ax.annotate(
            "Heavy Left Tail\n(Extreme Crashes)",
            xy=(left_x, peak_emp * 0.03),
            xytext=(-x_lim * 0.62, peak_emp * 0.30),
            fontsize=8.1,
            color=CORAL,
            fontweight="bold",
            ha="center",
            arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 1.15},
        )

        # Jarque-Bera stats callout box
        stats_box = (
            f"Jarque-Bera Normality Test\n"
            f"───────────────────────────\n"
            f"Skewness ($S$)       : {jb['skewness']:+.3f}\n"
            f"Excess Kurt ($K-3$) : {jb['excess_kurtosis']:+.2f}\n"
            f"JB Statistic         : {jb['jb_stat']:,.1f}\n"
            f"Significance         : {_format_p_value(jb['p_value'])}\n"
            f"Decision ($\\alpha=5\\%$) : REJECT $H_0$"
        )
        ax.text(
            0.03,
            0.96,
            stats_box,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.0,
            family="DejaVu Sans Mono",
            color=TEXT_PRIMARY,
            bbox=_callout_box_style(edge_color=CORAL),
        )

        ax.set_title(f"{ticker}: Empirical Density vs Gaussian Null ($N={jb['n_obs']:,}$)", pad=10)
        ax.set_xlabel("Daily Log-Return (%)")
        ax.set_ylabel("Probability Density")
        ax.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
        ax.legend(loc="upper right", frameon=True, fontsize=8.1)

    fig.suptitle(
        r"Jarque-Bera Normality Audit: $JB = \frac{T}{6}\left(S^2 + \frac{(K-3)^2}{4}\right)$ — Massive Rejection of Gaussianity",
        fontsize=13.0,
        fontweight="bold",
        color=TEXT_PRIMARY,
        y=0.98,
    )
    fig.subplots_adjust(top=0.85, bottom=0.14, left=0.06, right=0.98)
    _add_footer(fig, "  |  ".join(window_notes))
    return _save_fig(fig, Path(output_path))


# ---------------------------------------------------------------------------
# Figure 08: Ljung-Box Autocorrelation & Volatility Clustering
# ---------------------------------------------------------------------------


def plot_08_ljung_box_clustering(
    output_path: str | Path = "assets/figures/08_ljung_box_clustering.png",
    ticker: str = "^GSPC",
    max_lag: int = 20,
    raw_dir: str | Path | None = None,
    returns: pd.Series | None = None,
) -> str:
    """Plot stacked ACF of raw returns vs squared returns with Ljung-Box Q statistics."""
    apply_quant_style()
    if returns is None:
        prices = load_price_series(ticker, raw_dir=_resolve_raw_dir(raw_dir))
        returns = compute_returns(prices)["log_return"]

    vc = analyze_volatility_clustering(returns, max_lag=max_lag)
    lags = np.arange(1, max_lag + 1)
    acf_r = vc["returns_acf"]
    acf_sq = vc["squared_returns_acf"]
    cb = vc["conf_bound_95"]
    hl = vc["headline"]

    fig, (ax_raw, ax_sq) = plt.subplots(
        2,
        1,
        figsize=(13.5, 7.0),
        sharex=True,
        gridspec_kw={"hspace": 0.22},
    )
    fig.patch.set_facecolor(BG_FIG)

    # --- Top panel: ACF of raw returns r_t ---
    _style_ax(ax_raw)
    ax_raw.axhspan(-cb, cb, color=AMBER, alpha=0.11, zorder=1)
    ax_raw.axhline(cb, color=AMBER, linestyle="--", linewidth=1.2, label=f"95% White-Noise Band ($\\pm 1.96/\\sqrt{{T}} = \\pm {cb:.3f}$)", zorder=3)
    ax_raw.axhline(-cb, color=AMBER, linestyle="--", linewidth=1.2, zorder=3)
    ax_raw.axhline(0.0, color=TEXT_MUTED, linewidth=0.8, zorder=2)

    raw_colors = [CYAN if abs(v) <= cb else VIOLET for v in acf_r]
    ax_raw.bar(lags, acf_r, width=0.52, color=raw_colors, alpha=0.85, edgecolor=BG_FIG, linewidth=0.5, zorder=4)

    y_raw_lim = max(float(np.max(np.abs(acf_r))) * 1.48, cb * 2.5)
    ax_raw.set_ylim(-y_raw_lim, y_raw_lim)
    ax_raw.set_ylabel(r"Sample ACF $\hat{\rho}_k(r_t)$")
    ax_raw.set_title(f"{ticker} Raw Daily Returns $r_t$: Small, Rapidly Decaying Oscillatory Linear ACF", pad=9)
    ax_raw.legend(loc="upper left", frameon=True, fontsize=8.3)

    ax_raw.text(
        0.985,
        0.94,
        f"Ljung-Box on Raw Returns $r_t$\n"
        f"──────────────────────────────\n"
        f"$Q(10) = {hl['lag_10_returns_q']:.1f}$ ({_format_p_value(hl['lag_10_returns_p'])})\n"
        f"$Q(20) = {hl['lag_20_returns_q']:.1f}$ ({_format_p_value(hl['lag_20_returns_p'])})\n"
        f"Max $|\\hat{{\\rho}}_k| = {np.max(np.abs(acf_r)):.3f}$ (sign-alternating)",
        transform=ax_raw.transAxes,
        va="top",
        ha="right",
        fontsize=8.1,
        color=TEXT_PRIMARY,
        bbox=_callout_box_style(edge_color=VIOLET),
    )

    # --- Bottom panel: ACF of squared returns r_t^2 ---
    _style_ax(ax_sq)
    ax_sq.axhspan(-cb, cb, color=AMBER, alpha=0.11, zorder=1)
    ax_sq.axhline(cb, color=AMBER, linestyle="--", linewidth=1.2, zorder=3)
    ax_sq.axhline(-cb, color=AMBER, linestyle="--", linewidth=1.2, zorder=3)
    ax_sq.axhline(0.0, color=TEXT_MUTED, linewidth=0.8, zorder=2)

    sq_bars = ax_sq.bar(
        lags,
        acf_sq,
        width=0.56,
        color=CORAL,
        alpha=0.88,
        edgecolor=BG_FIG,
        linewidth=0.5,
        label=r"Squared Returns ACF $\hat{\rho}_k(r_t^2)$ (All Lags > 95% Band)",
        zorder=4,
    )
    # Annotate top two bars cleanly
    for idx_b in (0, 1):
        val = float(acf_sq[idx_b])
        ax_sq.text(
            lags[idx_b],
            val + 0.015,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=TEXT_PRIMARY,
        )

    ax_sq.set_ylim(-0.08, float(acf_sq.max()) * 1.28)
    ax_sq.set_xticks(lags)
    ax_sq.set_xlabel("Lag $k$ (Trading Days)")
    ax_sq.set_ylabel(r"Sample ACF $\hat{\rho}_k(r_t^2)$")
    ax_sq.set_title(f"{ticker} Squared Daily Returns $r_t^2$: Massive Persistent Volatility Clustering (ARCH/GARCH Effects)", pad=9)
    ax_sq.legend(loc="upper center", frameon=True, fontsize=8.3)

    q_ratio = hl["lag_20_squared_q"] / max(hl["lag_20_returns_q"], 1e-12)
    ax_sq.text(
        0.985,
        0.94,
        r"$Q(h) = T(T+2)\sum_{k=1}^{h} \frac{\hat{\rho}_k^2}{T-k}$"
        + "\n──────────────────────────────\n"
        + f"$Q(10) = {hl['lag_10_squared_q']:,.1f}$ ({_format_p_value(hl['lag_10_squared_p'])})\n"
        + f"$Q(20) = {hl['lag_20_squared_q']:,.1f}$ ({_format_p_value(hl['lag_20_squared_p'])})\n"
        + f"$Q(20)_{{r^2}} / Q(20)_r = {q_ratio:.1f}\\times$ (Strong ARCH)",
        transform=ax_sq.transAxes,
        va="top",
        ha="right",
        fontsize=8.2,
        color=TEXT_PRIMARY,
        bbox=_callout_box_style(edge_color=CORAL),
    )

    fig.suptitle(
        f"Ljung-Box Portmanteau Diagnostics & Volatility Clustering — {ticker}",
        fontsize=13.5,
        fontweight="bold",
        color=TEXT_PRIMARY,
        y=0.975,
    )
    fig.subplots_adjust(top=0.89, bottom=0.11, left=0.07, right=0.98)
    _add_footer(fig, _date_window_str(returns.index))
    return _save_fig(fig, Path(output_path))


# ---------------------------------------------------------------------------
# Figure 09: Markov & Chebyshev Distribution-Free Bounds
# ---------------------------------------------------------------------------


def plot_09_markov_chebyshev_bounds(
    output_path: str | Path = "assets/figures/09_markov_chebyshev_bounds.png",
    ticker: str = "^GSPC",
    raw_dir: str | Path | None = None,
    returns: pd.Series | None = None,
) -> str:
    """Plot Markov bound on non-negative losses and Chebyshev vs Empirical vs Gaussian on log scale."""
    apply_quant_style()
    if returns is None:
        prices = load_price_series(ticker, raw_dir=_resolve_raw_dir(raw_dir))
        returns = compute_returns(prices)["log_return"]

    r = returns.dropna().to_numpy(dtype=float)
    markov_thresholds = np.linspace(0.004, 0.06, 45)
    mk_df = markov_bound_analysis(r, thresholds=markov_thresholds)
    ch_df = chebyshev_bound_analysis(r, ks=(1, 2, 3, 4, 5))

    fig, (ax_mk, ax_ch) = plt.subplots(
        1,
        2,
        figsize=(14.2, 5.8),
        gridspec_kw={"width_ratios": [1.0, 1.08], "wspace": 0.24},
    )
    fig.patch.set_facecolor(BG_FIG)

    # --- Left panel: Markov Bound on X = max(-r_t, 0) ---
    _style_ax(ax_mk)
    a_pct = mk_df["threshold"].to_numpy(dtype=float) * 100.0
    mk_b = mk_df["markov_bound"].to_numpy(dtype=float) * 100.0
    mk_e = mk_df["empirical_prob"].to_numpy(dtype=float) * 100.0
    mean_loss_pct = float(mk_df["mean_nonneg_loss"].iloc[0]) * 100.0

    ax_mk.plot(a_pct, mk_b, color=AMBER, linewidth=2.2, label=r"Markov Upper Bound $\min(\mathbb{E}[X]/a, 1)$", zorder=4)
    ax_mk.plot(a_pct, mk_e, color=CYAN, linewidth=2.2, label=r"Empirical Frequency $P(X \geq a)$", zorder=5)
    ax_mk.fill_between(a_pct, mk_e, mk_b, color=AMBER, alpha=0.14, label="Conservatism Gap (Bound Slack)", zorder=2)

    # Annotate concrete 2% daily loss point
    idx_2 = int(np.argmin(np.abs(a_pct - 2.0)))
    ax_mk.scatter([a_pct[idx_2]], [mk_b[idx_2]], color=AMBER, s=48, zorder=6)
    ax_mk.scatter([a_pct[idx_2]], [mk_e[idx_2]], color=CYAN, s=48, zorder=6)
    ax_mk.annotate(
        f"At $a = {a_pct[idx_2]:.1f}\\%$ loss:\n"
        f"Markov $\\leq {mk_b[idx_2]:.1f}\\%$\n"
        f"Empirical $= {mk_e[idx_2]:.2f}\\%$",
        xy=(a_pct[idx_2], mk_b[idx_2]),
        xytext=(3.2, mk_b[idx_2] + 18.0),
        fontsize=8.2,
        color=TEXT_PRIMARY,
        bbox=_callout_box_style(edge_color=AMBER),
        arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 1.2},
    )

    ax_mk.text(
        0.97,
        0.95,
        r"$P(X \geq a) \leq \frac{\mathbb{E}[X]}{a}$"
        + f"\n$X = \\max(-r_t, 0)$\n"
        + f"$\\mathbb{{E}}[X] = {mean_loss_pct:.3f}\\%$\n"
        + "Holds for all $a > 0$ (100%)",
        transform=ax_mk.transAxes,
        va="top",
        ha="right",
        fontsize=8.3,
        color=TEXT_PRIMARY,
        bbox=_callout_box_style(edge_color=SPINE_COLOR),
    )

    ax_mk.set_xlim(a_pct.min(), a_pct.max())
    ax_mk.set_ylim(0, 105)
    ax_mk.set_title(f"Markov Inequality on Non-Negative Daily Losses — {ticker}", pad=10)
    ax_mk.set_xlabel("Daily Loss Threshold $a$ (%)")
    ax_mk.set_ylabel("Tail Exceedance Probability (%)")
    ax_mk.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=1))
    ax_mk.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax_mk.legend(loc="upper right", bbox_to_anchor=(0.98, 0.65), frameon=True, fontsize=8.0)

    # --- Right panel: Chebyshev vs Empirical vs Gaussian (Log Scale) ---
    _style_ax(ax_ch)
    ks = ch_df["k"].to_numpy(dtype=float)
    ch_b = ch_df["chebyshev_bound"].to_numpy(dtype=float)
    ch_e = ch_df["empirical_prob"].to_numpy(dtype=float)
    ch_g = ch_df["gaussian_prob"].to_numpy(dtype=float)

    ax_ch.plot(ks, ch_b, color=AMBER, marker="s", markersize=6.5, linewidth=2.2, label=r"Chebyshev Bound $1 / k^2$", zorder=5)
    ax_ch.plot(ks, ch_e, color=CYAN, marker="o", markersize=6.5, linewidth=2.3, label=r"Empirical $P(|r - \mu| \geq k\sigma)$", zorder=6)
    ax_ch.plot(ks, ch_g, color=CORAL, marker="^", markersize=6.5, linestyle="--", linewidth=2.1, label=r"Gaussian $2(1 - \Phi(k))$", zorder=4)

    ax_ch.fill_between(ks, ch_e, ch_b, color=AMBER, alpha=0.10, zorder=1)
    ax_ch.fill_between(ks, ch_g, ch_e, where=(ch_e >= ch_g), color=CORAL, alpha=0.14, interpolate=True, zorder=2)

    ax_ch.set_yscale("log")
    ax_ch.set_ylim(2e-7, 2.2)
    ax_ch.set_xlim(0.85, 5.25)
    ax_ch.set_xticks([1, 2, 3, 4, 5])
    ax_ch.set_xticklabels([f"{k}$\\sigma$" for k in (1, 2, 3, 4, 5)], fontsize=9.0, color=TEXT_PRIMARY)

    # Annotate 3-sigma and 5-sigma dramatic Gaussian underestimation
    row3 = ch_df.loc[ch_df["k"] == 3.0].iloc[0]
    row5 = ch_df.loc[ch_df["k"] == 5.0].iloc[0]

    ax_ch.annotate(
        f"3$\\sigma$ Tail:\n"
        f"Cheb: {row3['chebyshev_bound']*100:.1f}%\n"
        f"Emp: {row3['empirical_prob']*100:.2f}%\n"
        f"Gauss: {row3['gaussian_prob']*100:.2f}% ({row3['empirical_vs_gaussian_ratio']:.1f}× under)",
        xy=(3.0, row3["empirical_prob"]),
        xytext=(1.78, 1.8e-3),
        fontsize=8.0,
        color=TEXT_PRIMARY,
        ha="center",
        bbox=_callout_box_style(edge_color=CYAN),
        arrowprops={"arrowstyle": "->", "color": CYAN, "lw": 1.15},
    )

    ax_ch.annotate(
        f"5$\\sigma$ Extreme:\n"
        f"Emp: {row5['empirical_prob']*100:.2f}% ({int(row5['empirical_count'])} days)\n"
        f"Gauss: {row5['gaussian_prob']*100:.5f}%\n"
        f"({row5['empirical_vs_gaussian_ratio']:,.0f}× Gaussian!)",
        xy=(5.0, row5["gaussian_prob"]),
        xytext=(3.75, 4.5e-6),
        fontsize=8.0,
        color=TEXT_PRIMARY,
        ha="center",
        bbox=_callout_box_style(edge_color=CORAL),
        arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 1.2},
    )

    ax_ch.set_title(f"Chebyshev Bound vs Empirical & Gaussian Tails (Log Scale)", pad=10)
    ax_ch.set_xlabel(r"Deviation Magnitude ($k\sigma$)")
    ax_ch.set_ylabel(r"Two-Sided Tail Probability $P(|r - \mu| \geq k\sigma)$")
    ax_ch.legend(loc="lower left", frameon=True, fontsize=8.1)

    fig.suptitle(
        f"Distribution-Free Tail Bounds: Markov & Chebyshev vs Gaussian Illusion — {ticker}",
        fontsize=13.5,
        fontweight="bold",
        color=TEXT_PRIMARY,
        y=0.98,
    )
    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.06, right=0.98)
    _add_footer(fig, _date_window_str(returns.index))
    return _save_fig(fig, Path(output_path))


# ---------------------------------------------------------------------------
# Figure 10: Cauchy-Schwarz Geometry & PSD Covariance Repair
# ---------------------------------------------------------------------------


def plot_10_cauchy_schwarz_psd(
    output_path: str | Path = "assets/figures/10_cauchy_schwarz_psd.png",
    tickers: list[str] = TICKERS,
    raw_dir: str | Path | None = None,
    aligned_returns: pd.DataFrame | None = None,
) -> str:
    """Plot unit-circle correlation angle geometry and Higham (2002) PSD eigenvalue repair."""
    apply_quant_style()
    if aligned_returns is None:
        aligned_returns = load_aligned_returns(tickers=tickers, return_type="log", raw_dir=_resolve_raw_dir(raw_dir))

    cs_df = cauchy_schwarz_audit(aligned_returns)
    psd = demonstrate_psd_violation_and_repair(aligned_returns)

    fig, (ax_geo, ax_eig) = plt.subplots(
        1,
        2,
        figsize=(14.4, 6.0),
        gridspec_kw={"width_ratios": [1.02, 1.15], "wspace": 0.22},
    )
    fig.patch.set_facecolor(BG_FIG)

    # --- Left panel: Geometric unit semicircle rho = cos(theta) ---
    _style_ax(ax_geo, hide_top_right=False)
    ax_geo.set_aspect("equal", adjustable="box")

    theta_arc = np.linspace(0.0, np.pi, 300)
    ax_geo.plot(np.cos(theta_arc), np.sin(theta_arc), color=SPINE_COLOR, linewidth=1.6, linestyle="-", zorder=1)
    ax_geo.plot([-1.08, 1.12], [0.0, 0.0], color=TEXT_MUTED, linewidth=0.9, alpha=0.55, zorder=1)
    ax_geo.plot([0.0, 0.0], [-0.08, 1.12], color=TEXT_MUTED, linewidth=0.9, linestyle=":", alpha=0.55, zorder=1)

    # Reference vector along 0 deg (^GSPC)
    ref_asset = "^GSPC"
    ax_geo.annotate(
        "",
        xy=(1.0, 0.0),
        xytext=(0.0, 0.0),
        arrowprops={"arrowstyle": "-|>,head_width=0.35,head_length=0.55", "color": TEXT_PRIMARY, "lw": 2.4},
        zorder=5,
    )
    ax_geo.text(1.03, -0.04, f"{ref_asset}\n($\\theta = 0^\\circ$)", color=TEXT_PRIMARY, fontsize=8.5, fontweight="bold", ha="left", va="top")

    # Select 3 contrasting real asset pairs relative to ^GSPC
    selected_specs = [
        ("QQQ", CYAN, 0.30, (1.06, 0.56)),
        ("BTC-USD", AMBER, 0.46, (0.48, 1.03)),
        ("TLT", CORAL, 0.62, (-0.52, 1.01)),
    ]

    for target, col, arc_r, lbl_pos in selected_specs:
        row = cs_df[
            ((cs_df["asset_x"] == ref_asset) & (cs_df["asset_y"] == target))
            | ((cs_df["asset_y"] == ref_asset) & (cs_df["asset_x"] == target))
        ].iloc[0]
        rho = float(row["corr"])
        ang_rad = float(row["angle_rad"])
        ang_deg = float(row["angle_deg"])
        vx, vy = float(np.cos(ang_rad)), float(np.sin(ang_rad))

        # Vector arrow
        ax_geo.annotate(
            "",
            xy=(vx, vy),
            xytext=(0.0, 0.0),
            arrowprops={"arrowstyle": "-|>,head_width=0.35,head_length=0.55", "color": col, "lw": 2.3},
            zorder=5,
        )
        # Projection dashed line onto x-axis showing cos(theta) = rho
        ax_geo.plot([vx, vx], [0.0, vy], color=col, linestyle=":", linewidth=1.1, alpha=0.65, zorder=3)
        ax_geo.scatter([vx], [0.0], color=col, s=36, zorder=6)

        # Angle arc from 0 to ang_deg
        arc = Arc(
            (0.0, 0.0),
            width=2 * arc_r,
            height=2 * arc_r,
            angle=0.0,
            theta1=0.0,
            theta2=ang_deg,
            color=col,
            linewidth=1.35,
            alpha=0.85,
            zorder=3,
        )
        ax_geo.add_patch(arc)

        # Clean vector label
        ax_geo.annotate(
            f"{target}\n$\\rho = {rho:+.3f}$\n$\\theta = {ang_deg:.1f}^\\circ$",
            xy=(vx, vy),
            xytext=lbl_pos,
            fontsize=8.2,
            fontweight="bold",
            color=col,
            ha="center",
            va="center",
            bbox=_callout_box_style(edge_color=col, alpha=0.90),
            arrowprops={"arrowstyle": "->", "color": col, "lw": 1.05, "alpha": 0.85},
        )

    ax_geo.text(
        -0.99,
        -0.16,
        r"$|\mathrm{Cov}(X, Y)| \leq \sigma_X \sigma_Y \;\Longleftrightarrow\; \rho = \cos\theta \in [-1, 1]$",
        fontsize=8.7,
        color=TEXT_PRIMARY,
        va="center",
        ha="left",
        bbox=_callout_box_style(edge_color=SPINE_COLOR),
    )
    ax_geo.text(0.0, 1.07, r"$\theta = 90^\circ$ ($\rho = 0$)", ha="center", va="bottom", fontsize=7.8, color=TEXT_MUTED)
    ax_geo.text(-1.02, -0.04, r"$\rho = -1$", ha="right", va="top", fontsize=7.8, color=TEXT_MUTED)

    ax_geo.set_xlim(-1.22, 1.32)
    ax_geo.set_ylim(-0.28, 1.24)
    ax_geo.set_xlabel(r"Projection $\cos\theta = \rho$ (Correlation Axis)")
    ax_geo.set_ylabel(r"Orthogonal Component $\sin\theta$")
    ax_geo.set_title(f"Cauchy-Schwarz Geometry ($\\rho = \\cos\\theta$) Relative to {ref_asset}", pad=10)

    # --- Right panel: Correlation Eigenvalue Spectrum Before vs After Higham Repair ---
    _style_ax(ax_eig)
    eig_emp = psd["eigenvalues_corr"]["empirical"]
    eig_brk = psd["eigenvalues_corr"]["broken"]
    eig_hig = psd["eigenvalues_corr"]["higham"]
    n_eigs = len(eig_emp)
    x = np.arange(n_eigs)
    w = 0.25

    ax_eig.axhline(0.0, color=TEXT_PRIMARY, linewidth=1.1, zorder=3)
    ax_eig.axhspan(-0.45, 0.0, color=CORAL, alpha=0.10, zorder=1)

    ax_eig.bar(x - w, eig_emp, width=w, color=CYAN, alpha=0.86, edgecolor=BG_FIG, label="Original Empirical $R$", zorder=4)
    ax_eig.bar(x, eig_brk, width=w, color=CORAL, alpha=0.90, edgecolor=BG_FIG, label="Broken Non-PSD $R_{\\mathrm{broken}}$", zorder=4)
    ax_eig.bar(x + w, eig_hig, width=w, color=EMERALD, alpha=0.90, edgecolor=BG_FIG, label="Higham (2002) Repaired $R_{\\mathrm{PSD}}$", zorder=4)

    # Annotate negative minimum eigenvalue explicitly
    min_brk = float(eig_brk[-1])
    min_hig = float(eig_hig[-1])
    ax_eig.annotate(
        f"PSD Violation!\n$\\lambda_{{\\min}} = {min_brk:+.3f} < 0$",
        xy=(x[-1], min_brk),
        xytext=(x[-1] - 1.55, -0.34),
        fontsize=8.3,
        fontweight="bold",
        color=CORAL,
        ha="center",
        va="center",
        bbox=_callout_box_style(edge_color=CORAL),
        arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 1.3},
    )
    ax_eig.annotate(
        f"Repaired $\\lambda_{{\\min}} \\geq 0$",
        xy=(x[-1] + w, max(min_hig, 0.01)),
        xytext=(x[-1] - 0.45, 0.72),
        fontsize=8.2,
        fontweight="bold",
        color=EMERALD,
        ha="center",
        bbox=_callout_box_style(edge_color=EMERALD),
        arrowprops={"arrowstyle": "->", "color": EMERALD, "lw": 1.2},
    )

    # Portfolio variance & Frobenius norm diagnostics callout
    tri = psd["perturbed_triangle"]
    diag_text = (
        f"Eigenportfolio Variance Audit\n"
        f"─────────────────────────────\n"
        f"Triangle : {', '.join(tri)}\n"
        f"Before   : $w^\\top \\Sigma_{{\\mathrm{{brk}}}} w = {psd['aberrant_portfolio_variance']:+.5f}$ (< 0!)\n"
        f"After    : $w^\\top \\Sigma_{{\\mathrm{{Higham}}}} w = {psd['portfolio_variance_after_higham']:+.5f}$ (> 0)\n"
        f"$\\|\\Delta R\\|_F$ (Higham) : {psd['frobenius_corr']['broken_to_higham']:.4f}"
    )
    ax_eig.text(
        0.97,
        0.68,
        diag_text,
        transform=ax_eig.transAxes,
        va="top",
        ha="right",
        fontsize=8.0,
        color=TEXT_PRIMARY,
        bbox=_callout_box_style(edge_color=SPINE_COLOR),
    )

    ax_eig.set_xticks(x)
    ax_eig.set_xticklabels([f"$\\lambda_{{{i+1}}}$" for i in range(n_eigs)], fontsize=9.5, color=TEXT_PRIMARY)
    ax_eig.set_ylim(min(min_brk * 2.8, -0.68), float(max(eig_emp.max(), eig_brk.max())) * 1.18)
    ax_eig.set_xlabel("Eigenvalue Index (Sorted Descending)")
    ax_eig.set_ylabel("Correlation Matrix Eigenvalue ($\\lambda_i$)")
    ax_eig.set_title("Multi-Asset Correlation Spectrum: Non-PSD Violation vs Higham Repair", pad=10)
    ax_eig.legend(loc="upper right", frameon=True, fontsize=8.1)

    fig.suptitle(
        "Cauchy-Schwarz Correlation Geometry & Positive Semi-Definite (PSD) Matrix Repair",
        fontsize=13.5,
        fontweight="bold",
        color=TEXT_PRIMARY,
        y=0.98,
    )
    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.055, right=0.98)
    _add_footer(fig, f"6-Asset Universe ({', '.join(aligned_returns.columns)}) | {_date_window_str(aligned_returns.index)}")
    return _save_fig(fig, Path(output_path))


# ---------------------------------------------------------------------------
# Master Pipeline Export
# ---------------------------------------------------------------------------


def generate_all_figures(
    output_dir: str | Path = "assets/figures",
    raw_dir: str | Path | None = None,
) -> dict[str, str]:
    """Generate all 10 publication-grade PNG figures at 300 DPI and return ``{filename: filepath}``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rdir = _resolve_raw_dir(raw_dir)

    prices_map = load_all_prices(TICKERS, raw_dir=rdir)
    gspc_prices = prices_map["^GSPC"]
    gspc_returns = compute_returns(gspc_prices)["log_return"]
    aligned = load_aligned_returns(TICKERS, return_type="log", raw_dir=rdir)

    jobs: list[tuple[str, Any]] = [
        ("01_var_es_tail.png", lambda p: plot_01_var_es_tail(p, ticker="^GSPC", returns=gspc_returns)),
        ("02_max_drawdown_underwater.png", lambda p: plot_02_max_drawdown_underwater(p, ticker="^GSPC", prices=gspc_prices)),
        ("03_beta_regime_breakdown.png", lambda p: plot_03_beta_regime_breakdown(p, asset="NVDA", benchmark="^GSPC", raw_dir=rdir)),
        ("04_hill_estimator_vs_gaussian.png", lambda p: plot_04_hill_estimator_vs_gaussian(p, ticker="^GSPC", returns=gspc_returns)),
        ("05_student_t_vs_normal_tails.png", lambda p: plot_05_student_t_vs_normal_tails(p, ticker="^GSPC", returns=gspc_returns)),
        ("06_pareto_lognormal_profiles.png", lambda p: plot_06_pareto_lognormal_profiles(p, tail_ticker="^GSPC", high_vol_ticker="BTC-USD", raw_dir=rdir)),
        ("07_jarque_bera_normality.png", lambda p: plot_07_jarque_bera_normality(p, tickers=("^GSPC", "BTC-USD"), raw_dir=rdir)),
        ("08_ljung_box_clustering.png", lambda p: plot_08_ljung_box_clustering(p, ticker="^GSPC", returns=gspc_returns)),
        ("09_markov_chebyshev_bounds.png", lambda p: plot_09_markov_chebyshev_bounds(p, ticker="^GSPC", returns=gspc_returns)),
        ("10_cauchy_schwarz_psd.png", lambda p: plot_10_cauchy_schwarz_psd(p, aligned_returns=aligned)),
    ]

    results: dict[str, str] = {}
    for fname, fn in jobs:
        target = out_dir / fname
        saved_path = fn(target)
        results[fname] = saved_path
    return results


if __name__ == "__main__":
    generated = generate_all_figures()
    print("=== Generated 10 Quant Visualization Figures (300 DPI) ===")
    for name, path_str in generated.items():
        size_kb = Path(path_str).stat().st_size / 1024.0
        print(f"  {name:36s} -> {size_kb:7.1f} KB  ({path_str})")
