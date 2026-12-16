# Tail Risk Engine

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Tests 12/12 Passing](https://img.shields.io/badge/pytest-12%2F12%20passing-00C853?style=flat-square&logo=pytest&logoColor=white)
![Streamlit Dashboard](https://img.shields.io/badge/Streamlit-Interactive%20Dashboard-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Domain](https://img.shields.io/badge/Domain-Quantitative%20Risk%20Management-00E5FF?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-8B949E?style=flat-square)

**A quantitative finance research engine and interactive risk dashboard auditing where Gaussian market assumptions break down across equities, fixed income, and crypto over a 10-year daily sample (`2016-12-16` to `2026-12-16`).**

---

## Executive Summary

Standard textbook risk management relies on the Gaussian i.i.d. return assumption—where tail probabilities decay exponentially ($e^{-z^2/2}$), correlations stay static, and sample covariance matrices are always well-behaved. Across a 10-year multi-asset universe (`^GSPC`, `^FCHI`, `QQQ`, `NVDA`, `BTC-USD`, `TLT`), **the Gaussian model fails catastrophically in the exact regime where risk capital is needed most**:

- **Massive Hidden Tail Risk**: On the S&P 500 (`^GSPC`), Extreme Value Theory via the Hill power-law estimator ($\hat{\alpha} = 2.49, k^* = 84$) exposes a **+27.8% Hidden Tail Risk Gap** at 99.0% daily VaR (`3.38%` Hill vs `2.65%` Gaussian) that widens to **+52.1%** at 99.5% daily VaR (`4.46%` Hill vs `2.94%` Gaussian). Empirical 99% Expected Shortfall (`4.95%`) exceeds Gaussian ES (`3.04%`) by **+62.9%**.
- **6,944× Crash-Frequency Collapse**: Over `2,512` trading days, `^GSPC` experienced **10 daily moves exceeding $5\sigma$** (`0.40%` empirical frequency)—occurring **6,944× more often** than the Gaussian prediction (`0.000057%`). Maximum-likelihood Student-$t$ fitting places `^GSPC` at $\hat{\nu} = 2.62$ and `BTC-USD` at $\hat{\nu} = 2.34$—both inside the $2 < \nu \le 4$ **infinite-kurtosis** regime ($\Delta\text{AIC} = -897.4$ and $-1,014.0$ over the Normal distribution).
- **Path-Dependent Drawdowns & Volatility Drag**: High volatility compounds asymmetrically. `BTC-USD` ($\sigma_{\text{ann}} = 56.2\%$) suffered an **-83.4% Maximum Drawdown** (`1,080` days to recover) and exhibits a **+17.1% theoretical annualized volatility drag wedge** ($e^{\sigma^2/2} - 1$) between arithmetic mean and typical median wealth. Even long-duration US Treasuries (`TLT`)—conventionally treated as a safe haven—experienced a **-48.4% Maximum Drawdown** that remains **unrecovered after 1,600 trading days underwater**.
- **Covariance Matrix Fragility & PSD Repair**: Manually stressing or combining asynchronous correlation estimates (e.g., an inconsistent shock on the `{NVDA, QQQ, BTC-USD}` triangle) breaks Positive Semi-Definiteness ($\lambda_{\min}(R) = -0.232$) and produces an **impossible negative portfolio variance (`-0.00662`)**. Higham's (2002) alternating-projections algorithm restores mathematical validity ($\lambda_{\min} \ge 0$, repaired variance `+0.00082`) with minimal Frobenius distortion ($\|\Delta R\|_F = 0.2883$).

---

## Empirical Summary Table (6-Asset Universe, 10 Years Daily Data)

All metrics below are computed directly from daily log-returns over `2016-12-16` through `2026-12-16` (`2,512`–`2,558` trading days for equities/bonds; `3,652` calendar days for 24/7 `BTC-USD`), exported reproducibly to [`data/processed/results_summary.json`](data/processed/results_summary.json).

| Asset | Obs ($N$) | Ann. Vol ($\sigma$) | Gauss VaR 99% | Emp VaR 99% | Hill VaR 99% (Gap vs Gauss) | Emp ES 99% | Max Drawdown (Status) | Beta vs `^GSPC` (Full / Stress) | Student-$t$ $\hat{\nu}$ | Hill $\hat{\alpha}$ | JB Excess Kurtosis |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`^GSPC`** | 2,512 | 18.36% | 2.65% | 3.42% | 3.38% (`+27.8%`) | 4.95% | `-33.9%` (Rec. 103d) | `1.00` / `1.00` | 2.62 | 2.49 | +15.98 |
| **`^FCHI`** | 2,558 | 17.46% | 2.54% | 3.39% | 3.13% (`+23.5%`) | 4.76% | `-38.6%` (Rec. 267d) | `0.51` / `0.78` | 3.24 | 2.32 | +14.24 |
| **`QQQ`** | 2,512 | 23.07% | 3.31% | 4.11% | 4.07% (`+22.8%`) | 5.52% | `-35.1%` (Rec. 278d) | `1.17` / `0.91` | 3.02 | 3.47 | +7.24 |
| **`NVDA`** | 2,512 | 50.39% | 7.23% | 8.10% | 8.25% (`+14.1%`) | 11.13% | `-66.3%` (Rec. 153d) | `1.87` / `1.29` | 4.09 | 3.87 | +6.58 |
| **`BTC-USD`** | 3,652 | 56.24% | 8.13% | 10.52% | 9.93% (`+22.0%`) | 14.05% | `-83.4%` (Rec. 716d) | `0.97` / `1.41` | 2.34 | 2.77 | +12.05 |
| **`TLT`** | 2,512 | 14.76% | 2.17% | 2.32% | 2.31% (`+6.7%`) | 3.08% | `-48.4%` (**Unrec. 1,600d**) | `-0.12` / `-0.25` | 5.57 | 3.83 | +5.17 |

> **Notes**: Annualized volatility uses the standard $\sqrt{252}$ trading-day scaling convention across all assets for direct cross-asset comparability. Stress beta is estimated via OLS conditioned on the bottom 5% benchmark daily return regime ($r_{\text{GSPC}} \le -1.72\%$). All six assets reject Jarque-Bera normality with $p < 10^{-16}$.

---

## Visual Research Gallery

All 10 figures are generated deterministically at 300 DPI by [`src/plotting.py`](src/plotting.py) directly from live market data and verified against [`data/processed/results_summary.json`](data/processed/results_summary.json).

### 01. Value at Risk (VaR) & Expected Shortfall (ES / CVaR)

![Value at Risk and Expected Shortfall Left-Tail Anatomy](assets/figures/01_var_es_tail.png)

On `^GSPC` (`N = 2,512`), the Gaussian 99% daily VaR (`2.65%`) understates Empirical 99% VaR (`3.42%`) by **+29.4%**, while Gaussian 99% Expected Shortfall (`3.04%`) understates Empirical 99% ES (`4.95%`) by **+62.9%** (with MLE Student-$t$ $\hat{\nu}=2.62$ estimating `3.20%` VaR and `5.34%` ES). The empirical ES-to-VaR severity ratio reaches **1.45×** versus the Gaussian's structurally thin **1.15×**, as the Normal density vanishes completely well before the worst observed single-day crash of **-12.77%**.

### 02. Maximum Drawdown & Underwater Duration

![Maximum Drawdown and Underwater Curve](assets/figures/02_max_drawdown_underwater.png)

`^GSPC` recorded its deepest peak-to-trough loss during the COVID-19 liquidity shock: a **-33.9% Maximum Drawdown** from `3,386.15` (`2020-02-19`) to `2,237.40` (`2020-03-23`) in just **23 trading days** (`33` calendar days), followed by a V-shaped recovery on `2020-08-18` after **103 trading days** (`126` trading days total). By contrast, the 2022–2024 rate-hike bear market produced a shallower trough yet inflicted the **longest underwater spell of 513 trading days** (`746` calendar days, `2022-01-03` to `2024-01-19`)—demonstrating why drawdown depth alone misses multi-year capital stagnation.

### 03. CAPM Beta Regime Breakdown & Time-Varying Systematic Risk

![Beta Regime Breakdown and Rolling Systematic Exposure](assets/figures/03_beta_regime_breakdown.png)

`NVDA`'s systematic exposure to `^GSPC` is highly non-stationary: full-sample OLS gives $\beta = 1.87$ ($\rho = 0.68$), normal market days ($r_m > -1.72\%$, $n = 2,386$) yield $\beta = 1.96$ ($\rho = 0.61$), while tail-stress days ($r_m \le q_{0.05} = -1.72\%$, $n = 126$) shift the local slope to $\beta = 1.29$ ($\rho = 0.62$) accompanied by a severe negative daily intercept ($\alpha = -1.53\%$). Over the 10-year window, 60-day rolling $\hat{\beta}_t$ swings from **0.41 to 3.34** (mean `2.06`; 252-day range `1.31`–`2.92`), while crisis correlations spike sharply to **$\rho = 0.90$** during COVID-19 ($\beta = 1.33$) and **$\rho = 0.85$** during the 2022 Bear Market ($\beta = 2.21$).

### 04. Hill Tail-Index Estimator vs Gaussian VaR (Hidden Tail Risk Gap)

![Hill Tail-Index Estimator and Hidden Tail Risk Gap](assets/figures/04_hill_estimator_vs_gaussian.png)

Evaluating the Hill estimator across upper-tail loss order statistics on `^GSPC` reveals a stable plateau over $k \in [34, 114]$, selecting an optimal **$k^* = 84$** (loss threshold $u = 2.08\%$) with tail index **$\hat{\alpha}(k^*) = 2.49 \pm 0.27$** (95% CI `[1.96, 3.03]`), placing U.S. equities firmly in the $2 < \alpha \le 4$ infinite-kurtosis power-law regime. Extrapolating extreme quantiles via the Hill/Pareto tail closely tracks Empirical VaR (`3.38%` vs `3.42%` at 99.0%; `4.46%` vs `4.29%` at 99.5%) while exposing a **Hidden Tail Risk Gap** over Gaussian VaR (`2.65%` and `2.94%`) of **+27.8%** at 99.0% and **+52.1%** at 99.5%.

### 05. Student-$t$ MLE vs Gaussian Tails (Log-Density & Dual QQ-Plot)

![Student-t vs Normal Tails and Dual QQ-Plot](assets/figures/05_student_t_vs_normal_tails.png)

Maximum-likelihood estimation of a Student-$t$ distribution on `^GSPC` returns yields **$\hat{\nu} = 2.62$** ($\hat{\mu} = +0.094\%$, $\hat{s} = 0.642\%$), overwhelmingly outperforming the Gaussian null with **$\Delta\text{AIC} = -897.4$** and likelihood-ratio statistic **$\text{LR} = 899.4$** ($p = 1.32 \times 10^{-197}$). On the log-density scale, the fitted Student-$t$ assigns **105,058× more probability density at $-6\sigma$** than the Normal distribution; on the standardized QQ-plot, the Normal benchmark predicts a worst-case 10-year shock of `-3.5σ` whereas the actual empirical left tail plunged to **`-11.1σ`**.

### 06. Pareto Power-Law Survival & Lognormal Volatility Drag

![Pareto Power-Law Survival and Lognormal Volatility Drag](assets/figures/06_pareto_lognormal_profiles.png)

In the left panel, `^GSPC` empirical conditional exceedances above $x_m = 2.08\%$ ($k = 84$) trace a linear power-law slope on log-log axes matching the fitted Pareto survival curve ($\hat{\alpha} = 2.49$), while the conditional Gaussian survival curve collapses vertically past `4%`. In the right panel, compounding 1-year gross return multiples ($S_T / S_0$) for high-volatility `BTC-USD` ($\sigma_H = 56.2\%$) produces pronounced lognormal right-skewness—**Mode `0.96×` < Median `1.32×` < Mean `1.54×`**—creating a **+17.1% theoretical volatility drag wedge** ($e^{\sigma_H^2/2} - 1$, versus just `+1.70%` for `^GSPC` at $\sigma_H = 18.4\%$; empirically `+35.4%` across 3,401 rolling 1-year windows).

### 07. Jarque-Bera Normality Audit (`^GSPC` vs `BTC-USD`)

![Jarque-Bera Normality Rejection Audit](assets/figures/07_jarque_bera_normality.png)

Both traditional equities and digital assets decisively reject Gaussianity under the Jarque-Bera test ($p < 10^{-16}$): `^GSPC` (`N = 2,512`) records skewness **$S = -0.661$**, excess kurtosis **$K - 3 = +15.98$**, and **$JB = 26,898.3$**, while `BTC-USD` (`N = 3,652`) records **$S = -0.654$**, **$K - 3 = +12.05$**, and **$JB = 22,368.5$**. Both histograms exhibit the classic dual departure from normality—sharply peaked leptokurtic centers paired with severe negative crash tails (`-12.77%` worst day on `^GSPC`; `-46.47%` on `BTC-USD`).

### 08. Ljung-Box Diagnostics & Volatility Clustering (ARCH/GARCH Effects)

![Ljung-Box Portmanteau Diagnostics and Volatility Clustering](assets/figures/08_ljung_box_clustering.png)

For `^GSPC`, raw daily log-returns $r_t$ show modest, sign-alternating linear autocorrelations ($\max |\hat{\rho}_k| = 0.143$, Ljung-Box $Q(10) = 237.9$, $Q(20) = 285.8$, $p = 6.24 \times 10^{-49}$), driven primarily by short-lived crisis reversals. Squared returns $r_t^2$, however, exhibit massive, strictly positive autocorrelation across all 20 lags ($\hat{\rho}_1 = 0.45$, $\hat{\rho}_2 = 0.47$, $Q(10) = 2,668.1$, **$Q(20) = 3,090.4$**, $p < 10^{-16}$)—a **10.8× surge** in $Q(20)$ that proves persistent volatility clustering and invalidates constant-variance i.i.d. risk models.

### 09. Distribution-Free Tail Bounds: Markov & Chebyshev vs Gaussian Illusion

![Markov and Chebyshev Distribution-Free Bounds](assets/figures/09_markov_chebyshev_bounds.png)

Applied to non-negative `^GSPC` daily losses $X = \max(-r_t, 0)$ ($\mathbb{E}[X] = 0.351\%$), Markov's inequality holds with 100% reliability across every loss threshold (e.g., capping $P(X \ge 2.0\%) \le 17.5\%$ vs `3.62%` empirical, and $P(X \ge 5.0\%) \le 7.0\%$ vs `0.28%` empirical). On the log-scale Chebyshev comparison, $1/k^2$ bounds (`11.1%` at $3\sigma$, `4.0%` at $5\sigma$) never fail, whereas the Gaussian curve collapses beneath reality: `^GSPC` experienced **38 days $\ge 3\sigma$** (`1.51%`, **5.6×** Gaussian), **17 days $\ge 4\sigma$** (**106.8×** Gaussian), and **10 days $\ge 5\sigma$** (`0.40%`, **6,944×** Gaussian).

### 10. Cauchy-Schwarz Geometry & Higham (2002) PSD Matrix Repair

![Cauchy-Schwarz Correlation Geometry and Higham PSD Repair](assets/figures/10_cauchy_schwarz_psd.png)

Across all 15 asset pairs (`N = 2,488` aligned trading days), Cauchy-Schwarz holds strictly ($|\text{Cov}(X,Y)| \le \sigma_X\sigma_Y$, $\rho = \cos\theta \in [-1, 1]$): relative to `^GSPC` ($\theta = 0^\circ$), `QQQ` is nearly collinear ($\rho = +0.932, \theta = 21.2^\circ$), `BTC-USD` sits at an acute angle ($\rho = +0.294, \theta = 72.9^\circ$), and `TLT` is obtuse ($\rho = -0.145, \theta = 98.3^\circ$). Introducing an inconsistent `+0.35` stress shock on the `{NVDA, QQQ, BTC-USD}` correlation triangle breaks Positive Semi-Definiteness, driving $\lambda_{\min}(R_{\text{broken}}) = -0.232$ ($\lambda_{\min}(\Sigma_{\text{broken}}) = -0.0218$) and yielding an impossible negative eigenportfolio variance of **$w^\top \Sigma_{\text{broken}} w = -0.00662$**; Higham's (2002) alternating-projections algorithm restores $\lambda_{\min} \ge 0$ with unit diagonal and positive portfolio variance **`+0.00082`** at lower Frobenius distortion ($\|\Delta R\|_F = 0.2883$) than naive spectral clipping (`0.4006`).

---

## Model Assumptions & Limitations

No quantitative risk metric is universally valid. Every tool implemented in `tail-risk-engine` rests on explicit mathematical assumptions whose failure modes must be understood before deploying it to capital allocation or stress testing:

1. **Value at Risk (VaR)**:
   - *Tail-severity blindness*: VaR reports only a single quantile threshold and says nothing about how catastrophic losses become once that threshold is breached—a portfolio facing a 3.5% tail loss and one facing a 30% wipeout can share the exact same 99% VaR.
   - *Non-coherence*: VaR violates **sub-additivity** ($\text{VaR}(X + Y) \le \text{VaR}(X) + \text{VaR}(Y)$ can fail for skewed, heavy-tailed, or option-like payoffs), meaning it can paradoxically penalize diversification and fails the Artzner et al. (1999) axioms of a coherent risk measure.

2. **Expected Shortfall (ES / CVaR)**:
   - *Non-elicitability & backtesting friction*: Although ES is coherent and captures conditional tail severity, it is **not standalone elicitable** (no strictly consistent scoring function exists for ES alone; it is only *jointly* elicitable alongside VaR per Fissler & Ziegel, 2016), complicating regulatory backtesting relative to VaR exceedance counts.
   - *Extreme estimation variance*: Because ES averages strictly beyond the $\alpha$-quantile, finite-sample estimation relies on very few extreme observations (e.g., only ~25 tail days at 99% over a 10-year equity history), making non-parametric ES noisy and highly sensitive to a single crisis print.

3. **Maximum Drawdown (MDD)**:
   - *Single-episode path dependence*: MDD is determined entirely by one historical peak-to-trough sequence and ignores the frequency, clustering, and duration of all other drawdowns. Pairing MDD with underwater duration is essential—for instance, `^GSPC`'s 2020 crash was deeper (`-33.9%`) but recovered in `103` trading days, whereas 2022–2024 kept investors underwater for `513` trading days.
   - *Upward sample-length bias*: Expected MDD is monotonically non-decreasing with observation horizon $T$, making raw MDD comparisons across assets with different sample lengths or trading calendars (e.g., 252-day equities vs 365-day crypto) structurally biased unless normalized.

4. **CAPM Beta & Static Correlation**:
   - *Linearity and symmetry*: Pearson correlation and OLS beta measure only linear co-movement and average upside and downside regimes together, masking asymmetric crash dependence (tail co-exceedances).
   - *Regime instability*: During systemic liquidity crises, correlations compress toward $1$ and betas shift violently (diversification disappears right when needed most). Even traditional hedges invert across macro regimes—`TLT` provided negative beta during COVID-19 ($\beta = -0.30, \rho = -0.50$) but lost its hedge property during the 2022 inflation shock ($\beta = +0.02, \rho = +0.03$).

5. **Jarque-Bera Normality Test**:
   - *Asymptotic overpower in large samples*: Because $JB = \frac{T}{6}\left(S^2 + \frac{(K - 3)^2}{4}\right)$ scales linearly with sample size $T$, on long financial time series ($T > 2,000$) the test rejects $H_0$ even for economically trivial departures from normality. Practitioners must evaluate **economic magnitude** (Skewness $S$, Excess Kurtosis $K - 3$, and QQ-plot tail alignment) rather than raw $p$-values alone.

6. **Ljung-Box Portmanteau Test**:
   - *Degrees-of-freedom bias on model residuals*: The standard $\chi^2(h)$ null assumes raw i.i.d. white noise. When applied to fitted ARMA or GARCH **residuals** rather than raw returns, degrees of freedom must be reduced ($h - p - q$) or the test becomes severely undersized and misses remaining serial dependence.
   - *Heteroskedasticity distortion*: In the presence of strong conditional heteroskedasticity (ARCH/GARCH effects), the asymptotic variance of sample return autocorrelations exceeds $1/T$, causing raw-return Ljung-Box $Q$-statistics to over-reject linear unpredictability even when conditional means are zero.

7. **Markov & Chebyshev Inequalities**:
   - *Extreme conservatism*: Both inequalities hold universally with zero distributional assumptions (requiring only finiteness of $\mathbb{E}[X]$ or $\text{Var}(X)$), but they are **far too loose** for day-to-day capital allocation or margining—for example, Chebyshev yields an `11.1%` upper bound at $3\sigma$ versus `1.51%` empirical frequency on `^GSPC`. They should be treated as distribution-free sanity upper bounds rather than tight risk estimators.

8. **Hill Tail-Index Estimator**:
   - *Severe bias–variance trade-off in $k$*: Selecting too few order statistics $k$ causes $\text{SE}(\hat{\alpha}) \approx \hat{\alpha}/\sqrt{k}$ to explode; selecting too many $k$ pulls non-Pareto body observations into the tail and systematically biases $\hat{\alpha}$.
   - *Pure power-law assumption*: Hill assumes regular variation / pure Pareto tail decay above threshold $u$ and requires explicit visual or algorithmic stability-plateau diagnostics (the Hill plot) before extrapolating high-confidence VaR.

9. **Static Student-$t$ MLE & PSD Matrix Repair**:
   - *Missing dynamics and tail asymmetry*: An i.i.d. Student-$t$ captures unconditional leptokurtosis but ignores time-varying conditional volatility $\sigma_t$ (requiring GARCH-filtered innovations) and enforces symmetric left/right tails even though financial crash tails are systematically heavier than rally tails (requiring skewed-$t$ or asymmetric EVT).
   - *Mathematical validity $\neq$ statistical accuracy*: Higham (2002) PSD projection guarantees a valid covariance matrix ($\lambda_{\min} \ge 0$, positive portfolio variances) for optimizers and Monte Carlo Cholesky decompositions, but it does **not** eliminate sample estimation noise or regime shifts. Production risk systems should combine PSD repair with covariance shrinkage (e.g., Ledoit-Wolf) or statistical/fundamental factor models.

---

## Repository Architecture & Reproducible Quickstart

### Directory Structure

```text
tail-risk-engine/
├── app/
│   └── streamlit_app.py              # 5-tab interactive Streamlit quantitative risk dashboard
├── assets/
│   └── figures/                      # 10 publication-grade 300 DPI dark-theme PNG figures
│       ├── 01_var_es_tail.png
│       ├── 02_max_drawdown_underwater.png
│       ├── 03_beta_regime_breakdown.png
│       ├── 04_hill_estimator_vs_gaussian.png
│       ├── 05_student_t_vs_normal_tails.png
│       ├── 06_pareto_lognormal_profiles.png
│       ├── 07_jarque_bera_normality.png
│       ├── 08_ljung_box_clustering.png
│       ├── 09_markov_chebyshev_bounds.png
│       └── 10_cauchy_schwarz_psd.png
├── data/
│   ├── raw/                          # Cached 10-year Yahoo Finance CSVs (6 assets)
│   └── processed/
│       └── results_summary.json      # Canonical numerical output of the full pipeline
├── scripts/
│   └── run_all.py                    # End-to-end data refresh, analytics export & figure generation
├── src/
│   ├── __init__.py
│   ├── data_loader.py                # Yahoo Finance ingestion, cleaning, alignment & log-returns
│   ├── risk_metrics.py               # Historical/Gaussian/Student-t VaR & ES, MDD, regime/rolling Beta
│   ├── distributions.py              # Student-t MLE, QQ diagnostics, Hill EVT, Pareto & Lognormal drag
│   ├── diagnostics.py                # Jarque-Bera, Ljung-Box, Markov/Chebyshev, Cauchy-Schwarz & Higham PSD
│   └── plotting.py                   # 10 dark-theme research figures (300 DPI Matplotlib)
├── tests/
│   └── test_engine.py                # 12 deterministic unit & integration invariant tests
├── requirements.txt
└── README.md
```

### Reproducible Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -v
python scripts/run_all.py
streamlit run app/streamlit_app.py
```

- `pytest -v` executes all **12 mathematical invariant tests** (ES $\ge$ VaR coherence, MDD bounds & unrecovered handling, Cauchy-Schwarz & Higham PSD repair, Markov/Chebyshev non-violation, Student-$t \to$ Gaussian convergence, exact parity with `scipy.stats.jarque_bera` and `statsmodels.acorr_ljungbox`, synthetic Pareto Hill recovery, Lognormal mean/median identity, and Beta regime consistency).
- `python scripts/run_all.py` recomputes the entire multi-asset analytical suite, regenerates [`data/processed/results_summary.json`](data/processed/results_summary.json), and renders all 10 high-resolution figures into [`assets/figures/`](assets/figures/).
- `streamlit run app/streamlit_app.py` launches the interactive multi-tab quantitative dashboard with live asset selectors, confidence sliders, interactive Hill $k$-threshold exploration, and live covariance stress-perturbation + Higham PSD repair.
