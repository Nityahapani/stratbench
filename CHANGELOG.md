# Changelog

All notable changes to StratBench are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning follows [Semantic Versioning](https://semver.org/).

---

## [0.4.0] — 2024-XX-XX — Analysis Modules Release

Five new decomposition modules that transform StratBench from a benchmarking
tool into a full strategy analysis platform. All modules have full test coverage
(60 new tests) and are validated on GARCH(1,1) calibrated real-world data.

### New: `stratbench.analysis` subpackage

#### `analysis.rolling` — `RollingAnalyser`
Time-varying rolling metrics over a configurable lookback window.

The critical insight: full-period metrics collapse temporal variation into a
scalar. A Sharpe of 1.0 over 5 years may have been 2.0 for the first 3 years
and -0.5 for the last 2 — a decay signal invisible in the aggregate.

`RollingAnalyser.compute()` produces a time-indexed `pd.DataFrame` of:
- Rolling Sharpe, Sortino, annualised return, annualised volatility
- Rolling max drawdown, CVaR(95%), skewness, excess kurtosis, win rate
- Rolling beta and correlation (when benchmark series is provided)

All windows expand from period 1 so output length always equals input length.
Includes a 4-5 panel matplotlib dashboard and a `.summary()` method.

```python
from stratbench.analysis import RollingAnalyser
ra = RollingAnalyser(returns, window=63, benchmark_returns=spy).compute()
ra.plot()
print(ra.summary())
```

#### `analysis.drawdown_decomp` — Full Drawdown Decomposition
MDD as a scalar is incomplete. The full episode table, Ulcer Index, and Martin
Ratio give a complete picture of how deep, how long, and how often.

Functions:
- `drawdown_episodes(returns)` → `pd.DataFrame` with one row per contiguous
  underwater episode: start, trough_date, end, depth, duration, time_to_trough,
  recovery_time. Sorted worst-first.
- `ulcer_index(returns)` → RMS of the drawdown series (Martin 1987). Penalises
  depth × duration — a -20% drawdown for 500 days is √500 ≈ 22× worse than one
  that briefly touches -20% for 1 day.
- `pain_index(returns)` → mean absolute drawdown (linear version of Ulcer Index).
- `martin_ratio(returns)` → (CAGR - rf) / Ulcer Index. Risk-adjusted return that
  accounts for drawdown severity and persistence.
- `drawdown_summary(returns)` → combined dict with top-N episode table + all scalars.
- `plot_drawdown_decomp(returns)` → two-panel chart: underwater curve with
  highlighted episodes + episode bar chart. Optional regime shading.

#### `analysis.attribution` — Brinson-Hood-Beebower Return Attribution
Decomposes active return into allocation (regime timing) and selection
(within-regime skill) using the BHB (1986) framework.

A strategy can beat its benchmark for two entirely different reasons:
1. **Allocation effect**: it happened to run during bull regimes more.
2. **Selection effect**: it genuinely outperformed within each regime.

`regime_attribution(strategy, benchmark, strategy_labels, benchmark_labels)`
returns a `pd.DataFrame` with per-regime and total rows:
- allocation_effect, selection_effect, interaction_effect, total_active_contribution

**BHB identity validated to machine precision** (residual < 1e-10):
`allocation + selection + interaction == total_active_contribution`

```python
from stratbench.analysis import regime_attribution, print_attribution
df = regime_attribution(qqq, spy, qqq_labels, spy_labels, name_map)
print_attribution(df)
```

#### `analysis.factor_exposure` — Multi-Factor OLS with Newey-West HAC
Multi-factor regression against a configurable factor matrix, with
heteroskedasticity and autocorrelation consistent (HAC) standard errors.

Single-factor alpha/beta systematically overstates alpha for strategies with
implicit exposures to size, value, momentum, or volatility. A "long small-cap
momentum" strategy appears high-alpha vs. market but most of that alpha
disappears in a Fama-French regression.

`factor_regression(returns, factors)` returns:
- `alpha_ann` (float): annualised alpha with linear scaling (not compounded)
- `alpha_se`, `alpha_tstat`, `alpha_pvalue`: HAC-robust inference on alpha
- `betas`, `beta_se`, `beta_tstat`, `beta_pvalue`: per-factor exposure inference
- `r_squared`, `adj_r_squared`: goodness of fit
- `information_ratio_residual`: alpha / residual_vol (skill vs active risk taken)
- `residuals`: regression residuals for further analysis

Newey-West (1987) standard errors with data-driven bandwidth
`floor(4 * (n/100)^(2/9))` are robust to both heteroskedasticity and
autocorrelation in regression residuals.

`build_synthetic_factors(market_returns)` constructs MKT, MOM, LV, HB factor
proxies for testing when real Fama-French data is unavailable.

```python
from stratbench.analysis import factor_regression, build_synthetic_factors
factors = build_synthetic_factors(spy_returns)
result  = factor_regression(qqq_returns, factors, periods_per_year=252)
print_factor_results(result)
```

#### `analysis.significance` — Statistical Significance Tests
Five formal tests that answer "is this result real or noise?"

1. **`sharpe_significance(returns)`** — Jobson & Korkie (1981) test, H0: SR=0.
   Corrected for non-normality (skewness/kurtosis) and autocorrelation (Lo 2002).
   Returns t-statistic, one- and two-sided p-values, effective sample size.

2. **`compare_sharpe_ratios(returns_a, returns_b)`** — Pairwise Sharpe test,
   H0: SR_a = SR_b. Uses circular block bootstrap (n_bootstrap=1000 default)
   accounting for correlation between the two series. Returns one-sided p-value
   (H1: SR_a > SR_b), two-sided p-value, and 95% CI for (SR_a − SR_b).

3. **`jarque_bera_test(returns)`** — H0: Gaussian distribution. Rejection justifies
   CVaR/CF-VaR over VaR and Lo-corrected Sharpe. Returns JB statistic,
   p-value, skewness, excess kurtosis, rejection indicators at 1%/5%.

4. **`ljung_box_test(returns, max_lag=10)`** — H0: no autocorrelation up to lag k.
   Rejection justifies block bootstrap over IID bootstrap and Lo(2002) Sharpe.
   Returns Q statistic, p-value, per-lag autocorrelation list.

5. **`runs_test(returns)`** — H0: return signs are iid. Diagnoses trending
   (fewer runs than expected) vs mean-reverting (more runs) structure.
   Returns z-statistic, p-value, direction classification.

`full_significance_report(returns)` runs all four distributional tests at once.
`print_significance_report(report)` renders a formatted terminal summary.

---

## [0.3.0] — 2024-XX-XX — Accuracy & Completeness Release

### Bug fixes

- **Lo (2002) Sharpe correction inverted**: previous formula multiplied by
  `sqrt(adj_factor)` instead of dividing. Positive ρ now correctly reduces
  annualised Sharpe. Validated: AR(1) φ=0.5 → 29% reduction.
- **Calmar boundary off-by-one**: `>` changed to `>=` so exactly-window-length
  series uses trailing window correctly.
- **`_drawdown_series` total ruin**: fixed running-max anchoring to initial
  wealth=1 so -100% return gives DD ≈ -1.0 (was 0.0).
- **`annualised_return` overflow**: replaced `np.cumprod` with log-sum.
  `annualised_return(np.full(10_000, 0.10), 252)` returns finite 26.97B
  where cumprod overflows to inf.

### New metrics

`cornish_fisher_var`, `information_ratio`, `treynor_ratio`, `regime_sojourn_times`

### Bootstrap improvement

Block length updated from `n^(1/3)` to `1.75 × n^(1/3)` per Politis & White
(2004). Explicit handling of `inf` profit_factor bootstrap samples.

---

## [0.2.0] — 2024-XX-XX — Scientific Accuracy Release

### Bug fixes

- Sortino ratio denominator corrected to semi-deviation over all periods
- Alpha annualisation changed from geometric to linear scaling
- Calmar changed to 36-month trailing window

### New metrics

CVaR, Omega ratio, skewness, excess kurtosis, tail ratio, drawdown duration,
drawdown episodes, average recovery, Cornish-Fisher VaR

### Model improvements

HMM feature standardisation, multi-start EM, vectorised feature engineering,
circular block bootstrap replacing IID bootstrap

---

## [0.1.0] — 2024-01-01

Initial release. Benchmark, ComparisonSuite, RegimeDetector, core metrics,
CLI, full test suite.
