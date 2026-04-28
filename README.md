# StratBench

**Regime-aware algorithmic strategy benchmarking and analysis for quant teams.**

[![CI](https://github.com/your-org/stratbench/actions/workflows/ci.yml/badge.svg)](https://github.com/your-org/stratbench/actions)
[![PyPI](https://img.shields.io/pypi/v/stratbench)](https://pypi.org/project/stratbench/)
[![Python](https://img.shields.io/pypi/pyversions/stratbench)](https://pypi.org/project/stratbench/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-218%20passing-brightgreen)](tests/)

---

Most backtesting tools give you a single Sharpe ratio. StratBench gives you
a complete picture: per-regime performance, time-varying metrics, drawdown
episodes, factor exposures, formal significance tests, and return attribution.
Every metric is implemented to its correct mathematical definition and validated
against theoretical closed forms.

---

## Installation

```bash
pip install stratbench
```

Requires Python ≥ 3.10.

---

## Quickstart

### Single strategy

```python
from stratbench import Benchmark

bench = (
    Benchmark(returns, strategy_name="My Strategy")
    .detect_regimes(n_regimes=3)
    .score(n_bootstrap=1000)
)
bench.report()        # terminal scorecard with 95% CI per metric
bench.plot()          # equity curve, drawdown, distribution, rolling Sharpe
bench.export("out/")  # CSVs + PNGs
```

### Multi-strategy comparison

```python
from stratbench import ComparisonSuite

suite = ComparisonSuite(n_regimes=3, n_bootstrap=1000)
suite.add("Momentum", momentum_returns)
suite.add("Mean Rev", meanrev_returns)
suite.add("ML Alpha", ml_returns)
suite.run()
suite.compare()       # regime-adjusted comparison table
suite.plot_heatmap()  # strategy × regime Sharpe heatmap
```

### CLI

```bash
stratbench run --input returns.csv --name "My Strategy" --regimes 3 --output results/

stratbench compare \
  --inputs momentum.csv --inputs mean_rev.csv --inputs ml_alpha.csv \
  --names Momentum --names MeanRev --names ML \
  --regimes 3 --output comparison/
```

---

## Analysis Modules (`stratbench.analysis`)

Five decomposition modules for deep strategy understanding.

### Rolling Metrics

```python
from stratbench.analysis import RollingAnalyser

ra = RollingAnalyser(returns, window=63, benchmark_returns=spy).compute()
ra.plot()          # 5-panel dashboard: Sharpe, return/vol, MDD, skew/kurt, beta
ra.summary()       # mean/std/min/max per metric
```

Computes rolling Sharpe, Sortino, return, volatility, MDD, CVaR, skewness,
kurtosis, win rate, and (optionally) beta + correlation. Output length always
equals input length — expanding window for the first `window-1` periods.

### Drawdown Decomposition

```python
from stratbench.analysis import drawdown_summary, ulcer_index, martin_ratio

ds = drawdown_summary(returns, top_n=10)
print(ds["episodes"])      # full episode table: depth, duration, recovery
print(ds["ulcer_index"])   # RMS of drawdown series — penalises depth × duration
print(ds["martin_ratio"])  # CAGR / Ulcer Index
```

The Ulcer Index (Martin 1987) is the correct measure of drawdown severity: a
strategy that is -20% underwater for 500 days has a UI that is √500 ≈ 22×
worse than one that briefly touches -20% for 1 day.

### Return Attribution (BHB)

```python
from stratbench.analysis import regime_attribution, print_attribution

df = regime_attribution(
    strategy_returns, benchmark_returns,
    strategy_regime_labels, benchmark_regime_labels,
    name_map=name_map, periods_per_year=252,
)
print_attribution(df)
```

Brinson-Hood-Beebower (1986) decomposition separates active return into:
- **Allocation effect**: did the strategy spend more time in better regimes?
- **Selection effect**: did it outperform within each regime?
- **Interaction effect**: joint timing × selection

### Factor Exposure

```python
from stratbench.analysis import factor_regression, build_synthetic_factors

factors = build_synthetic_factors(spy_returns)  # MKT, MOM, LV, HB proxies
# Or load real Fama-French data as pd.DataFrame
result = factor_regression(returns, factors, periods_per_year=252)
# result["alpha_ann"], result["betas"], result["r_squared"], result["alpha_pvalue"]
```

Multi-factor OLS with Newey-West (1987) HAC standard errors — robust to
heteroskedasticity and autocorrelation. Reports alpha t-statistic and p-value,
per-factor betas with inference, R², and residual information ratio.

### Statistical Significance

```python
from stratbench.analysis import (
    full_significance_report, print_significance_report,
    compare_sharpe_ratios,
)

report = full_significance_report(returns, periods_per_year=252)
print_significance_report(report)

# Pairwise: is strategy A's Sharpe significantly > strategy B's?
result = compare_sharpe_ratios(returns_a, returns_b, periods_per_year=252)
# result["p_value_one_sided"], result["confidence_interval_diff"]
```

Five tests:
1. **Sharpe significance** (Jobson & Korkie 1981, Lo 2002 correction)
2. **Pairwise Sharpe** (circular block bootstrap, accounts for series correlation)
3. **Jarque-Bera normality** (justifies CVaR over VaR)
4. **Ljung-Box autocorrelation** (justifies block bootstrap)
5. **Runs test** (trending vs mean-reverting return structure)

---

## Core Metrics

21 metrics per strategy (17 unconditional + 4 with benchmark), all
implemented to correct mathematical definitions:

| Category | Metrics |
|----------|---------|
| **Return** | Annualised Return (CAGR, log-sum stable), Annualised Volatility |
| **Risk-adjusted** | Sharpe (Lo 2002 correction), Sortino (correct semi-dev), Calmar (36-month window), Omega |
| **Drawdown** | Max Drawdown, MDD Duration, Avg Recovery, DD Episode Count |
| **Tail risk** | VaR(95%), CVaR(95%), Cornish-Fisher VaR(95%), Tail Ratio |
| **Distribution** | Skewness, Excess Kurtosis |
| **Misc** | Win Rate, Profit Factor |
| **vs Benchmark** | Alpha (linear ann.), Beta, Information Ratio, Treynor Ratio |

All metrics come with **bootstrap confidence intervals** (circular block
bootstrap with optimal block length 1.75×n^(1/3) per Politis & White 2004).

---

## Regime Detection

Gaussian HMM with standardised features and multi-start EM:

- **Feature standardisation**: StandardScaler applied before fitting so
  rolling volatility and momentum have equal influence on the HMM.
- **Multi-start EM** (`n_init=5`): best log-likelihood across restarts selected.
- **Viterbi decoding**: globally optimal state sequence.
- **Vectorised features**: O(n) cumulative-sum computation.
- **Original-space means**: `regime_means` un-applies the scaler so values
  are interpretable (actual daily returns, not z-scores).
- **Sojourn times**: `regime_sojourn_times` returns 1/(1−p_ii) per regime.

---

## Scientific Validation

218 tests pass. Key validated results:

| Test | Expected | Computed | Error |
|------|----------|----------|-------|
| Sharpe vs N(μ,σ) theory (n=200k) | 1.5875 | 1.5876 | 1.65e-04 |
| Sortino semi-dev formula (exact) | 10.4745 | 10.4745 | 0.00e+00 |
| CVaR = exact tail mean | exact | exact | 0.00e+00 |
| Skewness = scipy unbiased | exact | exact | 3.47e-18 |
| t(df=10) ex.kurtosis (n=500k) | 1.000 | 0.983 | 2.47e-02 |
| Lo(2002): φ=0.5 reduces Sharpe | 29% ↓ | 0.510 < 0.718 | ✅ |
| Block CI wider than IID (AR1 φ=0.4) | wider | +44% wider | ✅ |
| BHB identity (attribution) | exact | exact | < 1e-10 |
| Newey-West SE > 0 | always | always | ✅ |
| Alpha annualisation linear (n=50k) | 0.0756 | 0.0744 | 1.24e-03 |
| CAGR(10%×10k): log-sum stable | finite | 26.97B | ✅ |
| HMM regime purity (bimodal n=800) | >95% | 100%/100% | ✅ |

---

## Input Formats

| Format | Example |
|--------|---------|
| `pd.Series` with `DatetimeIndex` | `pd.Series(r, index=dates)` |
| `pd.DataFrame` with `DatetimeIndex` | `pd.DataFrame({"ret": r}, index=dates)` |
| CSV path | `"returns.csv"` or `Path("returns.csv")` |

```python
# Weekly / monthly
bench = Benchmark(returns, periods_per_year=52)
bench = Benchmark(returns, periods_per_year=12)

# With benchmark
bench = Benchmark(returns, benchmark_returns=spy)
```

---

## Documentation

- [Quickstart](docs/quickstart.md)
- [API Reference](docs/api_reference.md)
- [Regime Methodology](docs/regime_methodology.md)
- [Changelog](CHANGELOG.md)

## Contributing

```bash
git clone https://github.com/your-org/stratbench
cd stratbench
pip install -e ".[dev]"
pytest          # 218 tests
ruff check stratbench/
```

## License

MIT — see [LICENSE](LICENSE).
