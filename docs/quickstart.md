# Quickstart

## Installation

```bash
pip install stratbench
```

## Single strategy

```python
import pandas as pd
from stratbench import Benchmark

# Load your return series — any of these work:
returns = pd.read_csv("returns.csv", index_col=0, parse_dates=True).squeeze()
# or: returns = pd.Series(...)
# or: bench = Benchmark("returns.csv")

bench = Benchmark(returns, strategy_name="My Strategy")

# 1. Detect market regimes (HMM with 3 hidden states)
bench.detect_regimes(n_regimes=3)

# 2. Score: overall metrics + per-regime metrics + bootstrap CIs
bench.score(n_bootstrap=1000, confidence_level=0.95)

# 3. Print scorecard to terminal
bench.report()

# 4. Render 4-panel dashboard
bench.plot()

# 5. Export CSVs and PNGs
bench.export("results/")
```

All four steps can be chained:

```python
bench = Benchmark(returns).detect_regimes().score().report()
```

## Multi-strategy comparison

```python
from stratbench import ComparisonSuite

suite = ComparisonSuite(n_regimes=3, n_bootstrap=1000)

suite.add("Momentum",  momentum_returns)
suite.add("Mean Rev",  meanrev_returns)
suite.add("ML Alpha",  ml_returns)

suite.run()           # detect regimes + score all strategies
suite.compare()       # side-by-side comparison table
suite.plot_heatmap()  # strategy × regime Sharpe heatmap
suite.plot_bars()     # annualised return bar chart
suite.export("comparison_output/")
```

## CLI

```bash
# Single strategy
stratbench run --input returns.csv --name "My Strategy" --regimes 3 --output results/

# Multi-strategy comparison
stratbench compare \
  --inputs momentum.csv \
  --inputs mean_reversion.csv \
  --inputs ml_alpha.csv \
  --names Momentum --names MeanRev --names MLAlpha \
  --regimes 3 \
  --output comparison/
```

## Input formats

StratBench accepts:

| Format | Example |
|--------|---------|
| `pd.Series` with `DatetimeIndex` | `pd.Series(returns, index=dates)` |
| `pd.DataFrame` with `DatetimeIndex` (one numeric col) | `pd.DataFrame({"ret": returns}, index=dates)` |
| CSV path (`str` or `Path`) | `"returns.csv"` |

For CSV files, the first column is assumed to be the date and the first numeric column is assumed to be returns. Use `date_col=` and `return_col=` to override.

## Weekly or monthly data

```python
bench = Benchmark(returns, periods_per_year=52)   # weekly
bench = Benchmark(returns, periods_per_year=12)   # monthly
```

## With a benchmark

```python
bench = Benchmark(returns, benchmark_returns=spy_returns)
bench.score()  # now includes alpha and beta in metrics
```
