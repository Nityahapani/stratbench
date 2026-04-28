# StratBench

**Regime-aware algorithmic strategy benchmarking for quant teams.**

StratBench solves a core problem with standard backtesting tools: they evaluate strategies in aggregate, hiding the fact that a strategy might look great overall while being terrible in every distinct market regime. It just happened to run during a bull market.

## What StratBench gives you

- **Automatic regime detection** via Gaussian Hidden Markov Models — no manual labelling
- **Per-regime scorecards** — Sharpe, Calmar, drawdown, win rate per regime, not just aggregate
- **Fair multi-strategy comparison** — regime-adjusted so you're comparing apples to apples
- **Uncertainty bands** — every metric has a bootstrap confidence interval
- **Fast** — built on Polars + NumPy, not Pandas
- **Clean visuals** — 4-panel dashboard, strategy × regime heatmaps, bar comparisons
- **CLI** — `stratbench run` and `stratbench compare` for terminal use

## Documentation

- [Quickstart](quickstart.md) — get up and running in minutes
- [API Reference](api_reference.md) — full class and function documentation
- [Regime Methodology](regime_methodology.md) — how regime detection works

## Installation

```bash
pip install stratbench
```

Requires Python ≥ 3.10.

## Quick example

```python
import pandas as pd
from stratbench import Benchmark

returns = pd.read_csv("my_strategy.csv", index_col=0, parse_dates=True).squeeze()

bench = Benchmark(returns, strategy_name="My Strategy")
bench.detect_regimes().score().report()
bench.plot()
bench.export("results/")
```
