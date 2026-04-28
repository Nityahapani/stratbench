# API Reference

## `Benchmark`

Main class for single-strategy regime-aware benchmarking.

```python
from stratbench import Benchmark

bench = Benchmark(
    returns,                    # pd.Series | pd.DataFrame | str | Path
    benchmark_returns=None,     # optional, same format
    risk_free_rate=0.0,         # annualised
    periods_per_year=252,       # 252=daily, 52=weekly, 12=monthly
    strategy_name="Strategy",
    date_col=None,              # CSV only: date column name
    return_col=None,            # CSV only: return column name
)
```

### Methods

| Method | Description |
|--------|-------------|
| `.detect_regimes(n_regimes=3, ...)` | Fit HMM and label periods |
| `.score(n_bootstrap=1000, ...)` | Compute metrics + CIs |
| `.report(show_regimes=True)` | Print scorecard to terminal |
| `.plot(show=True, figsize=(14,10))` | Render 4-panel dashboard |
| `.export(output_dir, dpi=150)` | Save CSVs + PNGs |

All methods return `self` for chaining.

### Properties

| Property | Type | Description |
|----------|------|-------------|
| `.returns` | `ndarray` | Raw return array |
| `.dates` | `ndarray` | Date array |
| `.regime_labels` | `ndarray \| None` | Per-period regime label |
| `.name_map` | `dict \| None` | Regime index → name |
| `.overall_metrics` | `dict \| None` | Overall metric dict |
| `.regime_metrics` | `dict \| None` | Per-regime metric dicts |
| `.confidence_intervals` | `dict \| None` | Bootstrap CI dict |

---

## `ComparisonSuite`

Multi-strategy regime-aware comparison.

```python
from stratbench import ComparisonSuite

suite = ComparisonSuite(
    risk_free_rate=0.0,
    periods_per_year=252,
    n_regimes=3,
    n_bootstrap=1000,
    confidence_level=0.95,
    random_state=42,
)
```

### Methods

| Method | Description |
|--------|-------------|
| `.add(name, returns, ...)` | Add a strategy |
| `.remove(name)` | Remove a strategy |
| `.run(min_regime_periods=20)` | Run all benchmarks |
| `.compare(metric_keys=None)` | Print comparison table |
| `.plot_heatmap(metric, show)` | Strategy × regime heatmap |
| `.plot_bars(metric, show)` | Bar chart comparison |
| `.export(output_dir, dpi)` | Export all results |

---

## Metrics

All functions in `stratbench.metrics`:

```python
from stratbench.metrics import (
    sharpe_ratio, sortino_ratio, calmar_ratio,
    max_drawdown, annualised_return, annualised_volatility,
    win_rate, profit_factor, alpha_beta, value_at_risk,
    compute_all,
    bootstrap_ci, bootstrap_all_metrics,
    compute_regime_metrics, regime_coverage, regime_transition_matrix,
)
```

### `compute_all(returns, benchmark_returns=None, risk_free_rate=0.0, periods_per_year=252)`

Returns a dict with keys: `annualised_return`, `annualised_volatility`, `sharpe_ratio`,
`sortino_ratio`, `calmar_ratio`, `max_drawdown`, `win_rate`, `profit_factor`,
`value_at_risk_95`, and optionally `alpha`, `beta`.

### `bootstrap_all_metrics(returns, ..., n_bootstrap=1000, confidence_level=0.95)`

Returns `dict[metric_name, {"point": float, "lower": float, "upper": float}]`.

### `compute_regime_metrics(returns, regime_labels, ..., min_periods=20)`

Returns `dict[regime_label_int, dict[metric_name, float]]`.

---

## Regime Detection

```python
from stratbench.regimes import RegimeDetector, assign_regime_names, regime_summary

detector = RegimeDetector(
    n_regimes=3,
    covariance_type="diag",   # "full" | "diag" | "tied" | "spherical"
    n_iter=200,
    vol_window=21,
    momentum_window=10,
    random_state=42,
)
detector.fit(returns_array)

labels = detector.labels_               # ndarray[int32], length = n_periods
name_map = assign_regime_names(detector.regime_means)
segments = regime_summary(labels, name_map)
```

---

## IO

```python
from stratbench.io import load_returns, export_all

dates, returns = load_returns(source, date_col=None, return_col=None)
export_all(output_dir, scorecard=..., regime_metrics=..., figures=...)
```
