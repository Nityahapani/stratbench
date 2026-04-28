"""
Low-level API example.

Demonstrates using StratBench components directly without the
Benchmark or ComparisonSuite wrapper classes. Useful for integrating
individual pieces into existing pipelines.

Run from the repo root:
    python examples/low_level_api.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# --- Individual imports ---
from stratbench.io.loader import load_returns
from stratbench.regimes.detector import RegimeDetector
from stratbench.regimes.labels import assign_regime_names, regime_summary
from stratbench.metrics.core import compute_all
from stratbench.metrics.uncertainty import bootstrap_all_metrics
from stratbench.metrics.regime_metrics import compute_regime_metrics, regime_coverage
from stratbench.visualization.scorecard import print_overall_scorecard, print_regime_scorecard


def main() -> None:
    # ------------------------------------------------------------------
    # 1. Synthesise a return series (replace with your own data)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(99)
    dates = pd.date_range("2018-01-01", periods=1512, freq="B")
    returns_series = pd.Series(rng.normal(0.0006, 0.011, 1512), index=dates)

    print("=== StratBench Low-Level API Example ===\n")
    print(f"Loaded {len(returns_series)} periods of return data")
    print(f"Date range: {dates[0].date()} → {dates[-1].date()}\n")

    # ------------------------------------------------------------------
    # 2. Load and validate
    # ------------------------------------------------------------------
    dates_arr, returns_arr = load_returns(returns_series)

    # ------------------------------------------------------------------
    # 3. Detect regimes
    # ------------------------------------------------------------------
    detector = RegimeDetector(n_regimes=3, random_state=42)
    detector.fit(returns_arr)
    labels = detector.labels_

    name_map = assign_regime_names(detector.regime_means)
    print("Detected regimes:")
    for lbl, name in name_map.items():
        print(f"  Regime {lbl}: {name}")

    # ------------------------------------------------------------------
    # 4. Regime summary — contiguous segments
    # ------------------------------------------------------------------
    segments = regime_summary(labels, name_map)
    print(f"\nTotal segments: {len(segments)}")
    print("First 5 segments:")
    for seg in segments[:5]:
        print(f"  [{seg['start']:4d}–{seg['end']:4d}] {seg['name']} ({seg['length']} periods)")

    # ------------------------------------------------------------------
    # 5. Overall metrics
    # ------------------------------------------------------------------
    metrics = compute_all(returns_arr, periods_per_year=252)
    print("\n--- Overall Metrics ---")
    for k, v in metrics.items():
        print(f"  {k:30s}: {v:.4f}")

    # ------------------------------------------------------------------
    # 6. Bootstrap confidence intervals
    # ------------------------------------------------------------------
    print("\nComputing bootstrap CIs (500 resamples)...")
    ci = bootstrap_all_metrics(returns_arr, n_bootstrap=500, random_state=42)
    sharpe_ci = ci["sharpe_ratio"]
    print(f"  Sharpe Ratio: {sharpe_ci['point']:.3f}  "
          f"[{sharpe_ci['lower']:.3f}, {sharpe_ci['upper']:.3f}]")

    # ------------------------------------------------------------------
    # 7. Per-regime metrics
    # ------------------------------------------------------------------
    regime_metrics = compute_regime_metrics(returns_arr, labels, periods_per_year=252)
    coverage = regime_coverage(labels)

    print("\n--- Per-Regime Sharpe Ratios ---")
    for lbl, rm in regime_metrics.items():
        name = name_map.get(lbl, f"Regime {lbl}")
        cov = coverage.get(lbl, 0.0)
        sharpe = rm.get("sharpe_ratio", float("nan"))
        print(f"  {name:25s} ({cov*100:.0f}% of periods): Sharpe = {sharpe:.3f}")

    # ------------------------------------------------------------------
    # 8. Rich terminal scorecards
    # ------------------------------------------------------------------
    print()
    print_overall_scorecard(metrics, strategy_name="Low-Level Demo", ci=ci)
    print_regime_scorecard(regime_metrics, name_map, coverage)


if __name__ == "__main__":
    main()
