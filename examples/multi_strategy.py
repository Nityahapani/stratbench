"""
Multi-strategy comparison example.

Run from the repo root:
    python examples/multi_strategy.py

Loads three sample strategies, detects regimes independently,
and prints a regime-adjusted comparison table + heatmap.
"""

from __future__ import annotations

from pathlib import Path

from stratbench import ComparisonSuite

SAMPLE_DIR = Path(__file__).parent / "sample_data"


def main() -> None:
    print("\nStratBench — Multi-Strategy Comparison Example")
    print("=" * 50)

    # ------------------------------------------------------------------
    # Build the suite
    # ------------------------------------------------------------------
    suite = ComparisonSuite(
        n_regimes=3,
        n_bootstrap=500,
        confidence_level=0.95,
        periods_per_year=252,
    )

    suite.add("Momentum",     SAMPLE_DIR / "momentum.csv")
    suite.add("Mean Rev",     SAMPLE_DIR / "mean_reversion.csv")
    suite.add("ML Alpha",     SAMPLE_DIR / "ml_alpha.csv")

    # ------------------------------------------------------------------
    # Run: detect regimes + score all strategies
    # ------------------------------------------------------------------
    suite.run()

    # ------------------------------------------------------------------
    # Print side-by-side comparison table
    # ------------------------------------------------------------------
    suite.compare()

    # ------------------------------------------------------------------
    # Show strategy × regime heatmap (Sharpe ratio)
    # ------------------------------------------------------------------
    print("\nRendering Sharpe heatmap (close window to continue)...")
    suite.plot_heatmap(metric="sharpe_ratio", show=True)

    # ------------------------------------------------------------------
    # Bar chart for annualised return
    # ------------------------------------------------------------------
    print("Rendering annualised return bar chart (close window to continue)...")
    suite.plot_bars(metric="annualised_return", show=True)

    # ------------------------------------------------------------------
    # Export everything
    # ------------------------------------------------------------------
    output_dir = Path("stratbench_comparison_output")
    written = suite.export(output_dir)
    print(f"\nExported {len(written)} file(s) to: {output_dir.resolve()}")
    for key, path in written.items():
        print(f"  {key:40s} → {path}")


if __name__ == "__main__":
    main()
