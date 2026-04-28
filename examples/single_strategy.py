"""
Single-strategy benchmarking example.

Run from the repo root:
    python examples/single_strategy.py

Or with a custom CSV:
    python examples/single_strategy.py --input path/to/returns.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from stratbench import Benchmark


def main(input_path: Path | None = None) -> None:
    # ------------------------------------------------------------------
    # Load data — use provided path or fall back to bundled sample data
    # ------------------------------------------------------------------
    if input_path is not None:
        source = input_path
        strategy_name = input_path.stem
    else:
        source = Path(__file__).parent / "sample_data" / "momentum.csv"
        strategy_name = "Momentum Strategy"

    print(f"\nLoading: {source}")

    # ------------------------------------------------------------------
    # Build and run benchmark
    # ------------------------------------------------------------------
    bench = (
        Benchmark(
            returns=source,
            strategy_name=strategy_name,
            periods_per_year=252,
        )
        .detect_regimes(n_regimes=3)
        .score(n_bootstrap=500, confidence_level=0.95)
    )

    # ------------------------------------------------------------------
    # Print to terminal
    # ------------------------------------------------------------------
    bench.report(show_regimes=True)

    # ------------------------------------------------------------------
    # Plot dashboard (non-blocking)
    # ------------------------------------------------------------------
    print("\nRendering dashboard (close the window to continue)...")
    bench.plot(show=True)

    # ------------------------------------------------------------------
    # Export results
    # ------------------------------------------------------------------
    output_dir = Path("stratbench_single_output")
    written = bench.export(output_dir)
    print(f"\nExported {len(written)} file(s) to: {output_dir.resolve()}")
    for key, path in written.items():
        print(f"  {key:30s} → {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="StratBench single-strategy example")
    parser.add_argument("--input", type=Path, default=None, help="Path to returns CSV")
    args = parser.parse_args()
    main(args.input)
