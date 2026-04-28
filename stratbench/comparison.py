"""
ComparisonSuite: regime-aware multi-strategy benchmarking.

Accepts multiple return series, detects regimes on each independently
(or uses a shared regime model), and produces fair comparison tables
and heatmaps.
"""

from __future__ import annotations

from pathlib import Path


class ComparisonSuite:
    """
    Regime-aware benchmarking for multiple strategies.

    Strategies are added one at a time via ``add()``, then ``run()``
    fits regimes and computes metrics for each. The suite produces
    side-by-side comparison tables and strategy × regime heatmaps.

    Parameters
    ----------
    risk_free_rate : float
        Annualised risk-free rate applied to all strategies.
    periods_per_year : int
        Trading periods per year (252 for daily).
    n_regimes : int
        Number of regimes to detect per strategy.
    n_bootstrap : int
        Bootstrap resamples for CI estimation.
    confidence_level : float
        CI confidence level.
    random_state : int | None
        Seed for regime detection and bootstrap.

    Examples
    --------
    >>> import pandas as pd
    >>> import numpy as np
    >>> rng = np.random.default_rng(0)
    >>> dates = pd.date_range("2020-01-01", periods=504, freq="B")
    >>> suite = ComparisonSuite()
    >>> suite.add("momentum", pd.Series(rng.normal(0.0006, 0.012, 504), index=dates))
    >>> suite.add("mean_rev", pd.Series(rng.normal(0.0003, 0.008, 504), index=dates))
    >>> suite.run()
    >>> suite.compare()
    """

    def __init__(
        self,
        risk_free_rate: float = 0.0,
        periods_per_year: int = 252,
        n_regimes: int = 3,
        n_bootstrap: int = 1000,
        confidence_level: float = 0.95,
        random_state: int | None = 42,
    ) -> None:
        self.risk_free_rate = risk_free_rate
        self.periods_per_year = periods_per_year
        self.n_regimes = n_regimes
        self.n_bootstrap = n_bootstrap
        self.confidence_level = confidence_level
        self.random_state = random_state

        # Ordered mapping: name -> Benchmark instance
        self._strategies: dict[str, object] = {}
        self._ran: bool = False

    # ------------------------------------------------------------------
    # Building the suite
    # ------------------------------------------------------------------

    def add(
        self,
        name: str,
        returns: object,
        benchmark_returns: object | None = None,
        date_col: str | None = None,
        return_col: str | None = None,
    ) -> "ComparisonSuite":
        """
        Add a strategy to the comparison.

        Parameters
        ----------
        name : str
            Unique display name for this strategy.
        returns : pd.Series | pd.DataFrame | str | Path
            Return series (see ``Benchmark`` for accepted formats).
        benchmark_returns : pd.Series | pd.DataFrame | str | Path | None
            Optional benchmark returns for alpha/beta.
        date_col : str | None
            Date column name (CSV only).
        return_col : str | None
            Return column name (CSV or DataFrame).

        Returns
        -------
        ComparisonSuite
            Self, for method chaining.

        Raises
        ------
        ValueError
            If a strategy with this name already exists.
        """
        from stratbench.benchmark import Benchmark

        if name in self._strategies:
            raise ValueError(
                f"A strategy named '{name}' already exists. Use a unique name."
            )

        bench = Benchmark(
            returns=returns,
            benchmark_returns=benchmark_returns,
            risk_free_rate=self.risk_free_rate,
            periods_per_year=self.periods_per_year,
            strategy_name=name,
            date_col=date_col,
            return_col=return_col,
        )
        self._strategies[name] = bench
        self._ran = False  # invalidate any previous run
        return self

    def remove(self, name: str) -> "ComparisonSuite":
        """
        Remove a strategy from the suite by name.

        Parameters
        ----------
        name : str
            Strategy name to remove.

        Returns
        -------
        ComparisonSuite
            Self, for method chaining.
        """
        if name not in self._strategies:
            raise KeyError(f"No strategy named '{name}' in the suite.")
        del self._strategies[name]
        self._ran = False
        return self

    # ------------------------------------------------------------------
    # Running the analysis
    # ------------------------------------------------------------------

    def run(
        self,
        min_regime_periods: int = 20,
    ) -> "ComparisonSuite":
        """
        Detect regimes and compute metrics for all strategies.

        Parameters
        ----------
        min_regime_periods : int
            Minimum periods per regime to compute metrics.

        Returns
        -------
        ComparisonSuite
            Self, for method chaining.

        Raises
        ------
        RuntimeError
            If no strategies have been added.
        """
        if not self._strategies:
            raise RuntimeError("Add at least one strategy with add() before calling run().")

        from rich.console import Console
        console = Console()

        for name, bench in self._strategies.items():
            console.print(f"[cyan]Processing:[/cyan] {name}")
            bench.detect_regimes(
                n_regimes=self.n_regimes,
                random_state=self.random_state,
            )
            bench.score(
                n_bootstrap=self.n_bootstrap,
                confidence_level=self.confidence_level,
                bootstrap_random_state=self.random_state,
                min_regime_periods=min_regime_periods,
            )

        self._ran = True
        return self

    # ------------------------------------------------------------------
    # Output methods
    # ------------------------------------------------------------------

    def compare(
        self,
        metric_keys: list[str] | None = None,
    ) -> "ComparisonSuite":
        """
        Print a side-by-side comparison table to the terminal.

        ``run()`` must be called first.

        Parameters
        ----------
        metric_keys : list[str] | None
            Metric subset to display. Defaults to all standard metrics.

        Returns
        -------
        ComparisonSuite
            Self, for method chaining.
        """
        self._require_run()
        from stratbench.visualization.scorecard import print_comparison_table

        comparison = {
            name: bench.overall_metrics
            for name, bench in self._strategies.items()
        }
        print_comparison_table(comparison, metric_keys=metric_keys)
        return self

    def plot_heatmap(
        self,
        metric: str = "sharpe_ratio",
        show: bool = True,
        figsize: tuple[int, int] = (12, 5),
    ) -> "object":
        """
        Plot a strategy × regime heatmap.

        ``run()`` must be called first.

        Parameters
        ----------
        metric : str
            Metric to use as heatmap values.
        show : bool
            Whether to call ``plt.show()`` immediately.
        figsize : tuple[int, int]
            Figure size in inches.

        Returns
        -------
        matplotlib.figure.Figure
        """
        self._require_run()
        import matplotlib.pyplot as plt

        from stratbench.visualization.heatmap import plot_regime_heatmap

        # Build combined name_map (union of all strategy name maps)
        combined_name_map: dict[int, str] = {}
        for bench in self._strategies.values():
            if bench.name_map:
                combined_name_map.update(bench.name_map)

        strategy_regime_metrics = {
            name: bench.regime_metrics or {}
            for name, bench in self._strategies.items()
        }

        fig = plot_regime_heatmap(
            strategy_regime_metrics=strategy_regime_metrics,
            name_map=combined_name_map,
            metric=metric,
            figsize=figsize,
        )
        if show:
            plt.show()
        return fig

    def plot_bars(
        self,
        metric: str = "sharpe_ratio",
        show: bool = True,
    ) -> "object":
        """
        Bar chart comparing a single metric across all strategies.

        ``run()`` must be called first.

        Parameters
        ----------
        metric : str
            Metric to compare.
        show : bool
            Whether to call ``plt.show()`` immediately.

        Returns
        -------
        matplotlib.figure.Figure
        """
        self._require_run()
        import matplotlib.pyplot as plt

        from stratbench.visualization.heatmap import plot_metric_comparison_bars

        strategy_metrics = {
            name: bench.overall_metrics or {}
            for name, bench in self._strategies.items()
        }

        fig = plot_metric_comparison_bars(strategy_metrics, metric=metric)
        if show:
            plt.show()
        return fig

    def export(
        self,
        output_dir: "str | Path" = "stratbench_comparison",
        dpi: int = 150,
    ) -> dict[str, Path]:
        """
        Export all strategy scorecards and comparison charts to *output_dir*.

        ``run()`` must be called first.

        Parameters
        ----------
        output_dir : str | Path
            Directory to write output files.
        dpi : int
            PNG resolution.

        Returns
        -------
        dict[str, Path]
            All written file paths.
        """
        self._require_run()
        import matplotlib
        matplotlib.use("Agg")
        from pathlib import Path as _Path

        import matplotlib.pyplot as plt


        out = _Path(output_dir)
        written: dict[str, Path] = {}

        # Per-strategy exports
        for name, bench in self._strategies.items():
            safe_name = name.replace(" ", "_").lower()
            strat_dir = out / safe_name
            bench_written = bench.export(strat_dir, dpi=dpi)
            written.update({f"{safe_name}/{k}": v for k, v in bench_written.items()})

        # Comparison heatmap
        heatmap_fig = self.plot_heatmap(show=False)
        from stratbench.io.exporter import export_figure
        written["comparison_heatmap"] = export_figure(
            heatmap_fig, out / "comparison_heatmap.png", dpi=dpi
        )
        plt.close(heatmap_fig)

        # Bar chart comparison for key metrics
        for metric in ("sharpe_ratio", "annualised_return", "max_drawdown"):
            bar_fig = self.plot_bars(metric=metric, show=False)
            written[f"bars_{metric}"] = export_figure(bar_fig, out / f"bars_{metric}.png", dpi=dpi)
            plt.close(bar_fig)

        return written

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def strategy_names(self) -> list[str]:
        """Names of all added strategies."""
        return list(self._strategies.keys())

    @property
    def benchmarks(self) -> dict[str, object]:
        """Read-only view of the strategy name -> Benchmark mapping."""
        return dict(self._strategies)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _require_run(self) -> None:
        if not self._ran:
            raise RuntimeError("Call run() before accessing results.")
