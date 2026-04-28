"""
Benchmark: single-strategy regime-aware benchmarking.

The primary user-facing class for evaluating one strategy's return series.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray


class Benchmark:
    """
    Regime-aware benchmarking for a single strategy.

    Parameters
    ----------
    returns : pd.Series | pd.DataFrame | str | Path
        Return series input. Accepted formats: pandas Series with
        DatetimeIndex, pandas DataFrame with one numeric column and
        DatetimeIndex, or a path to a CSV file.
    benchmark_returns : pd.Series | pd.DataFrame | str | Path | None
        Optional benchmark return series (same format as *returns*).
        Used for alpha/beta calculation.
    risk_free_rate : float
        Annualised risk-free rate (default 0.0).
    periods_per_year : int
        Number of trading periods per year (default 252 for daily data).
    strategy_name : str
        Display name used in reports and plot titles.
    date_col : str | None
        Date column name when loading from CSV. If None, uses first column.
    return_col : str | None
        Return column name when loading from CSV or DataFrame. If None,
        uses the only numeric column.

    Examples
    --------
    >>> import pandas as pd
    >>> import numpy as np
    >>> rng = np.random.default_rng(42)
    >>> dates = pd.date_range("2020-01-01", periods=504, freq="B")
    >>> returns = pd.Series(rng.normal(0.0005, 0.01, 504), index=dates)
    >>> bench = Benchmark(returns, strategy_name="My Strategy")
    >>> bench.detect_regimes(n_regimes=3)
    >>> bench.score()
    >>> bench.report()
    """

    def __init__(
        self,
        returns: object,
        benchmark_returns: object | None = None,
        risk_free_rate: float = 0.0,
        periods_per_year: int = 252,
        strategy_name: str = "Strategy",
        date_col: str | None = None,
        return_col: str | None = None,
    ) -> None:
        from stratbench.io.loader import load_returns

        self.strategy_name = strategy_name
        self.risk_free_rate = risk_free_rate
        self.periods_per_year = periods_per_year

        self._dates, self._returns = load_returns(returns, date_col, return_col)

        if benchmark_returns is not None:
            _, self._benchmark_returns = load_returns(benchmark_returns, date_col, return_col)
            if len(self._benchmark_returns) != len(self._returns):
                raise ValueError(
                    f"benchmark_returns length ({len(self._benchmark_returns)}) "
                    f"!= strategy returns length ({len(self._returns)})"
                )
        else:
            self._benchmark_returns: NDArray[np.float64] | None = None

        # Set by detect_regimes()
        self._regime_labels: NDArray[np.int32] | None = None
        self._name_map: dict[int, str] | None = None
        self._detector = None

        # Set by score()
        self._overall_metrics: dict[str, float] | None = None
        self._regime_metrics: dict[int, dict[str, float]] | None = None
        self._ci: dict[str, dict[str, float]] | None = None
        self._coverage: dict[int, float] | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_regimes(
        self,
        n_regimes: int = 3,
        covariance_type: str = "diag",
        n_iter: int = 200,
        vol_window: int = 21,
        momentum_window: int = 10,
        random_state: int | None = 42,
    ) -> "Benchmark":
        """
        Fit a Hidden Markov Model and label each period with a regime.

        Parameters
        ----------
        n_regimes : int
            Number of latent market regimes to detect.
        covariance_type : str
            HMM covariance structure: ``"full"``, ``"diag"``, ``"tied"``,
            or ``"spherical"``.
        n_iter : int
            Maximum EM iterations for HMM fitting.
        vol_window : int
            Rolling window (periods) for the volatility feature.
        momentum_window : int
            Rolling window (periods) for the momentum feature.
        random_state : int | None
            Random seed for reproducibility.

        Returns
        -------
        Benchmark
            Self, for method chaining.
        """
        from stratbench.regimes.detector import RegimeDetector
        from stratbench.regimes.labels import assign_regime_names

        detector = RegimeDetector(
            n_regimes=n_regimes,
            covariance_type=covariance_type,
            n_iter=n_iter,
            vol_window=vol_window,
            momentum_window=momentum_window,
            random_state=random_state,
        )
        detector.fit(self._returns)
        self._detector = detector
        self._regime_labels = detector.labels_
        self._name_map = assign_regime_names(detector.regime_means)
        return self

    def score(
        self,
        n_bootstrap: int | None = 1000,
        confidence_level: float = 0.95,
        bootstrap_random_state: int | None = 42,
        min_regime_periods: int = 20,
    ) -> "Benchmark":
        """
        Compute overall metrics, bootstrap CIs, and per-regime metrics.

        ``detect_regimes()`` should be called before ``score()``. If it
        hasn't been called, per-regime scoring is skipped.

        Parameters
        ----------
        n_bootstrap : int | None
            Number of bootstrap resamples for CI estimation.
            Pass ``None`` to skip bootstrap CI computation entirely (faster).
        confidence_level : float
            CI confidence level (e.g. 0.95 for 95 %).
        bootstrap_random_state : int | None
            Seed for bootstrap sampling.
        min_regime_periods : int
            Minimum periods in a regime for it to be scored.

        Returns
        -------
        Benchmark
            Self, for method chaining.
        """
        from stratbench.metrics.core import compute_all
        from stratbench.metrics.regime_metrics import compute_regime_metrics, regime_coverage
        from stratbench.metrics.uncertainty import bootstrap_all_metrics

        self._overall_metrics = compute_all(
            self._returns,
            self._benchmark_returns,
            self.risk_free_rate,
            self.periods_per_year,
        )

        if n_bootstrap is not None and n_bootstrap > 0:
            self._ci = bootstrap_all_metrics(
                self._returns,
                self._benchmark_returns,
                self.risk_free_rate,
                self.periods_per_year,
                n_bootstrap=n_bootstrap,
                confidence_level=confidence_level,
                random_state=bootstrap_random_state,
            )
        else:
            self._ci = None

        if self._regime_labels is not None:
            self._regime_metrics = compute_regime_metrics(
                self._returns,
                self._regime_labels,
                self._benchmark_returns,
                self.risk_free_rate,
                self.periods_per_year,
                min_periods=min_regime_periods,
            )
            self._coverage = regime_coverage(self._regime_labels)

        return self

    def report(self, show_regimes: bool = True) -> "Benchmark":
        """
        Print the full scorecard to the terminal.

        ``score()`` must be called before ``report()``.

        Parameters
        ----------
        show_regimes : bool
            Whether to also print the per-regime breakdown.

        Returns
        -------
        Benchmark
            Self, for method chaining.
        """
        self._require_scored()
        from stratbench.visualization.scorecard import (
            print_overall_scorecard,
            print_regime_scorecard,
        )

        print_overall_scorecard(
            self._overall_metrics,
            strategy_name=self.strategy_name,
            ci=self._ci,
        )

        if show_regimes and self._regime_metrics is not None:
            print_regime_scorecard(
                self._regime_metrics,
                self._name_map or {},
                self._coverage,
            )

        return self

    def plot(
        self,
        show: bool = True,
        figsize: tuple[int, int] = (14, 10),
    ) -> "object":
        """
        Render and optionally display the 4-panel strategy dashboard.

        Parameters
        ----------
        show : bool
            Whether to call ``plt.show()`` immediately.
        figsize : tuple[int, int]
            Figure size in inches.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt

        from stratbench.visualization.plots import plot_strategy_dashboard

        fig = plot_strategy_dashboard(
            dates=self._dates,
            returns=self._returns,
            regime_labels=self._regime_labels,
            name_map=self._name_map,
            strategy_name=self.strategy_name,
            periods_per_year=self.periods_per_year,
            figsize=figsize,
        )
        if show:
            plt.show()
        return fig

    def export(
        self,
        output_dir: "str | Path" = "stratbench_output",
        dpi: int = 150,
    ) -> dict[str, Path]:
        """
        Export scorecards (CSV) and charts (PNG) to *output_dir*.

        ``score()`` must be called before ``export()``.

        Parameters
        ----------
        output_dir : str | Path
            Directory to write output files.
        dpi : int
            PNG resolution.

        Returns
        -------
        dict[str, Path]
            Mapping of export key -> absolute file path.
        """
        self._require_scored()
        import matplotlib
        matplotlib.use("Agg")  # non-interactive backend for file export

        from stratbench.io.exporter import export_all
        from stratbench.visualization.plots import plot_strategy_dashboard

        fig = plot_strategy_dashboard(
            dates=self._dates,
            returns=self._returns,
            regime_labels=self._regime_labels,
            name_map=self._name_map,
            strategy_name=self.strategy_name,
            periods_per_year=self.periods_per_year,
        )

        written = export_all(
            output_dir=output_dir,
            scorecard=self._overall_metrics,
            regime_metrics=self._regime_metrics,
            name_map=self._name_map,
            figures={"dashboard": fig},
            dpi=dpi,
        )

        import matplotlib.pyplot as plt
        plt.close(fig)
        return written

    # ------------------------------------------------------------------
    # Properties (read-only access to internal state)
    # ------------------------------------------------------------------

    @property
    def returns(self) -> NDArray[np.float64]:
        """Raw per-period return array."""
        return self._returns

    @property
    def dates(self) -> NDArray[np.datetime64]:
        """Date array aligned with returns."""
        return self._dates

    @property
    def regime_labels(self) -> NDArray[np.int32] | None:
        """Per-period regime label. None if ``detect_regimes()`` not called."""
        return self._regime_labels

    @property
    def name_map(self) -> dict[int, str] | None:
        """Regime label -> name mapping. None if ``detect_regimes()`` not called."""
        return self._name_map

    @property
    def overall_metrics(self) -> dict[str, float] | None:
        """Overall metric dict. None if ``score()`` not called."""
        return self._overall_metrics

    @property
    def regime_metrics(self) -> dict[int, dict[str, float]] | None:
        """Per-regime metric dict. None if ``score()`` not called."""
        return self._regime_metrics

    @property
    def confidence_intervals(self) -> dict[str, dict[str, float]] | None:
        """Bootstrap CI dict. None if ``score()`` not called."""
        return self._ci

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _require_scored(self) -> None:
        """Raise RuntimeError if score() has not been called."""
        if self._overall_metrics is None:
            raise RuntimeError(
                "Call score() before report() or export()."
            )
