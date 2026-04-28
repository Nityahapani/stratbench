"""
Tests for stratbench.comparison.ComparisonSuite.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from stratbench.comparison import ComparisonSuite


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_series(mu: float = 0.0005, n: int = 504, seed: int = 0) -> pd.Series:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.Series(rng.normal(mu, 0.01, n), index=dates, name="returns")


# ---------------------------------------------------------------------------
# add / remove
# ---------------------------------------------------------------------------

class TestComparisonSuiteAdd:
    def test_add_single_strategy(self) -> None:
        suite = ComparisonSuite()
        suite.add("strat_a", _make_series(seed=1))
        assert "strat_a" in suite.strategy_names

    def test_add_multiple_strategies(self) -> None:
        suite = ComparisonSuite()
        suite.add("a", _make_series(seed=1))
        suite.add("b", _make_series(seed=2))
        assert len(suite.strategy_names) == 2

    def test_add_duplicate_name_raises(self) -> None:
        suite = ComparisonSuite()
        suite.add("a", _make_series(seed=1))
        with pytest.raises(ValueError, match="already exists"):
            suite.add("a", _make_series(seed=2))

    def test_add_returns_self(self) -> None:
        suite = ComparisonSuite()
        result = suite.add("a", _make_series(seed=1))
        assert result is suite

    def test_remove_strategy(self) -> None:
        suite = ComparisonSuite()
        suite.add("a", _make_series(seed=1))
        suite.remove("a")
        assert "a" not in suite.strategy_names

    def test_remove_nonexistent_raises(self) -> None:
        suite = ComparisonSuite()
        with pytest.raises(KeyError):
            suite.remove("nonexistent")

    def test_add_from_csv(self, returns_csv) -> None:
        suite = ComparisonSuite()
        suite.add("csv_strat", returns_csv)
        assert "csv_strat" in suite.strategy_names


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

class TestComparisonSuiteRun:
    def test_run_without_strategies_raises(self) -> None:
        suite = ComparisonSuite()
        with pytest.raises(RuntimeError, match="strategy"):
            suite.run()

    def test_run_sets_ran_flag(self) -> None:
        suite = ComparisonSuite(n_regimes=2, n_bootstrap=100)
        suite.add("a", _make_series(seed=1))
        suite.add("b", _make_series(seed=2))
        assert not suite._ran
        suite.run()
        assert suite._ran

    def test_run_returns_self(self) -> None:
        suite = ComparisonSuite(n_regimes=2, n_bootstrap=100)
        suite.add("a", _make_series(seed=1))
        result = suite.run()
        assert result is suite

    def test_all_benchmarks_scored_after_run(self) -> None:
        suite = ComparisonSuite(n_regimes=2, n_bootstrap=100)
        suite.add("a", _make_series(seed=1))
        suite.add("b", _make_series(seed=2))
        suite.run()
        for bench in suite.benchmarks.values():
            assert bench.overall_metrics is not None


# ---------------------------------------------------------------------------
# compare
# ---------------------------------------------------------------------------

class TestComparisonSuiteCompare:
    def _built_suite(self) -> ComparisonSuite:
        suite = ComparisonSuite(n_regimes=2, n_bootstrap=100)
        suite.add("momentum", _make_series(mu=0.0007, seed=10))
        suite.add("mean_rev", _make_series(mu=0.0003, seed=11))
        suite.run()
        return suite

    def test_compare_before_run_raises(self) -> None:
        suite = ComparisonSuite()
        suite.add("a", _make_series(seed=1))
        with pytest.raises(RuntimeError, match="run"):
            suite.compare()

    def test_compare_runs_without_error(self) -> None:
        suite = self._built_suite()
        suite.compare()  # should not raise

    def test_compare_returns_self(self) -> None:
        suite = self._built_suite()
        result = suite.compare()
        assert result is suite


# ---------------------------------------------------------------------------
# plot_heatmap / plot_bars
# ---------------------------------------------------------------------------

class TestComparisonSuitePlots:
    def _built_suite(self) -> ComparisonSuite:
        suite = ComparisonSuite(n_regimes=2, n_bootstrap=100)
        suite.add("a", _make_series(seed=1))
        suite.add("b", _make_series(seed=2))
        suite.run()
        return suite

    def test_plot_heatmap_before_run_raises(self) -> None:
        suite = ComparisonSuite()
        suite.add("a", _make_series(seed=1))
        with pytest.raises(RuntimeError):
            suite.plot_heatmap(show=False)

    def test_plot_heatmap_returns_figure(self) -> None:
        import matplotlib.pyplot as plt
        suite = self._built_suite()
        fig = suite.plot_heatmap(show=False)
        assert fig is not None
        plt.close(fig)

    def test_plot_bars_returns_figure(self) -> None:
        import matplotlib.pyplot as plt
        suite = self._built_suite()
        fig = suite.plot_bars(show=False)
        assert fig is not None
        plt.close(fig)


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------

class TestComparisonSuiteExport:
    def test_export_creates_files(self, tmp_path) -> None:
        suite = ComparisonSuite(n_regimes=2, n_bootstrap=100)
        suite.add("a", _make_series(seed=1))
        suite.add("b", _make_series(seed=2))
        suite.run()
        written = suite.export(tmp_path)
        assert len(written) > 0
        for path in written.values():
            assert path.exists()

    def test_export_before_run_raises(self, tmp_path) -> None:
        suite = ComparisonSuite()
        suite.add("a", _make_series(seed=1))
        with pytest.raises(RuntimeError):
            suite.export(tmp_path)
