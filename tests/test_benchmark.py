"""
Tests for stratbench.benchmark.Benchmark.
"""

from __future__ import annotations

import numpy as np
import pytest

from stratbench.benchmark import Benchmark


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------

class TestBenchmarkConstruction:
    def test_from_series(self, returns_series) -> None:
        bench = Benchmark(returns_series)
        assert len(bench.returns) == len(returns_series)

    def test_from_dataframe(self, returns_dataframe) -> None:
        bench = Benchmark(returns_dataframe)
        assert len(bench.returns) > 0

    def test_from_csv(self, returns_csv) -> None:
        bench = Benchmark(returns_csv, date_col="date", return_col="returns")
        assert len(bench.returns) > 0

    def test_from_csv_auto_col_detection(self, returns_csv) -> None:
        bench = Benchmark(returns_csv)
        assert len(bench.returns) > 0

    def test_with_benchmark_returns(self, returns_series, benchmark_series) -> None:
        bench = Benchmark(returns_series, benchmark_returns=benchmark_series)
        assert bench.returns is not None

    def test_raises_on_unsupported_type(self) -> None:
        with pytest.raises(TypeError):
            Benchmark([0.01, 0.02, -0.01])

    def test_raises_on_mismatched_benchmark_length(self, returns_series) -> None:
        import pandas as pd
        short = pd.Series([0.001, 0.002], index=returns_series.index[:2])
        with pytest.raises(ValueError, match="length"):
            Benchmark(returns_series, benchmark_returns=short)

    def test_strategy_name_stored(self, returns_series) -> None:
        bench = Benchmark(returns_series, strategy_name="TestStrat")
        assert bench.strategy_name == "TestStrat"

    def test_dates_same_length_as_returns(self, returns_series) -> None:
        bench = Benchmark(returns_series)
        assert len(bench.dates) == len(bench.returns)


# ---------------------------------------------------------------------------
# detect_regimes
# ---------------------------------------------------------------------------

class TestBenchmarkDetectRegimes:
    def test_regime_labels_set_after_detect(self, returns_series) -> None:
        bench = Benchmark(returns_series)
        assert bench.regime_labels is None
        bench.detect_regimes(n_regimes=3)
        assert bench.regime_labels is not None

    def test_labels_length_matches_returns(self, returns_series) -> None:
        bench = Benchmark(returns_series)
        bench.detect_regimes(n_regimes=3)
        assert len(bench.regime_labels) == len(bench.returns)

    def test_name_map_set_after_detect(self, returns_series) -> None:
        bench = Benchmark(returns_series)
        bench.detect_regimes(n_regimes=3)
        assert bench.name_map is not None
        assert len(bench.name_map) == 3

    def test_method_chaining_returns_self(self, returns_series) -> None:
        bench = Benchmark(returns_series)
        result = bench.detect_regimes(n_regimes=2)
        assert result is bench

    def test_detect_without_prior_score_ok(self, returns_series) -> None:
        bench = Benchmark(returns_series)
        bench.detect_regimes(n_regimes=2)
        assert bench.regime_labels is not None


# ---------------------------------------------------------------------------
# score
# ---------------------------------------------------------------------------

class TestBenchmarkScore:
    def test_overall_metrics_set_after_score(self, returns_series) -> None:
        bench = Benchmark(returns_series)
        bench.detect_regimes().score(n_bootstrap=100)
        assert bench.overall_metrics is not None

    def test_ci_set_after_score(self, returns_series) -> None:
        bench = Benchmark(returns_series)
        bench.detect_regimes().score(n_bootstrap=100)
        assert bench.confidence_intervals is not None

    def test_regime_metrics_set_when_regimes_detected(self, returns_series) -> None:
        bench = Benchmark(returns_series)
        bench.detect_regimes(n_regimes=3).score(n_bootstrap=100)
        assert bench.regime_metrics is not None

    def test_regime_metrics_none_without_detect(self, returns_series) -> None:
        bench = Benchmark(returns_series)
        bench.score(n_bootstrap=100)
        assert bench.regime_metrics is None

    def test_method_chaining_returns_self(self, returns_series) -> None:
        bench = Benchmark(returns_series)
        result = bench.detect_regimes().score(n_bootstrap=100)
        assert result is bench

    def test_overall_metrics_has_sharpe(self, returns_series) -> None:
        bench = Benchmark(returns_series)
        bench.score(n_bootstrap=100)
        assert "sharpe_ratio" in bench.overall_metrics

    def test_score_with_benchmark(self, returns_series, benchmark_series) -> None:
        bench = Benchmark(returns_series, benchmark_returns=benchmark_series)
        bench.score(n_bootstrap=100)
        assert "alpha" in bench.overall_metrics
        assert "beta" in bench.overall_metrics


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

class TestBenchmarkReport:
    def test_raises_if_not_scored(self, returns_series) -> None:
        bench = Benchmark(returns_series)
        with pytest.raises(RuntimeError, match="score"):
            bench.report()

    def test_report_runs_without_error(self, returns_series, capsys) -> None:
        bench = Benchmark(returns_series)
        bench.detect_regimes(n_regimes=2).score(n_bootstrap=100)
        bench.report()  # should not raise

    def test_report_returns_self(self, returns_series) -> None:
        bench = Benchmark(returns_series)
        bench.detect_regimes(n_regimes=2).score(n_bootstrap=100)
        result = bench.report()
        assert result is bench


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------

class TestBenchmarkExport:
    def test_raises_if_not_scored(self, returns_series, tmp_path) -> None:
        bench = Benchmark(returns_series)
        with pytest.raises(RuntimeError, match="score"):
            bench.export(tmp_path)

    def test_creates_csv_files(self, returns_series, tmp_path) -> None:
        bench = Benchmark(returns_series)
        bench.detect_regimes(n_regimes=2).score(n_bootstrap=100)
        written = bench.export(tmp_path)
        csv_files = list(tmp_path.rglob("*.csv"))
        assert len(csv_files) >= 1

    def test_creates_png_files(self, returns_series, tmp_path) -> None:
        bench = Benchmark(returns_series)
        bench.detect_regimes(n_regimes=2).score(n_bootstrap=100)
        bench.export(tmp_path)
        png_files = list(tmp_path.rglob("*.png"))
        assert len(png_files) >= 1

    def test_written_dict_not_empty(self, returns_series, tmp_path) -> None:
        bench = Benchmark(returns_series)
        bench.detect_regimes(n_regimes=2).score(n_bootstrap=100)
        written = bench.export(tmp_path)
        assert len(written) > 0
