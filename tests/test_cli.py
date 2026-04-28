"""
Tests for stratbench.cli using Click's test runner.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from stratbench.cli import main


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_csv(tmp_path, name: str = "returns.csv", n: int = 504, seed: int = 0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    returns = pd.Series(rng.normal(0.0005, 0.01, n), index=dates, name="returns")
    path = tmp_path / name
    returns.reset_index().rename(columns={"index": "date"}).to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# stratbench run
# ---------------------------------------------------------------------------

class TestRunCommand:
    def test_run_basic(self, tmp_path) -> None:
        csv = _write_csv(tmp_path)
        runner = CliRunner()
        result = runner.invoke(main, [
            "run",
            "--input", str(csv),
            "--name", "TestStrat",
            "--regimes", "2",
            "--bootstrap-samples", "100",
        ])
        assert result.exit_code == 0, result.output

    def test_run_with_output_dir(self, tmp_path) -> None:
        csv = _write_csv(tmp_path)
        out_dir = tmp_path / "output"
        runner = CliRunner()
        result = runner.invoke(main, [
            "run",
            "--input", str(csv),
            "--regimes", "2",
            "--bootstrap-samples", "100",
            "--output", str(out_dir),
        ])
        assert result.exit_code == 0, result.output
        assert out_dir.exists()
        csv_files = list(out_dir.rglob("*.csv"))
        assert len(csv_files) >= 1

    def test_run_missing_input_fails(self, tmp_path) -> None:
        runner = CliRunner()
        result = runner.invoke(main, [
            "run",
            "--input", str(tmp_path / "nonexistent.csv"),
        ])
        assert result.exit_code != 0

    def test_run_with_no_bootstrap(self, tmp_path) -> None:
        csv = _write_csv(tmp_path)
        runner = CliRunner()
        result = runner.invoke(main, [
            "run",
            "--input", str(csv),
            "--regimes", "2",
            "--no-bootstrap",
        ])
        assert result.exit_code == 0, result.output

    def test_run_shows_strategy_name_in_output(self, tmp_path) -> None:
        csv = _write_csv(tmp_path)
        runner = CliRunner()
        result = runner.invoke(main, [
            "run",
            "--input", str(csv),
            "--name", "SuperAlpha",
            "--regimes", "2",
            "--no-bootstrap",
        ])
        assert result.exit_code == 0, result.output
        assert "SuperAlpha" in result.output

    def test_run_invalid_regimes_count(self, tmp_path) -> None:
        csv = _write_csv(tmp_path)
        runner = CliRunner()
        result = runner.invoke(main, [
            "run",
            "--input", str(csv),
            "--regimes", "1",  # below minimum of 2
        ])
        assert result.exit_code != 0


# ---------------------------------------------------------------------------
# stratbench compare
# ---------------------------------------------------------------------------

class TestCompareCommand:
    def test_compare_two_strategies(self, tmp_path) -> None:
        csv1 = _write_csv(tmp_path, "strat1.csv", seed=1)
        csv2 = _write_csv(tmp_path, "strat2.csv", seed=2)
        runner = CliRunner()
        result = runner.invoke(main, [
            "compare",
            "--inputs", str(csv1),
            "--inputs", str(csv2),
            "--regimes", "2",
            "--bootstrap-samples", "100",
        ])
        assert result.exit_code == 0, result.output

    def test_compare_with_names(self, tmp_path) -> None:
        csv1 = _write_csv(tmp_path, "strat1.csv", seed=1)
        csv2 = _write_csv(tmp_path, "strat2.csv", seed=2)
        runner = CliRunner()
        result = runner.invoke(main, [
            "compare",
            "--inputs", str(csv1),
            "--inputs", str(csv2),
            "--names", "MomentumAlpha",
            "--names", "MeanRev",
            "--regimes", "2",
            "--bootstrap-samples", "100",
        ])
        assert result.exit_code == 0, result.output
        assert "MomentumAlpha" in result.output

    def test_compare_single_input_fails(self, tmp_path) -> None:
        csv = _write_csv(tmp_path)
        runner = CliRunner()
        result = runner.invoke(main, [
            "compare",
            "--inputs", str(csv),
        ])
        assert result.exit_code != 0

    def test_compare_with_output(self, tmp_path) -> None:
        csv1 = _write_csv(tmp_path, "strat1.csv", seed=1)
        csv2 = _write_csv(tmp_path, "strat2.csv", seed=2)
        out_dir = tmp_path / "comparison_out"
        runner = CliRunner()
        result = runner.invoke(main, [
            "compare",
            "--inputs", str(csv1),
            "--inputs", str(csv2),
            "--regimes", "2",
            "--bootstrap-samples", "100",
            "--output", str(out_dir),
        ])
        assert result.exit_code == 0, result.output
        assert out_dir.exists()

    def test_compare_three_strategies(self, tmp_path) -> None:
        csvs = [_write_csv(tmp_path, f"s{i}.csv", seed=i) for i in range(3)]
        runner = CliRunner()
        args = ["compare", "--regimes", "2", "--bootstrap-samples", "100"]
        for c in csvs:
            args += ["--inputs", str(c)]
        result = runner.invoke(main, args)
        assert result.exit_code == 0, result.output


# ---------------------------------------------------------------------------
# Version flag
# ---------------------------------------------------------------------------

class TestVersionFlag:
    def test_version_flag(self) -> None:
        runner = CliRunner()
        result = runner.invoke(main, ["--version"])
        assert result.exit_code == 0
        assert "0.1.0" in result.output
