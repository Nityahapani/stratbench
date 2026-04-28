"""
Shared pytest fixtures for StratBench tests.

All fixtures generate synthetic data deterministically using numpy's
default_rng so tests are fully reproducible without any external files.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

N_PERIODS = 504          # ~2 years of daily data
SEED = 42
PERIODS_PER_YEAR = 252


# ---------------------------------------------------------------------------
# Raw array fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    """Seeded random generator — session-scoped for speed."""
    return np.random.default_rng(SEED)


@pytest.fixture(scope="session")
def returns_array(rng: np.random.Generator) -> NDArray[np.float64]:
    """504 daily returns ~ N(0.0005, 0.01)."""
    return rng.normal(0.0005, 0.01, N_PERIODS).astype(np.float64)


@pytest.fixture(scope="session")
def benchmark_array(rng: np.random.Generator) -> NDArray[np.float64]:
    """504 daily benchmark returns ~ N(0.0003, 0.008)."""
    return rng.normal(0.0003, 0.008, N_PERIODS).astype(np.float64)


@pytest.fixture(scope="session")
def short_returns_array(rng: np.random.Generator) -> NDArray[np.float64]:
    """30 daily returns — used for edge-case tests."""
    return rng.normal(0.0003, 0.012, 30).astype(np.float64)


@pytest.fixture(scope="session")
def bear_returns_array(rng: np.random.Generator) -> NDArray[np.float64]:
    """504 returns with negative mean — simulates a bear-heavy period."""
    return rng.normal(-0.0004, 0.018, N_PERIODS).astype(np.float64)


# ---------------------------------------------------------------------------
# pandas Series fixtures (DatetimeIndex)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def date_index() -> pd.DatetimeIndex:
    """Business-day DatetimeIndex of length N_PERIODS."""
    return pd.date_range("2020-01-01", periods=N_PERIODS, freq="B")


@pytest.fixture(scope="session")
def returns_series(
    returns_array: NDArray[np.float64],
    date_index: pd.DatetimeIndex,
) -> pd.Series:
    """Pandas Series of daily returns with DatetimeIndex."""
    return pd.Series(returns_array, index=date_index, name="returns")


@pytest.fixture(scope="session")
def benchmark_series(
    benchmark_array: NDArray[np.float64],
    date_index: pd.DatetimeIndex,
) -> pd.Series:
    """Pandas Series of benchmark returns with DatetimeIndex."""
    return pd.Series(benchmark_array, index=date_index, name="benchmark")


@pytest.fixture(scope="session")
def returns_dataframe(
    returns_array: NDArray[np.float64],
    date_index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Single-column DataFrame of returns with DatetimeIndex."""
    return pd.DataFrame({"daily_return": returns_array}, index=date_index)


# ---------------------------------------------------------------------------
# CSV fixture (written to tmp_path)
# ---------------------------------------------------------------------------

@pytest.fixture
def returns_csv(tmp_path: "Path", returns_series: pd.Series) -> "Path":
    """Write returns_series to a temp CSV and return its path."""
    path = tmp_path / "returns.csv"
    returns_series.reset_index().rename(columns={"index": "date"}).to_csv(path, index=False)
    return path


@pytest.fixture
def multi_returns_csvs(
    tmp_path: "Path",
    date_index: pd.DatetimeIndex,
) -> dict[str, "Path"]:
    """Write three strategy CSVs to tmp_path and return name->path mapping."""
    rng = np.random.default_rng(99)
    paths: dict[str, "Path"] = {}
    params = {
        "momentum":  (0.0007, 0.013),
        "mean_rev":  (0.0003, 0.008),
        "ml_alpha":  (0.0005, 0.010),
    }
    for name, (mu, sigma) in params.items():
        rets = pd.Series(rng.normal(mu, sigma, len(date_index)), index=date_index, name="returns")
        path = tmp_path / f"{name}.csv"
        rets.reset_index().rename(columns={"index": "date"}).to_csv(path, index=False)
        paths[name] = path
    return paths


# ---------------------------------------------------------------------------
# Regime label fixture
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def regime_labels_array(returns_array: NDArray[np.float64]) -> NDArray[np.int32]:
    """
    Fit a RegimeDetector on returns_array and return labels.
    Session-scoped to avoid re-fitting the HMM repeatedly.
    """
    from stratbench.regimes.detector import RegimeDetector
    detector = RegimeDetector(n_regimes=3, random_state=SEED)
    detector.fit(returns_array)
    return detector.labels_
