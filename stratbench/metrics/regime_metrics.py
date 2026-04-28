"""
Per-regime metric aggregation.

Given a return series and a corresponding integer label array (one label per
period), computes core metrics for each distinct regime label.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from stratbench.metrics.core import compute_all


def compute_regime_metrics(
    returns: NDArray[np.float64],
    regime_labels: NDArray[np.int32],
    benchmark_returns: NDArray[np.float64] | None = None,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    min_periods: int = 20,
) -> dict[int, dict[str, float]]:
    """
    Compute core performance metrics separately for each regime.

    Parameters
    ----------
    returns : NDArray[np.float64]
        Full per-period return series.
    regime_labels : NDArray[np.int32]
        Integer label per period (same length as *returns*).
        Label -1 is treated as "unclassified" and is skipped.
    benchmark_returns : NDArray[np.float64] | None
        Optional benchmark returns (same length as *returns*).
    risk_free_rate : float
        Annualised risk-free rate.
    periods_per_year : int
        Trading periods per year.
    min_periods : int
        Minimum number of periods a regime segment must have to be scored.
        Regimes with fewer periods are returned with NaN metrics.

    Returns
    -------
    dict[int, dict[str, float]]
        Outer key: regime label (int).
        Inner dict: metric name -> value (same schema as ``compute_all``).

    Raises
    ------
    ValueError
        If *returns* and *regime_labels* have different lengths.
    """
    if len(returns) != len(regime_labels):
        raise ValueError(
            f"returns length ({len(returns)}) != regime_labels length ({len(regime_labels)})"
        )

    unique_labels = np.unique(regime_labels)
    results: dict[int, dict[str, float]] = {}

    for label in unique_labels:
        label = int(label)
        if label == -1:
            continue  # skip unclassified periods

        mask = regime_labels == label
        regime_returns = returns[mask]

        if len(regime_returns) < min_periods:
            # Not enough data — fill with NaN
            nan_metrics: dict[str, float] = {
                "annualised_return": np.nan,
                "annualised_volatility": np.nan,
                "sharpe_ratio": np.nan,
                "sortino_ratio": np.nan,
                "calmar_ratio": np.nan,
                "max_drawdown": np.nan,
                "max_drawdown_duration": np.nan,
                "avg_recovery_periods": np.nan,
                "n_drawdown_episodes": np.nan,
                "win_rate": np.nan,
                "profit_factor": np.nan,
                "value_at_risk_95": np.nan,
                "cvar_95": np.nan,
                "cornish_fisher_var_95": np.nan,
                "omega_ratio": np.nan,
                "tail_ratio": np.nan,
                "skewness": np.nan,
                "excess_kurtosis": np.nan,
            }
            if benchmark_returns is not None:
                nan_metrics["alpha"] = np.nan
                nan_metrics["beta"] = np.nan
                nan_metrics["information_ratio"] = np.nan
                nan_metrics["treynor_ratio"] = np.nan
            results[label] = nan_metrics
            continue

        bm_regime = benchmark_returns[mask] if benchmark_returns is not None else None

        try:
            metrics = compute_all(
                regime_returns,
                bm_regime,
                risk_free_rate,
                periods_per_year,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to compute metrics for regime {label}: {exc}"
            ) from exc

        results[label] = metrics

    return results


def regime_coverage(regime_labels: NDArray[np.int32]) -> dict[int, float]:
    """
    Fraction of total periods occupied by each regime.

    Parameters
    ----------
    regime_labels : NDArray[np.int32]
        Integer label per period.

    Returns
    -------
    dict[int, float]
        Regime label -> fraction of total periods (excludes label -1).
    """
    total = len(regime_labels)
    if total == 0:
        return {}
    unique, counts = np.unique(regime_labels, return_counts=True)
    return {
        int(label): float(count / total)
        for label, count in zip(unique, counts)
        if int(label) != -1
    }


def regime_transition_matrix(regime_labels: NDArray[np.int32]) -> dict[tuple[int, int], float]:
    """
    Empirical regime transition probability matrix.

    Parameters
    ----------
    regime_labels : NDArray[np.int32]
        Integer label per period.

    Returns
    -------
    dict[tuple[int, int], float]
        (from_regime, to_regime) -> transition probability.
    """
    labels = regime_labels[regime_labels != -1]
    if len(labels) < 2:
        return {}

    sorted(set(labels.tolist()))
    counts: dict[tuple[int, int], int] = {}

    for from_r, to_r in zip(labels[:-1], labels[1:]):
        key = (int(from_r), int(to_r))
        counts[key] = counts.get(key, 0) + 1

    row_totals: dict[int, int] = {}
    for (from_r, _), count in counts.items():
        row_totals[from_r] = row_totals.get(from_r, 0) + count

    return {
        (from_r, to_r): count / row_totals[from_r]
        for (from_r, to_r), count in counts.items()
    }

def regime_sojourn_times(regime_labels: NDArray[np.int32]) -> dict[int, float]:
    """
    Expected sojourn time per regime: 1 / (1 - p_ii) periods.

    The sojourn time is the expected consecutive periods in a regime before
    transitioning out. Derived from the diagonal of the empirical transition
    matrix: E[sojourn | regime i] = 1 / (1 - p_{ii}).

    More interpretable than raw self-transition counts.

    Parameters
    ----------
    regime_labels : NDArray[np.int32]
        Integer label per period.

    Returns
    -------
    dict[int, float]
        Regime label -> expected sojourn time in periods.
        np.inf for absorbing states (p_ii == 1).
    """
    tm = regime_transition_matrix(regime_labels)
    labels_set = {from_r for (from_r, _) in tm.keys()}
    result: dict[int, float] = {}
    for lbl in labels_set:
        p_self = tm.get((lbl, lbl), 0.0)
        if p_self >= 1.0:
            result[lbl] = np.inf
        else:
            result[lbl] = float(1.0 / (1.0 - p_self))
    return result
