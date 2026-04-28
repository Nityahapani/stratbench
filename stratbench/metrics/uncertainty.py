"""
Bootstrap confidence intervals — StratBench v0.3.0.

Bootstrap method selection
--------------------------
* Circular block bootstrap (Politis & Romano 1992) for autocorrelation-sensitive
  metrics (Sharpe, Sortino, Calmar, return, volatility, etc.).
* Optimal block length: 1.75 * n^(1/3) per Politis & White (2004), which is
  the asymptotically optimal constant for spectral density-based estimators.
  Previous version used the unscaled n^(1/3) which is suboptimal.
* IID bootstrap for permutation-invariant metrics (VaR, CVaR, CF-VaR,
  win rate, skewness, kurtosis, tail ratio, profit factor, omega ratio).
* inf values from profit_factor (no-loss samples) are handled explicitly:
  they are not discarded but treated as a one-sided bound — the CI upper
  bound becomes np.inf rather than being silently biased downward.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from numpy.typing import NDArray

from stratbench.metrics.core import compute_all

# Metrics that are permutation-invariant — IID bootstrap is correct
_ORDER_INVARIANT_METRICS = {
    "win_rate",
    "value_at_risk_95",
    "cvar_95",
    "cornish_fisher_var_95",
    "skewness",
    "excess_kurtosis",
    "tail_ratio",
    "omega_ratio",
    "profit_factor",
}


def _optimal_block_length(n: int) -> int:
    """
    Asymptotically optimal block length: 1.75 * n^(1/3).

    Politis & White (2004) establish that the constant 1.75 minimises
    the mean-squared error of the spectral density estimator underlying
    the block bootstrap. Clamped to [2, n//4].
    """
    bl = max(2, int(round(1.75 * n ** (1.0 / 3.0))))
    return min(bl, max(2, n // 4))


def _circular_block_bootstrap_indices(
    n: int,
    block_length: int,
    n_bootstrap: int,
    rng: np.random.Generator,
) -> NDArray[np.int64]:
    """
    Generate (n_bootstrap, n) index arrays for circular block bootstrap.

    Draws ceil(n / block_length) uniformly random start positions in [0, n),
    appends block_length consecutive indices (modulo n for circularity),
    then trims to exactly n observations per resample.
    """
    n_blocks = int(np.ceil(n / block_length))
    starts = rng.integers(0, n, size=(n_bootstrap, n_blocks))
    offsets = np.arange(block_length)
    # shape: (n_bootstrap, n_blocks, block_length)
    indices = (starts[:, :, np.newaxis] + offsets[np.newaxis, np.newaxis, :]) % n
    return indices.reshape(n_bootstrap, -1)[:, :n].astype(np.int64)


def bootstrap_ci(
    returns: NDArray[np.float64],
    metric_fn: Callable[[NDArray[np.float64]], float],
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    random_state: int | None = 42,
    use_block_bootstrap: bool = True,
    block_length: int | None = None,
) -> tuple[float, float, float]:
    """
    Confidence interval for a scalar metric via bootstrap.

    Parameters
    ----------
    returns : NDArray[np.float64]
        Per-period return series.
    metric_fn : Callable
        Function mapping returns array → scalar metric.
    n_bootstrap : int
        Number of resamples (>= 100).
    confidence_level : float
        CI level, e.g. 0.95.
    random_state : int | None
        Seed for reproducibility.
    use_block_bootstrap : bool
        If True, use circular block bootstrap (default). If False, use IID.
    block_length : int | None
        Block length override. Defaults to 1.75 * n^(1/3).

    Returns
    -------
    tuple[float, float, float]
        (point_estimate, lower_bound, upper_bound)
    """
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}")
    if n_bootstrap < 100:
        raise ValueError(f"n_bootstrap must be >= 100, got {n_bootstrap}")

    rng = np.random.default_rng(random_state)
    n = len(returns)
    point_estimate = metric_fn(returns)

    if use_block_bootstrap:
        bl = block_length if block_length is not None else _optimal_block_length(n)
        all_indices = _circular_block_bootstrap_indices(n, bl, n_bootstrap, rng)
    else:
        all_indices = rng.integers(0, n, size=(n_bootstrap, n))

    bootstrap_stats = np.empty(n_bootstrap)
    for i, indices in enumerate(all_indices):
        sample = returns[indices]
        try:
            bootstrap_stats[i] = metric_fn(sample)
        except Exception:
            bootstrap_stats[i] = np.nan

    # Separate out inf values (profit_factor with no-loss samples)
    finite_mask = np.isfinite(bootstrap_stats)
    inf_mask = np.isposinf(bootstrap_stats)
    valid_finite = bootstrap_stats[finite_mask]
    n_inf = int(inf_mask.sum())
    n_valid = len(valid_finite) + n_inf

    if n_valid < n_bootstrap * 0.5:
        return point_estimate, np.nan, np.nan

    alpha = (1.0 - confidence_level) / 2.0
    lower = float(np.percentile(valid_finite, alpha * 100.0)) if len(valid_finite) > 0 else np.nan
    # If > (1 - alpha) fraction of samples are inf, upper bound is inf
    if n_inf / n_bootstrap >= (1.0 - alpha):
        upper = np.inf
    elif len(valid_finite) > 0:
        upper = float(np.percentile(valid_finite, (1.0 - alpha) * 100.0))
    else:
        upper = np.nan

    return point_estimate, lower, upper


def bootstrap_all_metrics(
    returns: NDArray[np.float64],
    benchmark_returns: NDArray[np.float64] | None = None,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    random_state: int | None = 42,
    block_length: int | None = None,
) -> dict[str, dict[str, float]]:
    """
    Bootstrap CIs for all core metrics using appropriate method per metric.

    Autocorrelation-sensitive metrics: circular block bootstrap with optimal
    block length 1.75*n^(1/3) (Politis & White 2004).
    Order-invariant metrics: IID bootstrap.

    Parameters
    ----------
    returns : NDArray[np.float64]
        Per-period returns.
    benchmark_returns : NDArray[np.float64] | None
        Optional benchmark returns.
    risk_free_rate : float
        Annualised risk-free rate.
    periods_per_year : int
        Trading periods per year.
    n_bootstrap : int
        Number of resamples.
    confidence_level : float
        CI level.
    random_state : int | None
        Seed.
    block_length : int | None
        Block length override. Defaults to 1.75*n^(1/3).

    Returns
    -------
    dict[str, dict[str, float]]
        metric_name -> {"point": float, "lower": float, "upper": float}
    """
    n = len(returns)
    rng = np.random.default_rng(random_state)
    bl = block_length if block_length is not None else _optimal_block_length(n)

    block_indices = _circular_block_bootstrap_indices(n, bl, n_bootstrap, rng)
    iid_indices = rng.integers(0, n, size=(n_bootstrap, n))

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        point_metrics = compute_all(
            returns, benchmark_returns, risk_free_rate, periods_per_year
        )

    metric_names = list(point_metrics.keys())
    # Store finite and inf counts separately per metric
    distributions: dict[str, list[float]] = {k: [] for k in metric_names}
    inf_counts: dict[str, int] = {k: 0 for k in metric_names}

    for i in range(n_bootstrap):
        block_sample = returns[block_indices[i]]
        iid_sample = returns[iid_indices[i]]
        bm_block = (
            benchmark_returns[block_indices[i]]
            if benchmark_returns is not None else None
        )
        bm_iid = (
            benchmark_returns[iid_indices[i]]
            if benchmark_returns is not None else None
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            try:
                block_m = compute_all(block_sample, bm_block, risk_free_rate, periods_per_year)
            except Exception:
                block_m = {}
            try:
                iid_m = compute_all(iid_sample, bm_iid, risk_free_rate, periods_per_year)
            except Exception:
                iid_m = {}

        for k in metric_names:
            src = iid_m if k in _ORDER_INVARIANT_METRICS else block_m
            val = src.get(k, np.nan)
            if val is None:
                val = np.nan
            fval = float(val)
            if np.isposinf(fval):
                inf_counts[k] += 1
            elif np.isfinite(fval):
                distributions[k].append(fval)

    alpha = (1.0 - confidence_level) / 2.0
    results: dict[str, dict[str, float]] = {}
    for k in metric_names:
        point = point_metrics[k]
        finite_dist = np.array(distributions[k], dtype=np.float64)
        n_inf = inf_counts[k]
        n_total_valid = len(finite_dist) + n_inf

        if n_total_valid < n_bootstrap * 0.5:
            results[k] = {"point": point, "lower": np.nan, "upper": np.nan}
            continue

        lower = float(np.percentile(finite_dist, alpha * 100.0)) if len(finite_dist) > 0 else np.nan
        if n_inf / n_bootstrap >= (1.0 - alpha):
            upper = np.inf
        elif len(finite_dist) > 0:
            upper = float(np.percentile(finite_dist, (1.0 - alpha) * 100.0))
        else:
            upper = np.nan

        results[k] = {"point": point, "lower": lower, "upper": upper}

    return results
