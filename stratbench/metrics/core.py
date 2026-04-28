"""
Core performance metrics — StratBench v0.3.0.

Scientific design decisions (documented at point of implementation)
-------------------------------------------------------------------
* annualised_return: log-sum for numerical stability (avoids cumprod overflow
  on long/high-return series); equivalent to geometric mean for finite returns.
* _drawdown_series: log-cumsum on the wealth path, converted back at the end;
  avoids cumprod overflow and preserves exact drawdown values.
* sharpe_ratio: sqrt(T) annualisation; Lo (2002) correction divides by
  sqrt(1 + 2*rho*(q-1)/q), which REDUCES Sharpe for rho>0 (previous version
  had numerator/denominator inverted).
* sortino_ratio: semi-deviation over ALL periods (Sortino & van der Meer 1991),
  not std of negatives-only (which inflates the ratio).
* calmar_ratio: 36-month trailing window (Young 1991); boundary fixed to >= so
  a series of exactly 756 periods uses the trailing window not the full series.
* alpha_beta: linear annualisation of OLS intercept (additive model).
* cvar: coherent risk measure (Artzner et al. 1999); reported alongside VaR.
* omega_ratio: threshold parameter documented and enforced as per-period.
* cornish_fisher_var: parametric VaR for small samples where historical
  simulation is unreliable (< 100 observations in tail).
* information_ratio: active-return Sharpe vs benchmark.
* treynor_ratio: excess return per unit of systematic risk.
* skewness / excess_kurtosis: validated against scipy (unbiased, Fisher).
* drawdown_stats: MDD + duration + recovery + episode count.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _validate_returns(returns: NDArray[np.float64], name: str = "returns") -> None:
    if returns.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {returns.shape}")
    if len(returns) == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(returns).all():
        raise ValueError(f"{name} contains NaN or Inf values")


def _log_wealth(returns: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Log-cumulative wealth: sum of log(1+r_t).

    Using log avoids cumprod overflow for long/high-return series.
    clip avoids log(0) on -100% returns (total ruin handled separately).
    """
    return np.cumsum(np.log1p(np.clip(returns, -0.9999999, None)))


def _drawdown_series(returns: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Geometric drawdown series on the log-wealth path.

    DD_t = exp(logW_t - max_{s<=t} logW_s) - 1

    The running maximum is computed relative to an initial log-wealth of 0
    (representing $1 at inception), so a total loss in period 1 correctly
    gives DD = exp(-inf - 0) = 0 - 1 = -1.0 (clamped from below).
    Numerically stable for arbitrarily long series.
    """
    log_w = _log_wealth(returns)
    # Prepend 0.0 (log of initial $1) so the running max starts at 1.0
    log_w_with_init = np.concatenate([[0.0], log_w])
    log_running_max = np.maximum.accumulate(log_w_with_init)[1:]
    dd = np.expm1(log_w - log_running_max)  # expm1(x) = exp(x) - 1, exact near 0
    return np.clip(dd, -1.0, 0.0)


# ---------------------------------------------------------------------------
# Public metrics
# ---------------------------------------------------------------------------

def annualised_return(
    returns: NDArray[np.float64],
    periods_per_year: int = 252,
) -> float:
    """
    Compound Annualised Growth Rate (CAGR) via log-sum for numerical stability.

    CAGR = exp(mean(log(1+r)) * T) - 1

    Using log avoids cumprod overflow for long or high-return series while
    being exactly equivalent to the geometric mean for finite returns.

    Parameters
    ----------
    returns : NDArray[np.float64]
        Per-period returns.
    periods_per_year : int
        Trading periods per year.

    Returns
    -------
    float
        CAGR as a fraction. -1.0 for total ruin.
    """
    _validate_returns(returns)
    log_gross = np.log1p(np.clip(returns, -0.9999999, None))
    # CAGR = exp(sum(log(1+r)) / n * T) - 1
    return float(np.expm1(log_gross.mean() * periods_per_year))


def annualised_volatility(
    returns: NDArray[np.float64],
    periods_per_year: int = 252,
) -> float:
    """
    Annualised standard deviation (ddof=1 unbiased estimator, sqrt-T scaling).
    """
    _validate_returns(returns)
    return float(returns.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(
    returns: NDArray[np.float64],
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    autocorr_adjust: bool = False,
) -> float:
    """
    Annualised Sharpe ratio.

    Lo (2002) autocorrelation correction
    -------------------------------------
    For IID returns: SR_q = SR_1 * sqrt(q).
    With AR(1) autocorrelation rho:
        SR_q = SR_1 * sqrt(q) / sqrt(1 + 2*rho*(q-1)/q)

    Positive rho REDUCES the annualised Sharpe (the denominator grows),
    reflecting that autocorrelated returns are less diversified across time.
    The previous version had this inverted (multiplied by the sqrt of the
    adjustment factor instead of dividing), which inflated Sharpe for
    positively autocorrelated strategies.

    Parameters
    ----------
    returns : NDArray[np.float64]
        Per-period returns.
    risk_free_rate : float
        Annualised risk-free rate; geometrically de-compounded per-period.
    periods_per_year : int
        252 daily, 52 weekly, 12 monthly.
    autocorr_adjust : bool
        Apply Lo (2002) AR(1) correction. Reduces Sharpe for positive rho.

    Returns
    -------
    float
        Annualised Sharpe ratio; np.nan if std is effectively zero.
    """
    _validate_returns(returns)
    rf_pp = (1.0 + risk_free_rate) ** (1.0 / periods_per_year) - 1.0
    excess = returns - rf_pp
    std = excess.std(ddof=1)
    if std == 0.0 or np.isclose(std, 0.0):
        return np.nan

    sr_per_period = excess.mean() / std

    if autocorr_adjust and len(excess) > 2:
        # Lo (2002): first-order serial correlation estimate
        rho1 = float(np.corrcoef(excess[:-1], excess[1:])[0, 1])
        q = periods_per_year
        # Correction factor: denominator reduces SR for rho > 0
        correction = 1.0 + 2.0 * rho1 * (q - 1) / q
        if correction <= 0.0:
            # Edge case: extreme negative autocorrelation — fall back to naive
            return float(sr_per_period * np.sqrt(q))
        return float(sr_per_period * np.sqrt(q) / np.sqrt(correction))

    return float(sr_per_period * np.sqrt(periods_per_year))


def sortino_ratio(
    returns: NDArray[np.float64],
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    mar: float | None = None,
) -> float:
    """
    Annualised Sortino ratio with correct semi-deviation denominator.

    SemiDev = sqrt(mean(min(excess_t, 0)^2)) over ALL periods.
    (Sortino & van der Meer 1991; Rollinger & Hoffman 2013)

    Parameters
    ----------
    returns : NDArray[np.float64]
        Per-period returns.
    risk_free_rate : float
        Annualised risk-free rate; de-compounded per-period.
    periods_per_year : int
        Trading periods per year.
    mar : float | None
        Annualised minimum acceptable return. Defaults to risk_free_rate.

    Returns
    -------
    float
        Annualised Sortino ratio; np.nan if semi-deviation is zero.
    """
    _validate_returns(returns)
    target = mar if mar is not None else risk_free_rate
    target_pp = (1.0 + target) ** (1.0 / periods_per_year) - 1.0
    excess = returns - target_pp
    semi_dev = np.sqrt((np.minimum(excess, 0.0) ** 2).mean())
    if semi_dev == 0.0 or np.isclose(semi_dev, 0.0):
        return np.nan
    return float((excess.mean() / semi_dev) * np.sqrt(periods_per_year))


def max_drawdown(returns: NDArray[np.float64]) -> float:
    """Maximum drawdown on the geometric wealth path (negative fraction)."""
    _validate_returns(returns)
    return float(_drawdown_series(returns).min())


def drawdown_stats(returns: NDArray[np.float64]) -> dict[str, float]:
    """
    Extended drawdown statistics: MDD, max duration, avg recovery, episode count.

    Parameters
    ----------
    returns : NDArray[np.float64]
        Per-period returns.

    Returns
    -------
    dict[str, float]
        max_drawdown, max_drawdown_duration, avg_recovery_periods,
        n_drawdown_episodes. Duration in same units as input periods.
    """
    _validate_returns(returns)
    dd = _drawdown_series(returns)
    mdd = float(dd.min())
    n = len(dd)

    in_dd = dd < 0.0
    episodes: list[int] = []
    i = 0
    while i < n:
        if in_dd[i]:
            start = i
            while i < n and in_dd[i]:
                i += 1
            episodes.append(i - start)
        else:
            i += 1

    if not episodes:
        return {
            "max_drawdown": 0.0,
            "max_drawdown_duration": 0.0,
            "avg_recovery_periods": 0.0,
            "n_drawdown_episodes": 0.0,
        }
    return {
        "max_drawdown": mdd,
        "max_drawdown_duration": float(max(episodes)),
        "avg_recovery_periods": float(np.mean(episodes)),
        "n_drawdown_episodes": float(len(episodes)),
    }


def calmar_ratio(
    returns: NDArray[np.float64],
    periods_per_year: int = 252,
    window_periods: int | None = None,
) -> float:
    """
    Calmar ratio: CAGR / |MDD| over trailing 36-month window (Young 1991).

    Boundary fix: uses trailing window when len(returns) >= window_periods
    (previous version used >, so a series of exactly window_periods length
    incorrectly fell back to full-history mode).

    Parameters
    ----------
    returns : NDArray[np.float64]
        Per-period returns.
    periods_per_year : int
        Trading periods per year.
    window_periods : int | None
        Lookback in periods. Default: 3 * periods_per_year (36 months).

    Returns
    -------
    float
        Calmar ratio; np.nan if max drawdown is zero.
    """
    _validate_returns(returns)
    wp = window_periods if window_periods is not None else 3 * periods_per_year
    # Fixed: >= so boundary case (len == wp) correctly uses trailing window
    window_r = returns[-wp:] if len(returns) >= wp else returns
    mdd = max_drawdown(window_r)
    if mdd == 0.0:
        return np.nan
    return float(annualised_return(window_r, periods_per_year) / abs(mdd))


def win_rate(returns: NDArray[np.float64]) -> float:
    """Fraction of periods with strictly positive return."""
    _validate_returns(returns)
    return float((returns > 0.0).mean())


def profit_factor(returns: NDArray[np.float64]) -> float:
    """
    Gross profit / gross loss on the return series.

    Returns np.inf if no losing periods; np.nan if no winning periods.
    Note: operates on per-period returns, not trade-level dollar P&L.
    """
    _validate_returns(returns)
    gains = returns[returns > 0.0].sum()
    losses = abs(returns[returns < 0.0].sum())
    if gains == 0.0:
        return np.nan
    if losses == 0.0:
        return np.inf
    return float(gains / losses)


def alpha_beta(
    returns: NDArray[np.float64],
    benchmark_returns: NDArray[np.float64],
    periods_per_year: int = 252,
) -> tuple[float, float]:
    """
    Jensen's alpha and market beta via OLS.

    Alpha is linearised: alpha_ann = alpha_daily * periods_per_year.
    Compounding an additive OLS intercept is incorrect.

    Parameters
    ----------
    returns : NDArray[np.float64]
        Strategy per-period returns.
    benchmark_returns : NDArray[np.float64]
        Benchmark per-period returns, same length.
    periods_per_year : int
        Used to annualise alpha linearly.

    Returns
    -------
    tuple[float, float]
        (annualised_alpha, beta)
    """
    _validate_returns(returns, "returns")
    _validate_returns(benchmark_returns, "benchmark_returns")
    if len(returns) != len(benchmark_returns):
        raise ValueError(
            f"returns length {len(returns)} != "
            f"benchmark_returns length {len(benchmark_returns)}"
        )
    X = np.column_stack([np.ones(len(benchmark_returns)), benchmark_returns])
    coeffs, *_ = np.linalg.lstsq(X, returns, rcond=None)
    raw_alpha, beta = coeffs[0], coeffs[1]
    return float(raw_alpha * periods_per_year), float(beta)


def information_ratio(
    returns: NDArray[np.float64],
    benchmark_returns: NDArray[np.float64],
    periods_per_year: int = 252,
) -> float:
    """
    Information Ratio: annualised active return / tracking error.

    IR = mean(r - bm) / std(r - bm, ddof=1) * sqrt(T)

    The IR measures how efficiently a manager converts active risk (tracking
    error) into active return. Unlike alpha, it does not control for beta —
    it is a direct measure of skill vs the chosen benchmark.

    Parameters
    ----------
    returns : NDArray[np.float64]
        Strategy per-period returns.
    benchmark_returns : NDArray[np.float64]
        Benchmark per-period returns, same length.
    periods_per_year : int
        Trading periods per year.

    Returns
    -------
    float
        Annualised Information Ratio; np.nan if tracking error is zero.
    """
    _validate_returns(returns, "returns")
    _validate_returns(benchmark_returns, "benchmark_returns")
    if len(returns) != len(benchmark_returns):
        raise ValueError(
            f"returns length {len(returns)} != "
            f"benchmark_returns length {len(benchmark_returns)}"
        )
    active = returns - benchmark_returns
    te = active.std(ddof=1)
    if te == 0.0 or np.isclose(te, 0.0):
        return np.nan
    return float(active.mean() / te * np.sqrt(periods_per_year))


def treynor_ratio(
    returns: NDArray[np.float64],
    benchmark_returns: NDArray[np.float64],
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """
    Treynor Ratio: annualised excess return per unit of systematic (beta) risk.

    Treynor = (CAGR - rf) / beta

    Complements Sharpe (which uses total risk) by attributing return only to
    the systematic component. Useful for comparing strategies in a portfolio
    where idiosyncratic risk is diversified away.

    Parameters
    ----------
    returns : NDArray[np.float64]
        Strategy per-period returns.
    benchmark_returns : NDArray[np.float64]
        Benchmark per-period returns, same length.
    risk_free_rate : float
        Annualised risk-free rate.
    periods_per_year : int
        Trading periods per year.

    Returns
    -------
    float
        Treynor ratio; np.nan if beta is effectively zero.
    """
    _validate_returns(returns, "returns")
    _validate_returns(benchmark_returns, "benchmark_returns")
    _, beta = alpha_beta(returns, benchmark_returns, periods_per_year)
    if beta == 0.0 or np.isclose(beta, 0.0):
        return np.nan
    ann_ret = annualised_return(returns, periods_per_year)
    return float((ann_ret - risk_free_rate) / beta)


def value_at_risk(
    returns: NDArray[np.float64],
    confidence_level: float = 0.95,
    min_tail_obs: int = 3,
) -> float:
    """
    Historical Value at Risk (negative float = loss).

    Warns when the number of tail observations is below *min_tail_obs*,
    indicating that the historical estimate is unreliable. In such cases,
    use ``cornish_fisher_var`` for a parametric alternative.

    Parameters
    ----------
    returns : NDArray[np.float64]
        Per-period returns.
    confidence_level : float
        e.g. 0.95 for 95% VaR.
    min_tail_obs : int
        Minimum observations in the tail. Warns if fewer are present.

    Returns
    -------
    float
        VaR as a negative fraction.
    """
    _validate_returns(returns)
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(
            f"confidence_level must be in (0, 1), got {confidence_level}"
        )
    n_tail = int(np.floor((1.0 - confidence_level) * len(returns)))
    if n_tail < min_tail_obs:
        import warnings
        warnings.warn(
            f"Historical VaR at {confidence_level:.0%} confidence has only "
            f"{n_tail} tail observation(s) from {len(returns)} total. "
            "Estimate is unreliable. Consider cornish_fisher_var() instead.",
            UserWarning,
            stacklevel=2,
        )
    return float(np.percentile(returns, (1.0 - confidence_level) * 100.0))


def cvar(
    returns: NDArray[np.float64],
    confidence_level: float = 0.95,
) -> float:
    """
    Conditional Value at Risk (CVaR) / Expected Shortfall.

    The expected loss given that the loss exceeds the VaR threshold.
    CVaR is a coherent risk measure (Artzner et al. 1999): sub-additive
    and convex, suitable for portfolio optimisation constraints.

    Parameters
    ----------
    returns : NDArray[np.float64]
        Per-period returns.
    confidence_level : float
        e.g. 0.95 for 95% CVaR (average of worst 5% of returns).

    Returns
    -------
    float
        CVaR as a negative fraction; np.nan if tail is empty.
    """
    _validate_returns(returns)
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(
            f"confidence_level must be in (0, 1), got {confidence_level}"
        )
    var_threshold = value_at_risk(returns, confidence_level, min_tail_obs=1)
    tail = returns[returns <= var_threshold]
    if len(tail) == 0:
        return np.nan
    return float(tail.mean())


def cornish_fisher_var(
    returns: NDArray[np.float64],
    confidence_level: float = 0.95,
) -> float:
    """
    Cornish-Fisher (1937) parametric VaR using skewness and kurtosis adjustment.

    Extends the Gaussian VaR by adjusting the critical value for the
    empirical skewness and excess kurtosis of the return distribution.
    More reliable than historical VaR when the sample is small (< ~100
    observations in the tail) because it uses all available moment information
    rather than just the empirical tail quantile.

    CF adjusted z-score:
        z_cf = z + (z²-1)*S/6 + (z³-3z)*K/24 - (2z³-5z)*S²/36

    where z is the standard normal quantile, S is sample skewness,
    K is excess kurtosis.

    Parameters
    ----------
    returns : NDArray[np.float64]
        Per-period returns.
    confidence_level : float
        e.g. 0.95 for 95% VaR.

    Returns
    -------
    float
        Cornish-Fisher VaR as a negative fraction.
    """
    _validate_returns(returns)
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(
            f"confidence_level must be in (0, 1), got {confidence_level}"
        )
    from scipy.stats import norm
    alpha = 1.0 - confidence_level
    z = norm.ppf(alpha)  # standard normal quantile (negative for alpha < 0.5)
    s = skewness(returns)
    k = excess_kurtosis(returns)

    # Handle degenerate cases
    if np.isnan(s):
        s = 0.0
    if np.isnan(k):
        k = 0.0

    # Cornish-Fisher expansion
    z_cf = (
        z
        + (z**2 - 1) * s / 6.0
        + (z**3 - 3.0 * z) * k / 24.0
        - (2.0 * z**3 - 5.0 * z) * s**2 / 36.0
    )

    mu = returns.mean()
    sigma = returns.std(ddof=1)
    return float(mu + sigma * z_cf)


def omega_ratio(
    returns: NDArray[np.float64],
    threshold: float = 0.0,
) -> float:
    """
    Omega ratio (Keating & Shadwick 2002).

    Omega(L) = E[max(r-L, 0)] / E[max(L-r, 0)]

    Uses the full empirical distribution with no parametric assumptions,
    capturing all higher moments that Sharpe ignores.

    Parameters
    ----------
    returns : NDArray[np.float64]
        Per-period returns.
    threshold : float
        Per-period return threshold (e.g. 0.0 or daily risk-free rate).
        Note: this is a per-period value, not an annualised rate.

    Returns
    -------
    float
        Omega ratio; np.inf if no returns below threshold; np.nan if none above.
    """
    _validate_returns(returns)
    gains = np.maximum(returns - threshold, 0.0).sum()
    losses = np.maximum(threshold - returns, 0.0).sum()
    if gains == 0.0:
        return np.nan
    if losses == 0.0:
        return np.inf
    return float(gains / losses)


def tail_ratio(returns: NDArray[np.float64]) -> float:
    """
    P95 / |P5|: right-tail vs left-tail magnitude asymmetry.

    >1: fat right tail (positive skew); <1: fat left tail (negative skew).
    """
    _validate_returns(returns)
    p95 = float(np.percentile(returns, 95))
    p05 = abs(float(np.percentile(returns, 5)))
    if p05 == 0.0:
        return np.nan
    return float(p95 / p05)


def skewness(returns: NDArray[np.float64]) -> float:
    """
    Unbiased sample skewness (Fisher's moment coefficient).

    Validated to match scipy.stats.skew(bias=False) exactly.

    Returns np.nan for n < 3.
    """
    _validate_returns(returns)
    n = len(returns)
    if n < 3:
        return np.nan
    mean = returns.mean()
    std = returns.std(ddof=1)
    if std == 0.0 or np.isclose(std, 0.0):
        return np.nan
    return float(
        (n / ((n - 1) * (n - 2)))
        * np.sum(((returns - mean) / std) ** 3)
    )


def excess_kurtosis(returns: NDArray[np.float64]) -> float:
    """
    Unbiased sample excess kurtosis (Fisher's definition, normal = 0).

    Validated to match scipy.stats.kurtosis(fisher=True, bias=False) exactly.

    Returns np.nan for n < 4.
    """
    _validate_returns(returns)
    n = len(returns)
    if n < 4:
        return np.nan
    mean = returns.mean()
    std = returns.std(ddof=1)
    if std == 0.0 or np.isclose(std, 0.0):
        return np.nan
    k4 = (
        n * (n + 1) / ((n - 1) * (n - 2) * (n - 3))
        * np.sum(((returns - mean) / std) ** 4)
        - 3.0 * (n - 1) ** 2 / ((n - 2) * (n - 3))
    )
    return float(k4)


def compute_all(
    returns: NDArray[np.float64],
    benchmark_returns: NDArray[np.float64] | None = None,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> dict[str, float]:
    """
    Compute the full scientifically rigorous metric set.

    Returns 17–21 metrics depending on whether benchmark_returns is provided.

    Parameters
    ----------
    returns : NDArray[np.float64]
        Per-period returns.
    benchmark_returns : NDArray[np.float64] | None
        Optional benchmark. Enables alpha, beta, information_ratio, treynor_ratio.
    risk_free_rate : float
        Annualised risk-free rate.
    periods_per_year : int
        Trading periods per year.

    Returns
    -------
    dict[str, float]
    """
    dd = drawdown_stats(returns)
    result: dict[str, float] = {
        "annualised_return": annualised_return(returns, periods_per_year),
        "annualised_volatility": annualised_volatility(returns, periods_per_year),
        "sharpe_ratio": sharpe_ratio(returns, risk_free_rate, periods_per_year),
        "sortino_ratio": sortino_ratio(returns, risk_free_rate, periods_per_year),
        "calmar_ratio": calmar_ratio(returns, periods_per_year),
        "max_drawdown": dd["max_drawdown"],
        "max_drawdown_duration": dd["max_drawdown_duration"],
        "avg_recovery_periods": dd["avg_recovery_periods"],
        "n_drawdown_episodes": dd["n_drawdown_episodes"],
        "win_rate": win_rate(returns),
        "profit_factor": profit_factor(returns),
        "value_at_risk_95": value_at_risk(returns, 0.95),
        "cvar_95": cvar(returns, 0.95),
        "cornish_fisher_var_95": cornish_fisher_var(returns, 0.95),
        "omega_ratio": omega_ratio(returns),
        "tail_ratio": tail_ratio(returns),
        "skewness": skewness(returns),
        "excess_kurtosis": excess_kurtosis(returns),
    }
    if benchmark_returns is not None:
        ann_alpha, beta = alpha_beta(
            returns, benchmark_returns, periods_per_year
        )
        result["alpha"] = ann_alpha
        result["beta"] = beta
        result["information_ratio"] = information_ratio(
            returns, benchmark_returns, periods_per_year
        )
        result["treynor_ratio"] = treynor_ratio(
            returns, benchmark_returns, risk_free_rate, periods_per_year
        )
    return result
