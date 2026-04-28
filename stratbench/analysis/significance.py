"""
Statistical significance tests — stratbench.analysis.significance

Tests whether performance metrics are statistically distinguishable from
zero or from each other.

Why this matters
----------------
A Sharpe ratio is a point estimate. Without a significance test, a Sharpe of
0.8 from 252 observations is indistinguishable from noise — the 95% CI spans
roughly [-0.04, 1.64] and includes zero. Reporting Sharpe without a p-value
or a t-statistic is like reporting a medical treatment effect without a
confidence interval.

Implemented tests
-----------------
1. Sharpe ratio significance (Jobson & Korkie 1981 / Lo 2002)
   H0: SR = 0. Accounts for non-normality via skewness/kurtosis correction.

2. Pairwise Sharpe comparison (Ledoit & Wolf 2008 / Opdyke 2007)
   H0: SR_1 = SR_2. Tests whether one strategy's Sharpe is significantly
   higher than another's, accounting for correlation between the series.

3. Jarque-Bera normality test
   H0: returns are Gaussian. Rejection justifies using CVaR/CF-VaR over
   historical VaR, and using Lo-corrected Sharpe rather than naive.

4. Ljung-Box autocorrelation test
   H0: no autocorrelation up to lag k. Rejection justifies block bootstrap
   over IID bootstrap, and Lo(2002) Sharpe correction.

5. Runs test for iid-ness
   H0: return signs are iid (no trend/mean-reversion structure).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import stats as scipy_stats

# ---------------------------------------------------------------------------
# 1. Sharpe ratio significance — Jobson & Korkie (1981) with Lo (2002) correction
# ---------------------------------------------------------------------------

def sharpe_significance(
    returns: NDArray[np.float64],
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    apply_lo_correction: bool = True,
) -> dict[str, float]:
    """
    Test H0: Sharpe ratio = 0 (strategy generates no excess return per unit risk).

    Uses the Jobson & Korkie (1981) asymptotic test with the Lo (2002)
    correction for autocorrelation. The test statistic is:

        t = SR_ann / sqrt((1 + SR²/2 × (1 - ρ²)) / (n × q_adj))

    where q_adj accounts for serial correlation in the return series.

    Under H0 and for large n, t is approximately standard normal.

    Parameters
    ----------
    returns : NDArray[np.float64]
        Per-period returns.
    risk_free_rate : float
        Annualised risk-free rate

de-compounded per-period internally.
    periods_per_year : int
        Trading periods per year.
    apply_lo_correction : bool
        If True (default), apply Lo (2002) AR(1) autocorrelation adjustment.

    Returns
    -------
    dict
        sharpe_ratio (float): annualised Sharpe
        t_statistic (float): test statistic under H0: SR=0
        p_value_one_sided (float): prob of observing this SR by chance (one-sided)
        p_value_two_sided (float): two-sided p-value
        significant_1pct (bool): significant at 1% level (one-sided)
        significant_5pct (bool): significant at 5% level (one-sided)
        significant_10pct (bool): significant at 10% level (one-sided)
        n_obs (int): number of observations
        effective_n (float): effective sample size after autocorr adjustment
    """
    from stratbench.metrics.core import excess_kurtosis, skewness

    n = len(returns)
    rf_pp = (1.0 + risk_free_rate) ** (1.0 / periods_per_year) - 1.0
    excess = returns - rf_pp
    mu_e = excess.mean()
    sigma_e = excess.std(ddof=1)

    if sigma_e == 0.0 or np.isclose(sigma_e, 0.0):
        return {k: np.nan for k in [
            "sharpe_ratio", "t_statistic", "p_value_one_sided",
            "p_value_two_sided", "n_obs", "effective_n",
        ]} | {"significant_1pct": False, "significant_5pct": False,
               "significant_10pct": False}

    sr_period = mu_e / sigma_e
    sr_ann = sr_period * np.sqrt(periods_per_year)

    # Effective sample size: account for autocorrelation
    rho1 = float(np.corrcoef(excess[:-1], excess[1:])[0, 1]) if n > 2 else 0.0
    if apply_lo_correction and not np.isnan(rho1):
        # Lo (2002): variance of SR_q estimator scales with autocorrelation factor
        q = periods_per_year
        adj = 1.0 + 2.0 * rho1 * (q - 1) / q
        effective_n = float(n / max(adj, 0.01))
    else:
        effective_n = float(n)
        adj = 1.0

    # Jobson & Korkie (1981) variance of SR estimator (corrected for kurtosis)
    sk = skewness(excess)
    ek = excess_kurtosis(excess)
    sk = 0.0 if np.isnan(sk) else sk
    ek = 0.0 if np.isnan(ek) else ek

    # Variance of annualised SR under non-normality
    # var(SR_ann) ≈ (1/n) * (1 + SR²*(ek/4 - 1) - SR*sk) * T
    # Simplified for large n: var ≈ (1 + SR²/2) / n * T
    var_sr_ann = (1.0 + sr_ann**2 * (1.0 + ek / 4.0) / 2.0 - sr_ann * sk / 6.0) / effective_n
    se_sr = float(np.sqrt(max(var_sr_ann, 1e-12)))

    t_stat = sr_ann / se_sr
    # Use normal approximation for large n
    p_one = float(scipy_stats.norm.sf(t_stat))  # one-sided: H1: SR > 0
    p_two = float(2 * scipy_stats.norm.sf(abs(t_stat)))

    return {
        "sharpe_ratio":          sr_ann,
        "t_statistic":           t_stat,
        "p_value_one_sided":     p_one,
        "p_value_two_sided":     p_two,
        "significant_1pct":      p_one < 0.01,
        "significant_5pct":      p_one < 0.05,
        "significant_10pct":     p_one < 0.10,
        "n_obs":                 n,
        "effective_n":           effective_n,
    }


# ---------------------------------------------------------------------------
# 2. Pairwise Sharpe comparison — Ledoit & Wolf (2008) / Opdyke (2007)
# ---------------------------------------------------------------------------

def compare_sharpe_ratios(
    returns_a: NDArray[np.float64],
    returns_b: NDArray[np.float64],
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    n_bootstrap: int = 1000,
    random_state: int | None = 42,
) -> dict[str, float]:
    """
    Test H0: SR_a = SR_b (two strategies have equal Sharpe ratios).

    Uses a circular block bootstrap to estimate the null distribution of
    (SR_a - SR_b), accounting for the correlation between the two return
    series. More reliable than the Jobson-Korkie (1981) asymptotic test
    when returns are non-normal or autocorrelated.

    Parameters
    ----------
    returns_a : NDArray[np.float64]
        Per-period returns of strategy A.
    returns_b : NDArray[np.float64]
        Per-period returns of strategy B (same length as A).
    risk_free_rate : float
        Annualised risk-free rate.
    periods_per_year : int
        Trading periods per year.
    n_bootstrap : int
        Bootstrap resamples for the null distribution.
    random_state : int | None
        Seed for reproducibility.

    Returns
    -------
    dict
        sr_a (float): annualised Sharpe of A
        sr_b (float): annualised Sharpe of B
        sr_diff (float): SR_a - SR_b
        p_value (float): prob of observing this |diff| under H0: SR_a = SR_b
        significant_5pct (bool): H0 rejected at 5%
        confidence_interval_diff (tuple): 95% CI for (SR_a - SR_b)
    """
    from stratbench.metrics.core import sharpe_ratio
    from stratbench.metrics.uncertainty import (
        _circular_block_bootstrap_indices,
        _optimal_block_length,
    )

    if len(returns_a) != len(returns_b):
        raise ValueError(
            f"returns_a length {len(returns_a)} != returns_b length {len(returns_b)}"
        )
    n = len(returns_a)
    rng = np.random.default_rng(random_state)

    sr_a = sharpe_ratio(returns_a, periods_per_year=periods_per_year,
                        risk_free_rate=risk_free_rate)
    sr_b = sharpe_ratio(returns_b, periods_per_year=periods_per_year,
                        risk_free_rate=risk_free_rate)
    observed_diff = sr_a - sr_b

    bl = _optimal_block_length(n)
    indices = _circular_block_bootstrap_indices(n, bl, n_bootstrap, rng)

    boot_diffs = np.empty(n_bootstrap)
    for i, idx in enumerate(indices):
        r_a_s = returns_a[idx]
        r_b_s = returns_b[idx]
        try:
            d = (sharpe_ratio(r_a_s, periods_per_year=periods_per_year,
                              risk_free_rate=risk_free_rate) -
                 sharpe_ratio(r_b_s, periods_per_year=periods_per_year,
                              risk_free_rate=risk_free_rate))
            boot_diffs[i] = d
        except Exception:
            boot_diffs[i] = np.nan

    valid = boot_diffs[np.isfinite(boot_diffs)]

    # One-sided p-value: H1: SR_a > SR_b → fraction of boot diffs <= 0
    # Two-sided p-value: fraction of |boot| >= |observed|
    p_one  = float((valid <= 0).mean()) if len(valid) > 0 else np.nan
    p_two  = float((np.abs(valid) >= abs(observed_diff)).mean()) if len(valid) > 0 else np.nan
    ci_lo  = float(np.percentile(valid, 2.5))  if len(valid) > 0 else np.nan
    ci_hi  = float(np.percentile(valid, 97.5)) if len(valid) > 0 else np.nan

    return {
        "sr_a":                        sr_a,
        "sr_b":                        sr_b,
        "sr_diff":                     observed_diff,
        "p_value_one_sided":           p_one,
        "p_value_two_sided":           p_two,
        "p_value":                     p_one,   # alias: default to one-sided (H1: A > B)
        "significant_5pct":            (p_one < 0.05) if not np.isnan(p_one) else False,
        "confidence_interval_diff":    (ci_lo, ci_hi),
        "n_obs":                       n,
        "block_length":                bl,
    }


# ---------------------------------------------------------------------------
# 3. Jarque-Bera normality test
# ---------------------------------------------------------------------------

def jarque_bera_test(returns: NDArray[np.float64]) -> dict[str, float]:
    """
    Jarque-Bera (1980) test for normality.

    H0: returns are drawn from a normal distribution (skewness=0, kurtosis=3).

    JB = n/6 * (S² + K²/4)

    where S = sample skewness, K = sample excess kurtosis.
    Under H0, JB ~ chi²(2) asymptotically.

    Rejection indicates the return distribution is non-Gaussian, justifying:
    - CVaR and CF-VaR over plain VaR
    - Lo (2002) autocorrelation-adjusted Sharpe
    - Block bootstrap over IID bootstrap

    Parameters
    ----------
    returns : NDArray[np.float64]
        Per-period returns.

    Returns
    -------
    dict
        jb_statistic (float): JB test statistic
        p_value (float): p-value under chi²(2)
        skewness (float): sample skewness
        excess_kurtosis (float): sample excess kurtosis
        reject_normality_1pct (bool): reject H0 at 1% level
        reject_normality_5pct (bool): reject H0 at 5% level
    """
    from stratbench.metrics.core import excess_kurtosis as _ek
    from stratbench.metrics.core import skewness as _sk

    n = len(returns)
    sk = _sk(returns)
    ek = _ek(returns)

    if np.isnan(sk) or np.isnan(ek):
        return {k: np.nan for k in [
            "jb_statistic", "p_value", "skewness", "excess_kurtosis"
        ]} | {"reject_normality_1pct": False, "reject_normality_5pct": False}

    jb = (n / 6.0) * (sk**2 + ek**2 / 4.0)
    p_val = float(scipy_stats.chi2.sf(jb, df=2))

    return {
        "jb_statistic":            jb,
        "p_value":                 p_val,
        "skewness":                sk,
        "excess_kurtosis":         ek,
        "reject_normality_1pct":   p_val < 0.01,
        "reject_normality_5pct":   p_val < 0.05,
    }


# ---------------------------------------------------------------------------
# 4. Ljung-Box autocorrelation test
# ---------------------------------------------------------------------------

def ljung_box_test(
    returns: NDArray[np.float64],
    max_lag: int = 10,
) -> dict[str, object]:
    """
    Ljung-Box (1978) portmanteau test for autocorrelation.

    H0: no autocorrelation in returns up to lag *max_lag*.

    LB = n(n+2) * sum_{k=1}^{max_lag} rho_k² / (n-k)

    Under H0, LB ~ chi²(max_lag) asymptotically.

    Rejection justifies:
    - Circular block bootstrap instead of IID bootstrap
    - Lo (2002) Sharpe correction
    - Autocorrelation-aware regime detection features

    Parameters
    ----------
    returns : NDArray[np.float64]
        Per-period returns.
    max_lag : int
        Number of lags to test.

    Returns
    -------
    dict
        lb_statistic (float): Ljung-Box Q statistic
        p_value (float): p-value under chi²(max_lag)
        autocorrelations (list[float]): rho_k for k=1..max_lag
        reject_iid_1pct (bool): reject H0 at 1%
        reject_iid_5pct (bool): reject H0 at 5%
    """
    n = len(returns)
    if max_lag >= n:
        max_lag = n // 2

    rhos = []
    for k in range(1, max_lag + 1):
        rho_k = float(np.corrcoef(returns[:-k], returns[k:])[0, 1])
        rhos.append(rho_k)

    lb_stat = float(
        n * (n + 2) * sum(rho**2 / (n - k) for k, rho in enumerate(rhos, start=1))
    )
    p_val = float(scipy_stats.chi2.sf(lb_stat, df=max_lag))

    return {
        "lb_statistic":       lb_stat,
        "p_value":            p_val,
        "autocorrelations":   rhos,
        "reject_iid_1pct":    p_val < 0.01,
        "reject_iid_5pct":    p_val < 0.05,
    }


# ---------------------------------------------------------------------------
# 5. Runs test for iid-ness
# ---------------------------------------------------------------------------

def runs_test(returns: NDArray[np.float64]) -> dict[str, float]:
    """
    Wald-Wolfowitz runs test for iid-ness of return signs.

    H0: return signs (+/-) are iid (no trend or mean-reversion structure).

    A "run" is a maximal sequence of the same sign. Under H0, the number
    of runs follows an approximately normal distribution.

    Rejection with fewer runs than expected → positive autocorrelation (trending).
    Rejection with more runs than expected → negative autocorrelation (mean-reverting).

    Parameters
    ----------
    returns : NDArray[np.float64]
        Per-period returns.

    Returns
    -------
    dict
        n_runs (int): observed number of sign runs
        expected_runs (float): expected runs under H0
        z_statistic (float): standardised test statistic
        p_value (float): two-sided p-value
        direction (str): "trending" | "mean-reverting" | "random"
        reject_iid_5pct (bool): reject H0 at 5%
    """
    signs = (returns > 0).astype(int)
    n = len(signs)
    n1 = int(signs.sum())        # number of positive returns
    n0 = n - n1                  # number of negative returns

    if n1 == 0 or n0 == 0:
        return {
            "n_runs": n, "expected_runs": np.nan, "z_statistic": np.nan,
            "p_value": np.nan, "direction": "degenerate", "reject_iid_5pct": False,
        }

    # Count runs
    n_runs = 1 + int(np.sum(signs[1:] != signs[:-1]))

    # Expected runs and variance under H0
    mu_r  = 2.0 * n1 * n0 / n + 1.0
    var_r = 2.0 * n1 * n0 * (2.0 * n1 * n0 - n) / (n**2 * (n - 1))
    if var_r <= 0:
        return {
            "n_runs": n_runs, "expected_runs": mu_r, "z_statistic": np.nan,
            "p_value": np.nan, "direction": "unknown", "reject_iid_5pct": False,
        }

    z = (n_runs - mu_r) / np.sqrt(var_r)
    p_val = float(2 * scipy_stats.norm.sf(abs(z)))

    if p_val >= 0.05:
        direction = "random"
    elif z < 0:
        direction = "trending"      # fewer runs = consecutive same-sign streaks
    else:
        direction = "mean-reverting" # more runs = sign alternation

    return {
        "n_runs":          n_runs,
        "expected_runs":   mu_r,
        "z_statistic":     float(z),
        "p_value":         p_val,
        "direction":       direction,
        "reject_iid_5pct": p_val < 0.05,
    }


# ---------------------------------------------------------------------------
# Convenience: run all tests at once
# ---------------------------------------------------------------------------

def full_significance_report(
    returns: NDArray[np.float64],
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
    max_lb_lag: int = 10,
) -> dict[str, dict]:
    """
    Run all five statistical tests and return as a combined dict.

    Parameters
    ----------
    returns : NDArray[np.float64]
        Per-period returns.
    risk_free_rate : float
        Annualised risk-free rate.
    periods_per_year : int
        Trading periods per year.
    max_lb_lag : int
        Max lag for Ljung-Box test.

    Returns
    -------
    dict with keys: sharpe, jarque_bera, ljung_box, runs
    """
    return {
        "sharpe":      sharpe_significance(returns, risk_free_rate, periods_per_year),
        "jarque_bera": jarque_bera_test(returns),
        "ljung_box":   ljung_box_test(returns, max_lb_lag),
        "runs":        runs_test(returns),
    }


def print_significance_report(report: dict, strategy_name: str = "Strategy") -> None:
    """
    Print a formatted significance report to the terminal.

    Parameters
    ----------
    report : dict
        Output from full_significance_report().
    strategy_name : str
        Strategy display name.
    """
    from rich.console import Console

    console = Console()
    console.rule(f"[bold cyan]{strategy_name} — Statistical Significance Tests[/bold cyan]")

    # Sharpe significance
    s = report["sharpe"]
    sr_val  = s.get("sharpe_ratio", np.nan)
    t_stat  = s.get("t_statistic", np.nan)
    p_one   = s.get("p_value_one_sided", np.nan)
    eff_n   = s.get("effective_n", np.nan)
    if s.get("significant_1pct"):
        sig = "***"
    elif s.get("significant_5pct"):
        sig = "**"
    elif s.get("significant_10pct"):
        sig = "*"
    else:
        sig = "—"
    color   = "green" if s.get("significant_5pct") else "yellow"
    console.print(
        f"\n  [bold]Sharpe Ratio Test[/bold] (H₀: SR = 0, one-sided)\n"
        f"    SR={sr_val:.3f}  t={t_stat:.2f}  p={p_one:.3f}  "
        f"eff_n={eff_n:.0f}  [{color}]{sig}[/{color}]"
    )

    # Normality
    jb = report["jarque_bera"]
    jb_p   = jb.get("p_value", np.nan)
    jb_sk  = jb.get("skewness", np.nan)
    jb_ek  = jb.get("excess_kurtosis", np.nan)
    norm_color = "red" if jb.get("reject_normality_5pct") else "green"
    console.print(
        f"\n  [bold]Jarque-Bera Normality Test[/bold] (H₀: Gaussian)\n"
        f"    JB={jb.get('jb_statistic', np.nan):.2f}  p={jb_p:.4f}  "
        f"skew={jb_sk:.3f}  ex.kurt={jb_ek:.3f}  "
        f"[{norm_color}]"
        f"{'REJECTED — non-Gaussian' if jb.get('reject_normality_5pct') else 'Not rejected'}"
        f"[/{norm_color}]"
    )

    # Autocorrelation
    lb = report["ljung_box"]
    lb_p  = lb.get("p_value", np.nan)
    lb_qs = lb.get("lb_statistic", np.nan)
    rhos  = lb.get("autocorrelations", [])
    rho1  = rhos[0] if rhos else np.nan
    ac_color = "yellow" if lb.get("reject_iid_1pct") else "green"
    console.print(
        f"\n  [bold]Ljung-Box Autocorrelation Test[/bold] (H₀: no autocorrelation)\n"
        f"    Q={lb_qs:.2f}  p={lb_p:.4f}  ρ₁={rho1:.3f}  "
        f"[{ac_color}]"
        f"{'REJECTED — autocorrelated' if lb.get('reject_iid_5pct') else 'Not rejected'}"
        f"[/{ac_color}]"
    )

    # Runs test
    ru = report["runs"]
    ru_p  = ru.get("p_value", np.nan)
    ru_z  = ru.get("z_statistic", np.nan)
    ru_d  = ru.get("direction", "unknown")
    ru_color = "yellow" if ru.get("reject_iid_5pct") else "green"
    console.print(
        f"\n  [bold]Runs Test[/bold] (H₀: sign sequence is iid)\n"
        f"    runs={ru.get('n_runs')}  exp={ru.get('expected_runs', np.nan):.1f}  "
        f"z={ru_z:.2f}  p={ru_p:.4f}  [{ru_color}]{ru_d}[/{ru_color}]\n"
    )

    console.print("  [dim]Significance: *** p<0.01  ** p<0.05  * p<0.10[/dim]\n")
