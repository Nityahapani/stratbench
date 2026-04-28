"""
Multi-factor exposure analysis — stratbench.analysis.factor_exposure

Multi-factor OLS regression against a configurable factor matrix.

Why this matters
----------------
Single-factor alpha/beta (vs market) systematically overstates alpha for
strategies with implicit exposures to size, value, momentum, or volatility
factors. A "long small-cap momentum" strategy will appear to have high alpha
against the market, but most of that alpha disappears once you control for
the size and momentum factors in a Fama-French style regression.

This module provides:
  - Multi-factor OLS with HAC (Newey-West) standard errors
  - R², adjusted R², t-statistics, p-values per factor
  - Residual alpha with proper standard error
  - Factor exposure visualisation
  - Built-in synthetic factor construction (MOM, LV, HB) from benchmark
    series when real Fama-French data is unavailable
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import stats as scipy_stats


def _newey_west_se(
    X: NDArray[np.float64],
    residuals: NDArray[np.float64],
    n_lags: int | None = None,
) -> NDArray[np.float64]:
    """
    Newey-West (1987) HAC standard errors for OLS coefficients.

    Robust to heteroskedasticity and autocorrelation in residuals —
    essential for financial return regressions where residuals often
    exhibit both.

    Parameters
    ----------
    X : NDArray
        Design matrix (n, k), including intercept column.
    residuals : NDArray
        OLS residuals (n,).
    n_lags : int | None
        Number of lags. Default: floor(4 * (n/100)^(2/9)) per
        Newey & West (1994) data-driven bandwidth.

    Returns
    -------
    NDArray
        HAC standard errors, shape (k,).
    """
    n, k = X.shape
    if n_lags is None:
        n_lags = int(np.floor(4 * (n / 100) ** (2 / 9)))

    # Sandwich estimator: (X'X)^{-1} S (X'X)^{-1}
    XtX_inv = np.linalg.inv(X.T @ X)

    # Score matrix: e_t * x_t
    scores = residuals[:, np.newaxis] * X  # (n, k)

    # HAC covariance of scores
    S = scores.T @ scores  # lag 0
    for lag in range(1, n_lags + 1):
        weight = 1.0 - lag / (n_lags + 1)  # Bartlett kernel
        cross = scores[lag:].T @ scores[:-lag]
        S += weight * (cross + cross.T)

    V = XtX_inv @ S @ XtX_inv
    return np.sqrt(np.maximum(np.diag(V), 0.0))


def factor_regression(
    returns: NDArray[np.float64] | pd.Series,
    factors: NDArray[np.float64] | pd.DataFrame,
    factor_names: list[str] | None = None,
    periods_per_year: int = 252,
    n_lags: int | None = None,
) -> dict[str, object]:
    """
    Multi-factor OLS regression with Newey-West HAC standard errors.

    Parameters
    ----------
    returns : NDArray | pd.Series
        Per-period strategy returns (n,).
    factors : NDArray | pd.DataFrame
        Factor return matrix, shape (n, k). Do NOT include a constant —
        the intercept is added internally.
    factor_names : list[str] | None
        Names for each factor column. Defaults to ["F1", "F2", ...].
    periods_per_year : int
        For annualising the intercept (alpha).
    n_lags : int | None
        Newey-West lag count. Default: data-driven.

    Returns
    -------
    dict with keys:
        alpha_ann (float): annualised alpha (intercept × T)
        alpha_se (float): HAC standard error of alpha
        alpha_tstat (float): t-statistic for alpha
        alpha_pvalue (float): two-sided p-value for alpha
        betas (dict[str, float]): per-factor beta estimates
        beta_se (dict[str, float]): per-factor HAC standard errors
        beta_tstat (dict[str, float]): per-factor t-statistics
        beta_pvalue (dict[str, float]): per-factor two-sided p-values
        r_squared (float): R²
        adj_r_squared (float): adjusted R²
        residuals (NDArray): regression residuals
        information_ratio_residual (float): annualised alpha / residual vol
    """
    if isinstance(returns, pd.Series):
        r = returns.values.astype(np.float64)
    else:
        r = np.asarray(returns, dtype=np.float64)

    if isinstance(factors, pd.DataFrame):
        F = factors.values.astype(np.float64)
        if factor_names is None:
            factor_names = list(factors.columns)
    else:
        F = np.asarray(factors, dtype=np.float64)

    if F.ndim == 1:
        F = F[:, np.newaxis]

    if len(r) != F.shape[0]:
        raise ValueError(
            f"returns length {len(r)} != factors rows {F.shape[0]}"
        )

    n, k = F.shape
    if factor_names is None:
        factor_names = [f"F{i+1}" for i in range(k)]
    if len(factor_names) != k:
        raise ValueError(
            f"factor_names length {len(factor_names)} != factors columns {k}"
        )

    X = np.column_stack([np.ones(n), F])  # (n, k+1), intercept first
    coeffs, *_ = np.linalg.lstsq(X, r, rcond=None)

    fitted = X @ coeffs
    residuals = r - fitted
    ss_res = float((residuals**2).sum())
    ss_tot = float(((r - r.mean())**2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - k - 1) if ss_tot > 0 else np.nan

    # Newey-West standard errors
    se = _newey_west_se(X, residuals, n_lags)

    # Alpha: per-period intercept → annualise linearly
    alpha_raw = float(coeffs[0])
    alpha_ann = alpha_raw * periods_per_year
    alpha_se_ann = float(se[0]) * periods_per_year
    alpha_t = alpha_raw / float(se[0]) if float(se[0]) > 0 else np.nan
    alpha_p = (
        float(2 * scipy_stats.t.sf(abs(alpha_t), df=n - k - 1))
        if not np.isnan(alpha_t)
        else np.nan
    )

    betas: dict[str, float] = {}
    beta_se_d: dict[str, float] = {}
    beta_t: dict[str, float] = {}
    beta_p: dict[str, float] = {}
    for i, name in enumerate(factor_names):
        b = float(coeffs[i + 1])
        se_b = float(se[i + 1])
        t_b = b / se_b if se_b > 0 else np.nan
        p_b = float(2 * scipy_stats.t.sf(abs(t_b), df=n - k - 1)) if not np.isnan(t_b) else np.nan
        betas[name] = b
        beta_se_d[name] = se_b
        beta_t[name] = t_b
        beta_p[name] = p_b

    # Residual IR: alpha / residual_vol
    res_vol = float(residuals.std(ddof=1)) * np.sqrt(periods_per_year)
    ir_res = alpha_ann / res_vol if res_vol > 0 else np.nan

    return {
        "alpha_ann":                  alpha_ann,
        "alpha_se":                   alpha_se_ann,
        "alpha_tstat":                alpha_t,
        "alpha_pvalue":               alpha_p,
        "betas":                      betas,
        "beta_se":                    beta_se_d,
        "beta_tstat":                 beta_t,
        "beta_pvalue":                beta_p,
        "r_squared":                  r2,
        "adj_r_squared":              adj_r2,
        "residuals":                  residuals,
        "information_ratio_residual": ir_res,
    }


def build_synthetic_factors(
    market_returns: NDArray[np.float64] | pd.Series,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Build synthetic Fama-French-style factor series from a market return series.

    In production use real Fama-French data from Kenneth French's data library.
    This synthetic construction is provided for testing and illustration only.

    Factors constructed:
      MKT  - market excess return (= market_returns, rf assumed 0)
      MOM  - 12-1 month momentum proxy (lagged 21-252d cumulative return)
      LV   - low-volatility factor (low-vol minus high-vol portfolio proxy)
      HB   - high-beta factor (high-beta minus market proxy)

    Parameters
    ----------
    market_returns : NDArray | pd.Series
        Market (benchmark) per-period returns.
    seed : int
        Random seed for the noise in synthetic factors.

    Returns
    -------
    pd.DataFrame
        Shape (n, 4) with columns MKT, MOM, LV, HB.
    """
    if isinstance(market_returns, pd.Series):
        r = market_returns.values.astype(np.float64)
        idx = market_returns.index
    else:
        r = np.asarray(market_returns, dtype=np.float64)
        idx = None

    n = len(r)
    rng = np.random.default_rng(seed)

    mkt = r.copy()

    # Momentum: 12-1 month (252-21 day) lagged cumulative return
    # approximated as a 63-day rolling cumulative return lagged 21 days
    from stratbench.regimes.detector import _rolling_cumret_vectorised
    mom_raw = _rolling_cumret_vectorised(r, window=63)
    mom = np.roll(mom_raw, 21)
    mom[:21] = 0.0

    # Low-vol: negative of rolling vol (low vol = good factor)
    from stratbench.regimes.detector import _rolling_std_vectorised
    lv = -_rolling_std_vectorised(r, window=21) + rng.normal(0, 0.002, n)

    # High-beta: amplified market returns
    hb = 1.5 * r - r + rng.normal(0, 0.003, n)  # = 0.5*r + noise

    factors = np.column_stack([mkt, mom, lv, hb])
    df = pd.DataFrame(factors, columns=["MKT", "MOM", "LV", "HB"],
                       index=idx if idx is not None else np.arange(n))
    return df


def print_factor_results(result: dict) -> None:
    """
    Print multi-factor regression results to the terminal.

    Parameters
    ----------
    result : dict
        Output from factor_regression().
    """
    from rich import box
    from rich.console import Console
    from rich.table import Table

    console = Console()
    console.rule("[bold cyan]Multi-Factor Exposure Analysis[/bold cyan]")

    r2 = result["r_squared"]
    adj_r2 = result["adj_r_squared"]
    alpha = result["alpha_ann"]
    alpha_p = result["alpha_pvalue"]
    ir_res = result["information_ratio_residual"]

    alpha_color = "green" if alpha > 0 else "red"
    if alpha_p < 0.01:
        sig_mark = "***"
    elif alpha_p < 0.05:
        sig_mark = "**"
    elif alpha_p < 0.10:
        sig_mark = "*"
    else:
        sig_mark = ""
    console.print(
        f"  [bold]Alpha (ann.):[/bold] [{alpha_color}]{alpha*100:+.3f}%[/{alpha_color}] "
        f"(t={result['alpha_tstat']:.2f}, p={alpha_p:.3f}) {sig_mark}   "
        f"R²={r2:.3f}  Adj.R²={adj_r2:.3f}   "
        f"Residual IR={ir_res:.3f}"
    )

    t = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold white")
    t.add_column("Factor", style="dim", width=12)
    t.add_column("Beta",   justify="right", width=10)
    t.add_column("Std Err", justify="right", width=10)
    t.add_column("t-stat",  justify="right", width=10)
    t.add_column("p-value", justify="right", width=10)
    t.add_column("Sig.",    justify="center", width=6)

    for fname in result["betas"]:
        b  = result["betas"][fname]
        se = result["beta_se"][fname]
        tv = result["beta_tstat"][fname]
        pv = result["beta_pvalue"][fname]
        sig = "***" if pv < 0.01 else ("**" if pv < 0.05 else ("*" if pv < 0.10 else ""))
        color = "green" if b > 0 else "red"
        t.add_row(
            fname,
            f"[{color}]{b:+.4f}[/{color}]",
            f"{se:.4f}",
            f"{tv:+.3f}",
            f"{pv:.3f}",
            f"[bold]{sig}[/bold]" if sig else "[dim]—[/dim]",
        )
    console.print(t)
    console.print("  [dim]Significance: *** p<0.01  ** p<0.05  * p<0.10[/dim]")
    console.print("  [dim]Standard errors are Newey-West HAC.[/dim]")
