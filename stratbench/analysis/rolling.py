"""
Rolling metrics analysis — stratbench.analysis.rolling

Computes time-indexed rolling windows of core performance metrics,
exposing strategy character drift over time.

Why this matters
----------------
Full-period metrics collapse temporal variation into a single scalar. A strategy
with Sharpe=1.0 over 5 years may have had Sharpe=2.0 for the first 3 years and
Sharpe=-0.5 for the last 2 — a critical signal of decay invisible in the aggregate.

Rolling metrics reveal:
  - When an edge appeared, peaked, and degraded
  - Whether drawdown clustering is worsening
  - How beta and correlation to benchmark shift across market cycles

All rolling windows use an expanding warm-up period so the output series is the
same length as the input — no NaN prefix of length (window-1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray


def _expanding_or_rolling(arr: NDArray[np.float64], window: int, fn) -> NDArray[np.float64]:
    """Apply fn to each rolling window, expanding for the first (window-1) periods."""
    n = len(arr)
    out = np.empty(n)
    for i in range(n):
        w = min(i + 1, window)
        out[i] = fn(arr[max(0, i - w + 1):i + 1])
    return out


class RollingAnalyser:
    """
    Compute rolling performance metrics over a configurable lookback window.

    Parameters
    ----------
    returns : pd.Series
        Per-period return series with DatetimeIndex.
    window : int
        Rolling window in periods. Default 63 (≈ 1 quarter daily).
    periods_per_year : int
        Trading periods per year for annualisation.
    benchmark_returns : pd.Series | None
        Optional benchmark series for rolling beta and correlation.

    Attributes
    ----------
    metrics : pd.DataFrame
        Time-indexed DataFrame of rolling metrics. Available after compute().
    """

    def __init__(
        self,
        returns: pd.Series,
        window: int = 63,
        periods_per_year: int = 252,
        benchmark_returns: pd.Series | None = None,
    ) -> None:
        if not isinstance(returns.index, pd.DatetimeIndex):
            raise ValueError("returns must have a DatetimeIndex.")
        if window < 5:
            raise ValueError(f"window must be >= 5, got {window}")
        if len(returns) < window:
            raise ValueError(
                f"Series length ({len(returns)}) must be >= window ({window})"
            )

        self._returns = returns.sort_index()
        self._r = self._returns.values.astype(np.float64)
        self._window = window
        self._ppy = periods_per_year
        self._bm = (
            benchmark_returns.sort_index().reindex(self._returns.index)
            if benchmark_returns is not None
            else None
        )
        self._bm_r = self._bm.values.astype(np.float64) if self._bm is not None else None
        self.metrics: pd.DataFrame | None = None

    def compute(self) -> "RollingAnalyser":
        """
        Compute all rolling metrics and store in self.metrics.

        Returns
        -------
        RollingAnalyser
            Self for chaining.
        """
        from stratbench.metrics.core import (
            annualised_return,
            annualised_volatility,
            cvar,
            excess_kurtosis,
            max_drawdown,
            sharpe_ratio,
            skewness,
            sortino_ratio,
        )

        n = len(self._r)
        w = self._window
        ppy = self._ppy
        idx = self._returns.index

        cols: dict[str, NDArray] = {}

        # ── Rolling Sharpe ────────────────────────────────────────────────
        cols["sharpe"] = _expanding_or_rolling(
            self._r, w,
            lambda r: sharpe_ratio(r, periods_per_year=ppy) if len(r) >= 2 else np.nan
        )

        # ── Rolling Sortino ───────────────────────────────────────────────
        cols["sortino"] = _expanding_or_rolling(
            self._r, w,
            lambda r: sortino_ratio(r, periods_per_year=ppy) if len(r) >= 3 else np.nan
        )

        # ── Rolling annualised return ──────────────────────────────────────
        cols["ann_return"] = _expanding_or_rolling(
            self._r, w,
            lambda r: annualised_return(r, ppy)
        )

        # ── Rolling annualised volatility ──────────────────────────────────
        cols["ann_vol"] = _expanding_or_rolling(
            self._r, w,
            lambda r: annualised_volatility(r, ppy) if len(r) >= 2 else np.nan
        )

        # ── Rolling max drawdown ───────────────────────────────────────────
        cols["max_drawdown"] = _expanding_or_rolling(
            self._r, w,
            lambda r: max_drawdown(r)
        )

        # ── Rolling CVaR ──────────────────────────────────────────────────
        cols["cvar_95"] = _expanding_or_rolling(
            self._r, w,
            lambda r: cvar(r, 0.95) if len(r) >= 5 else np.nan
        )

        # ── Rolling skewness ──────────────────────────────────────────────
        cols["skewness"] = _expanding_or_rolling(
            self._r, w,
            lambda r: skewness(r) if len(r) >= 3 else np.nan
        )

        # ── Rolling excess kurtosis ───────────────────────────────────────
        cols["excess_kurtosis"] = _expanding_or_rolling(
            self._r, w,
            lambda r: excess_kurtosis(r) if len(r) >= 4 else np.nan
        )

        # ── Rolling win rate ──────────────────────────────────────────────
        cols["win_rate"] = _expanding_or_rolling(
            self._r, w, lambda r: float((r > 0).mean())
        )

        # ── Rolling beta and correlation (if benchmark provided) ───────────
        if self._bm_r is not None:
            beta_arr = np.empty(n)
            corr_arr = np.empty(n)
            for i in range(n):
                ww = min(i + 1, w)
                r_slice  = self._r[max(0, i - ww + 1):i + 1]
                bm_slice = self._bm_r[max(0, i - ww + 1):i + 1]
                if len(r_slice) < 3:
                    beta_arr[i] = np.nan
                    corr_arr[i] = np.nan
                    continue
                X = np.column_stack([np.ones(len(bm_slice)), bm_slice])
                coeffs, *_ = np.linalg.lstsq(X, r_slice, rcond=None)
                beta_arr[i] = coeffs[1]
                corr_arr[i] = float(np.corrcoef(r_slice, bm_slice)[0, 1])
            cols["beta"] = beta_arr
            cols["correlation"] = corr_arr

        self.metrics = pd.DataFrame(cols, index=idx)
        return self

    def plot(
        self,
        figsize: tuple[int, int] = (14, 12),
        show: bool = True,
    ) -> object:
        """
        Plot rolling metrics dashboard (4 panels).

        Parameters
        ----------
        figsize : tuple[int, int]
            Figure size.
        show : bool
            Call plt.show() immediately.

        Returns
        -------
        matplotlib.figure.Figure
        """
        if self.metrics is None:
            raise RuntimeError("Call compute() before plot().")
        import matplotlib.dates as mdates
        import matplotlib.pyplot as plt

        m = self.metrics
        has_bm = "beta" in m.columns
        n_rows = 4 if not has_bm else 5

        fig, axes = plt.subplots(n_rows, 1, figsize=figsize, sharex=True)
        fig.suptitle(
            f"Rolling {self._window}-Period Metrics",
            fontsize=13, fontweight="bold"
        )
        ticker_fmt = mdates.DateFormatter("%Y")
        ticker_loc = mdates.YearLocator()

        def _fmt_ax(ax, ylabel, hline=None, color="#1565C0"):
            ax.set_ylabel(ylabel, fontsize=9)
            ax.grid(alpha=0.3)
            ax.xaxis.set_major_formatter(ticker_fmt)
            ax.xaxis.set_major_locator(ticker_loc)
            if hline is not None:
                ax.axhline(hline, color="grey", lw=0.8, ls="--")

        # Panel 1: Rolling Sharpe
        axes[0].plot(m.index, m["sharpe"], color="#1565C0", lw=1.2, label="Sharpe")
        axes[0].fill_between(m.index, m["sharpe"], 0,
                              where=m["sharpe"] > 0, alpha=0.15, color="#4CAF50")
        axes[0].fill_between(m.index, m["sharpe"], 0,
                              where=m["sharpe"] <= 0, alpha=0.15, color="#F44336")
        _fmt_ax(axes[0], f"Rolling Sharpe ({self._window}d)", hline=0)

        # Panel 2: Rolling annualised return + vol
        axes[1].plot(m.index, m["ann_return"] * 100, color="#2E7D32", lw=1.2, label="Ann. Return")
        axes[1].plot(m.index, m["ann_vol"] * 100, color="#E65100", lw=1.0,
                     ls="--", label="Ann. Vol", alpha=0.8)
        axes[1].axhline(0, color="grey", lw=0.8, ls="--")
        axes[1].legend(fontsize=8, loc="upper left")
        _fmt_ax(axes[1], "Rolling Return / Vol (%)")

        # Panel 3: Rolling max drawdown
        axes[2].fill_between(m.index, m["max_drawdown"] * 100, 0, alpha=0.6, color="#C62828")
        _fmt_ax(axes[2], f"Rolling MDD ({self._window}d) (%)")

        # Panel 4: Rolling skewness + kurtosis
        axes[3].plot(m.index, m["skewness"], color="#7B1FA2", lw=1.0, label="Skewness")
        ax3b = axes[3].twinx()
        ax3b.plot(m.index, m["excess_kurtosis"], color="#FF8F00",
                  lw=0.8, ls=":", label="Ex.Kurt", alpha=0.8)
        ax3b.set_ylabel("Ex. Kurtosis", fontsize=8, color="#FF8F00")
        axes[3].axhline(0, color="grey", lw=0.8, ls="--")
        axes[3].legend(fontsize=8, loc="upper left")
        _fmt_ax(axes[3], "Skewness")

        # Panel 5 (optional): Rolling beta + correlation
        if has_bm:
            axes[4].plot(m.index, m["beta"], color="#00838F", lw=1.2, label="Beta")
            ax4b = axes[4].twinx()
            ax4b.plot(m.index, m["correlation"], color="#558B2F", lw=0.9, ls="--",
                      label="Corr", alpha=0.8)
            ax4b.set_ylabel("Correlation", fontsize=8, color="#558B2F")
            axes[4].axhline(1.0, color="grey", lw=0.8, ls=":")
            axes[4].legend(fontsize=8, loc="upper left")
            _fmt_ax(axes[4], "Rolling Beta")

        fig.tight_layout(rect=[0, 0, 1, 0.96])
        if show:
            plt.show()
        return fig

    def summary(self) -> pd.DataFrame:
        """
        Summary statistics (mean, std, min, max) of rolling metric series.

        Returns
        -------
        pd.DataFrame
            Shape (n_metrics, 4).
        """
        if self.metrics is None:
            raise RuntimeError("Call compute() before summary().")
        return self.metrics.agg(["mean", "std", "min", "max"]).T
