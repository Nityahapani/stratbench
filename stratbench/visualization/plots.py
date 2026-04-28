"""
Matplotlib visualisations for single-strategy analysis.

Produces a 4-panel dashboard: equity curve with regime bands,
drawdown chart, return distribution, and rolling Sharpe ratio.
"""

from __future__ import annotations

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

# Colour palette for up to 6 regimes
_REGIME_COLORS = [
    "#4CAF50",  # green  — Bull
    "#F44336",  # red    — Bear
    "#2196F3",  # blue   — Low-vol drift
    "#FF9800",  # orange — High-vol chop
    "#9C27B0",  # purple — Mixed
    "#00BCD4",  # cyan   — spare
]


def _get_regime_color(label: int) -> str:
    return _REGIME_COLORS[label % len(_REGIME_COLORS)]


def _cumulative_returns(returns: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.cumprod(1.0 + returns)


def _drawdown_series(returns: NDArray[np.float64]) -> NDArray[np.float64]:
    cum = _cumulative_returns(returns)
    running_max = np.maximum.accumulate(cum)
    return (cum - running_max) / running_max


def _rolling_sharpe(
    returns: NDArray[np.float64],
    window: int = 63,
    periods_per_year: int = 252,
) -> NDArray[np.float64]:
    """Rolling Sharpe ratio with NaN for periods before first full window."""
    n = len(returns)
    result = np.full(n, np.nan)
    for i in range(window - 1, n):
        chunk = returns[i - window + 1 : i + 1]
        std = chunk.std(ddof=1)
        if std > 0:
            result[i] = (chunk.mean() / std) * np.sqrt(periods_per_year)
    return result


def plot_strategy_dashboard(
    dates: NDArray[np.datetime64],
    returns: NDArray[np.float64],
    regime_labels: NDArray[np.int32] | None = None,
    name_map: dict[int, str] | None = None,
    strategy_name: str = "Strategy",
    periods_per_year: int = 252,
    figsize: tuple[int, int] = (14, 10),
) -> Figure:
    """
    Produce a 4-panel strategy dashboard figure.

    Panels:
    1. Equity curve with optional regime shading
    2. Drawdown series
    3. Return distribution (histogram + KDE)
    4. Rolling 63-period Sharpe ratio

    Parameters
    ----------
    dates : NDArray[np.datetime64]
        Date per period.
    returns : NDArray[np.float64]
        Per-period returns.
    regime_labels : NDArray[np.int32] | None
        Optional regime label per period for background shading.
    name_map : dict[int, str] | None
        Regime index -> name mapping.
    strategy_name : str
        Title prefix.
    periods_per_year : int
        Used for rolling Sharpe annualisation.
    figsize : tuple[int, int]
        Figure size in inches.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.dates as mdates
    from scipy.stats import gaussian_kde

    fig, axes = plt.subplots(2, 2, figsize=figsize)
    fig.suptitle(f"{strategy_name} — Strategy Dashboard", fontsize=14, fontweight="bold")

    x = dates.astype("datetime64[ms]").astype(object)  # convert to Python datetimes for mpl

    cum_rets = _cumulative_returns(returns)
    dd = _drawdown_series(returns)
    rolling_sh = _rolling_sharpe(returns, periods_per_year=periods_per_year)

    # ---- Panel 1: Equity curve ------------------------------------------------
    ax1 = axes[0, 0]
    _shade_regimes(ax1, x, regime_labels, name_map)
    ax1.plot(x, cum_rets, color="#1565C0", linewidth=1.5, label="Equity Curve")
    ax1.axhline(1.0, color="grey", linewidth=0.8, linestyle="--")
    ax1.set_title("Equity Curve")
    ax1.set_ylabel("Growth of $1")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.xaxis.set_major_locator(mdates.YearLocator())
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=30)
    if regime_labels is not None and name_map is not None:
        _add_regime_legend(ax1, name_map)
    ax1.grid(alpha=0.3)

    # ---- Panel 2: Drawdown ----------------------------------------------------
    ax2 = axes[0, 1]
    _shade_regimes(ax2, x, regime_labels, name_map)
    ax2.fill_between(x, dd * 100, 0, color="#C62828", alpha=0.6, label="Drawdown")
    ax2.axhline(0, color="grey", linewidth=0.8)
    ax2.set_title("Drawdown")
    ax2.set_ylabel("Drawdown (%)")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30)
    ax2.grid(alpha=0.3)

    # ---- Panel 3: Return distribution -----------------------------------------
    ax3 = axes[1, 0]
    ax3.hist(returns * 100, bins=60, color="#1565C0", alpha=0.6, density=True, label="Returns")
    try:
        kde = gaussian_kde(returns * 100)
        x_kde = np.linspace(returns.min() * 100 - 1, returns.max() * 100 + 1, 300)
        ax3.plot(x_kde, kde(x_kde), color="#C62828", linewidth=1.5, label="KDE")
    except Exception:
        pass  # KDE can fail on degenerate distributions; histogram alone is fine
    ax3.axvline(0, color="grey", linewidth=0.8, linestyle="--")
    ax3.set_title("Return Distribution")
    ax3.set_xlabel("Daily Return (%)")
    ax3.set_ylabel("Density")
    ax3.legend(fontsize=8)
    ax3.grid(alpha=0.3)

    # ---- Panel 4: Rolling Sharpe ----------------------------------------------
    ax4 = axes[1, 1]
    ax4.plot(x, rolling_sh, color="#2E7D32", linewidth=1.2, label="Rolling Sharpe (63d)")
    ax4.axhline(0, color="grey", linewidth=0.8, linestyle="--")
    ax4.axhline(1.0, color="#4CAF50", linewidth=0.8, linestyle=":", alpha=0.8)
    ax4.set_title("Rolling Sharpe Ratio (63-period)")
    ax4.set_ylabel("Sharpe")
    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax4.xaxis.set_major_locator(mdates.YearLocator())
    plt.setp(ax4.xaxis.get_majorticklabels(), rotation=30)
    ax4.grid(alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def _shade_regimes(
    ax: "plt.Axes",
    x: list,
    regime_labels: NDArray[np.int32] | None,
    name_map: dict[int, str] | None,
) -> None:
    """Shade background of *ax* by regime."""
    if regime_labels is None or len(x) != len(regime_labels):
        return

    start = 0
    current = int(regime_labels[0])
    for i in range(1, len(regime_labels)):
        lbl = int(regime_labels[i])
        if lbl != current:
            ax.axvspan(x[start], x[i - 1], alpha=0.12, color=_get_regime_color(current), zorder=0)
            start = i
            current = lbl
    ax.axvspan(x[start], x[-1], alpha=0.12, color=_get_regime_color(current), zorder=0)


def _add_regime_legend(ax: "plt.Axes", name_map: dict[int, str]) -> None:
    """Add a compact regime colour legend to *ax*."""
    patches = [
        mpatches.Patch(color=_get_regime_color(lbl), alpha=0.4, label=name)
        for lbl, name in name_map.items()
    ]
    ax.legend(handles=patches, fontsize=7, loc="upper left", framealpha=0.7)
