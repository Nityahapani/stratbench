"""
Drawdown decomposition — stratbench.analysis.drawdown_decomp

Full episode-level drawdown table, underwater curve, and Ulcer Index.

Why this matters
----------------
The MDD scalar answers "how deep?" but not "how long?" or "how often?". Two
strategies with identical MDD can have radically different recovery profiles:
one recovers in 5 days, the other stays underwater for 400.

The Ulcer Index (Martin 1987) captures both depth and duration by integrating
the squared drawdown curve — the strategy that is -20% for 500 days has a
Ulcer Index 500× worse than one that is -20% for 1 day.

The full episode table enables:
  - Identifying the worst individual drawdown events (not just the maximum)
  - Computing average recovery time separately from average duration
  - Plotting the full underwater equity curve
  - Overlaying drawdown episodes with regime labels
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray


def drawdown_episodes(
    returns: NDArray[np.float64] | pd.Series,
    dates: NDArray | pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """
    Extract the full table of drawdown episodes.

    Each row is one contiguous underwater period with columns:
    start, trough_date, end, depth (MDD of episode), duration (periods),
    time_to_trough (periods from start to trough), recovery_time (periods
    from trough to full recovery, NaN if not recovered by end of series).

    Parameters
    ----------
    returns : NDArray | pd.Series
        Per-period returns. If a pd.Series with DatetimeIndex is passed,
        the index is used as dates automatically.
    dates : NDArray | pd.DatetimeIndex | None
        Optional date array aligned with returns. If None and returns is a
        plain array, integer indices are used.

    Returns
    -------
    pd.DataFrame
        One row per drawdown episode, sorted by depth (worst first).
        Columns: start, trough_date, end, depth, duration,
                 time_to_trough, recovery_time.
    """
    if isinstance(returns, pd.Series):
        if isinstance(returns.index, pd.DatetimeIndex) and dates is None:
            dates = returns.index
        r = returns.values.astype(np.float64)
    else:
        r = np.asarray(returns, dtype=np.float64)

    if dates is None:
        dates = np.arange(len(r))

    # Log-wealth drawdown series (same as core._drawdown_series)
    log_w = np.cumsum(np.log1p(np.clip(r, -0.9999999, None)))
    log_w_with_init = np.concatenate([[0.0], log_w])
    log_running_max = np.maximum.accumulate(log_w_with_init)[1:]
    dd = np.clip(np.expm1(log_w - log_running_max), -1.0, 0.0)

    n = len(dd)
    in_dd = dd < 0.0

    episodes = []
    i = 0
    while i < n:
        if in_dd[i]:
            start_idx = i
            # Advance to end of underwater period
            while i < n and in_dd[i]:
                i += 1
            end_idx = i - 1

            episode_dd = dd[start_idx:end_idx + 1]
            trough_local = int(np.argmin(episode_dd))
            trough_idx = start_idx + trough_local
            depth = float(episode_dd[trough_local])
            duration = end_idx - start_idx + 1
            time_to_trough = trough_idx - start_idx

            # Recovery time: periods from trough back to zero drawdown
            if end_idx == n - 1 and in_dd[end_idx]:
                recovery_time = np.nan  # Not recovered by series end
            else:
                recovery_time = end_idx - trough_idx

            episodes.append({
                "start":          dates[start_idx],
                "trough_date":    dates[trough_idx],
                "end":            (
                    dates[end_idx]
                    if not (end_idx == n - 1 and in_dd[end_idx])
                    else None
                ),
                "depth":          depth,
                "duration":       duration,
                "time_to_trough": time_to_trough,
                "recovery_time":  recovery_time,
            })
        else:
            i += 1

    if not episodes:
        return pd.DataFrame(columns=[
            "start", "trough_date", "end", "depth", "duration",
            "time_to_trough", "recovery_time"
        ])

    df = pd.DataFrame(episodes)
    df = df.sort_values("depth").reset_index(drop=True)  # worst first
    return df


def ulcer_index(returns: NDArray[np.float64] | pd.Series) -> float:
    """
    Ulcer Index (Martin 1987): RMS of the drawdown series.

    UI = sqrt(mean(DD_t²))

    Penalises both the depth and the duration of drawdowns. A strategy
    that is -20% for 500 days has an Ulcer Index √500 ≈ 22× worse than
    one that briefly touches -20% for 1 day. Unlike MDD, UI is sensitive
    to how long the strategy stays underwater.

    Parameters
    ----------
    returns : NDArray | pd.Series
        Per-period returns.

    Returns
    -------
    float
        Ulcer Index (non-negative). 0.0 for a strategy with no drawdowns.
    """
    if isinstance(returns, pd.Series):
        r = returns.values.astype(np.float64)
    else:
        r = np.asarray(returns, dtype=np.float64)

    log_w = np.cumsum(np.log1p(np.clip(r, -0.9999999, None)))
    log_w_with_init = np.concatenate([[0.0], log_w])
    log_running_max = np.maximum.accumulate(log_w_with_init)[1:]
    dd = np.clip(np.expm1(log_w - log_running_max), -1.0, 0.0)
    return float(np.sqrt((dd**2).mean()))


def martin_ratio(
    returns: NDArray[np.float64] | pd.Series,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> float:
    """
    Martin Ratio (Ulcer Performance Index): excess return / Ulcer Index.

    A risk-adjusted return metric that penalises depth AND duration of
    drawdowns, unlike Sharpe (which ignores drawdown structure entirely).

    Martin Ratio = (CAGR - rf) / Ulcer Index

    Parameters
    ----------
    returns : NDArray | pd.Series
        Per-period returns.
    risk_free_rate : float
        Annualised risk-free rate.
    periods_per_year : int
        Trading periods per year.

    Returns
    -------
    float
        Martin Ratio. np.nan if Ulcer Index is zero.
    """
    from stratbench.metrics.core import annualised_return
    if isinstance(returns, pd.Series):
        r = returns.values.astype(np.float64)
    else:
        r = np.asarray(returns, dtype=np.float64)

    ui = ulcer_index(r)
    if ui == 0.0 or np.isclose(ui, 0.0):
        return np.nan
    ann_ret = annualised_return(r, periods_per_year)
    return float((ann_ret - risk_free_rate) / ui)


def pain_index(returns: NDArray[np.float64] | pd.Series) -> float:
    """
    Pain Index: mean absolute drawdown over all periods.

    PI = mean(|DD_t|)

    Simpler than Ulcer Index (no squaring), so it weights depth and
    duration linearly rather than quadratically. Equivalent to the
    average fraction of time the strategy is underwater times the
    average depth of the underwater period.

    Parameters
    ----------
    returns : NDArray | pd.Series
        Per-period returns.

    Returns
    -------
    float
        Pain Index (non-negative).
    """
    if isinstance(returns, pd.Series):
        r = returns.values.astype(np.float64)
    else:
        r = np.asarray(returns, dtype=np.float64)

    log_w = np.cumsum(np.log1p(np.clip(r, -0.9999999, None)))
    log_w_with_init = np.concatenate([[0.0], log_w])
    log_running_max = np.maximum.accumulate(log_w_with_init)[1:]
    dd = np.clip(np.expm1(log_w - log_running_max), -1.0, 0.0)
    return float(np.abs(dd).mean())


def drawdown_summary(
    returns: NDArray[np.float64] | pd.Series,
    dates: NDArray | pd.DatetimeIndex | None = None,
    top_n: int = 10,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> dict[str, object]:
    """
    Complete drawdown decomposition summary.

    Parameters
    ----------
    returns : NDArray | pd.Series
        Per-period returns.
    dates : NDArray | pd.DatetimeIndex | None
        Optional date labels.
    top_n : int
        Number of worst episodes to include in the table.
    risk_free_rate : float
        For Martin Ratio.
    periods_per_year : int
        For Martin Ratio.

    Returns
    -------
    dict
        Keys: episodes (DataFrame, top_n worst), ulcer_index (float),
        pain_index (float), martin_ratio (float), n_episodes (int),
        pct_time_underwater (float).
    """
    if isinstance(returns, pd.Series):
        if isinstance(returns.index, pd.DatetimeIndex) and dates is None:
            dates = returns.index
        r = returns.values.astype(np.float64)
    else:
        r = np.asarray(returns, dtype=np.float64)

    episodes_df = drawdown_episodes(r, dates)
    ui   = ulcer_index(r)
    pi   = pain_index(r)
    mr   = martin_ratio(r, risk_free_rate, periods_per_year)

    # Fraction of time underwater
    log_w = np.cumsum(np.log1p(np.clip(r, -0.9999999, None)))
    log_w_init = np.concatenate([[0.0], log_w])
    log_rmax = np.maximum.accumulate(log_w_init)[1:]
    dd = np.clip(np.expm1(log_w - log_rmax), -1.0, 0.0)
    pct_uw = float((dd < 0.0).mean())

    return {
        "episodes":             episodes_df.head(top_n),
        "ulcer_index":          ui,
        "pain_index":           pi,
        "martin_ratio":         mr,
        "n_episodes":           len(episodes_df),
        "pct_time_underwater":  pct_uw,
    }


def plot_drawdown_decomp(
    returns: NDArray[np.float64] | pd.Series,
    dates: NDArray | pd.DatetimeIndex | None = None,
    regime_labels: NDArray | None = None,
    name_map: dict[int, str] | None = None,
    strategy_name: str = "Strategy",
    top_n: int = 5,
    figsize: tuple[int, int] = (14, 8),
    show: bool = True,
) -> object:
    """
    Two-panel drawdown decomposition chart.

    Top panel: underwater curve (drawdown series over time) with the top-N
    worst episodes highlighted and regime shading if labels are provided.
    Bottom panel: episode bar chart (depth × duration bubble).

    Parameters
    ----------
    returns : NDArray | pd.Series
        Per-period returns.
    dates : NDArray | pd.DatetimeIndex | None
        Date labels. Auto-detected from pd.Series index.
    regime_labels : NDArray | None
        Optional regime label per period for background shading.
    name_map : dict[int, str] | None
        Regime name mapping.
    strategy_name : str
        Title prefix.
    top_n : int
        Number of episodes to highlight.
    figsize : tuple
        Figure size.
    show : bool
        Call plt.show() immediately.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    if isinstance(returns, pd.Series):
        if isinstance(returns.index, pd.DatetimeIndex) and dates is None:
            dates = returns.index
        r = returns.values.astype(np.float64)
    else:
        r = np.asarray(returns, dtype=np.float64)

    log_w = np.cumsum(np.log1p(np.clip(r, -0.9999999, None)))
    log_w_init = np.concatenate([[0.0], log_w])
    log_rmax = np.maximum.accumulate(log_w_init)[1:]
    dd = np.clip(np.expm1(log_w - log_rmax), -1.0, 0.0)

    if dates is None:
        x = np.arange(len(r))
        use_dates = False
    else:
        if hasattr(dates, "to_pydatetime"):
            x = dates.to_pydatetime()
        else:
            x = np.asarray(dates)
        use_dates = True

    episodes_df = drawdown_episodes(r, dates)
    ui = ulcer_index(r)

    _REGIME_COLORS = ["#4CAF50","#F44336","#2196F3","#FF9800","#9C27B0","#00BCD4"]

    fig, axes = plt.subplots(2, 1, figsize=figsize,
                              gridspec_kw={"height_ratios": [3, 1]})
    fig.suptitle(f"{strategy_name} — Drawdown Decomposition  "
                 f"(Ulcer Index={ui*100:.2f}%)", fontsize=12, fontweight="bold")

    # ── Top panel: underwater curve ───────────────────────────────────────
    ax0 = axes[0]

    # Regime shading
    if regime_labels is not None and name_map is not None and len(x) == len(regime_labels):
        start = 0
        cur = int(regime_labels[0])
        colors_r = ["#4CAF50","#F44336","#2196F3","#FF9800","#9C27B0","#00BCD4"]
        for j in range(1, len(regime_labels)):
            lbl = int(regime_labels[j])
            if lbl != cur:
                ax0.axvspan(x[start], x[j-1], alpha=0.10,
                            color=colors_r[cur % len(colors_r)], zorder=0)
                start = j
                cur = lbl
        ax0.axvspan(x[start], x[-1], alpha=0.10,
                    color=colors_r[cur % len(colors_r)], zorder=0)

    ax0.fill_between(x, dd * 100, 0, color="#C62828", alpha=0.55, label="Drawdown")
    ax0.axhline(0, color="grey", lw=0.8)

    # Highlight top-N episodes
    palette = ["#0D47A1","#1565C0","#1976D2","#1E88E5","#42A5F5"]
    for rank, (_, ep) in enumerate(episodes_df.head(top_n).iterrows()):
        if rank >= len(palette):
            break
        t0 = ep["start"]
        t1_raw = ep.get("end")
        # Guard against NaT / None (ongoing episode not yet recovered)
        import pandas as _pd
        if t1_raw is None or (hasattr(t1_raw, "__class__") and str(t1_raw) == "NaT"):
            t1 = x[-1]
        elif _pd.isnull(t1_raw) if hasattr(_pd, "isnull") else False:
            t1 = x[-1]
        else:
            t1 = t1_raw
        ax0.axvspan(t0, t1, alpha=0.25, color=palette[rank], zorder=1)
        td = ep["trough_date"]
        ax0.annotate(f"#{rank+1} {ep['depth']*100:.1f}%",
                     xy=(td, ep["depth"]*100),
                     xytext=(0, -16), textcoords="offset points",
                     fontsize=7, color=palette[rank], fontweight="bold",
                     ha="center")

    ax0.set_ylabel("Drawdown (%)")
    ax0.grid(alpha=0.3)
    if use_dates:
        ax0.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax0.xaxis.set_major_locator(mdates.YearLocator())

    # ── Bottom panel: episode bar chart ───────────────────────────────────
    ax1 = axes[1]
    if len(episodes_df) > 0:
        top = episodes_df.head(min(15, len(episodes_df))).copy()
        top = top.sort_values("depth")
        bar_labels = [f"#{i+1}" for i in range(len(top))]
        bars = ax1.barh(bar_labels, top["depth"]*100,
                        color=["#C62828" if d < -0.15 else "#E57373" for d in top["depth"]],
                        alpha=0.75)
        ax1.axvline(0, color="grey", lw=0.8)
        ax1.set_xlabel("Episode MDD (%)")
        ax1.set_ylabel("Episode")
        ax1.grid(alpha=0.3, axis="x")
        for bar, (_, ep) in zip(bars, top.iterrows()):
            ax1.text(bar.get_width() - 0.1, bar.get_y() + bar.get_height()/2,
                     f" {ep['duration']}d",
                     va="center", ha="right", fontsize=7, color="white")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    if show:
        plt.show()
    return fig
