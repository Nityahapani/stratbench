"""
Strategy × regime performance heatmap.

Given a multi-strategy comparison dict (strategy name -> per-regime metrics),
renders a seaborn heatmap where rows are regimes and columns are strategies,
coloured by a chosen metric (default: Sharpe ratio).
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.figure import Figure


def plot_regime_heatmap(
    strategy_regime_metrics: dict[str, dict[int, dict[str, float]]],
    name_map: dict[int, str],
    metric: str = "sharpe_ratio",
    figsize: tuple[int, int] = (12, 5),
    title: str | None = None,
) -> Figure:
    """
    Plot a strategy × regime heatmap for a chosen metric.

    Parameters
    ----------
    strategy_regime_metrics : dict[str, dict[int, dict[str, float]]]
        Outer key: strategy name.
        Middle key: regime label (int).
        Inner dict: metric name -> value.
    name_map : dict[int, str]
        Regime label -> human-readable name.
    metric : str
        Which metric to use as the heatmap values. Default is ``sharpe_ratio``.
    figsize : tuple[int, int]
        Figure size in inches.
    title : str | None
        Figure title. Defaults to ``"Strategy × Regime: {metric}"``.

    Returns
    -------
    matplotlib.figure.Figure
    """
    strategy_names = list(strategy_regime_metrics.keys())
    all_labels = sorted(
        {lbl for rm in strategy_regime_metrics.values() for lbl in rm.keys()}
    )
    regime_names = [name_map.get(lbl, f"Regime {lbl}") for lbl in all_labels]

    # Build matrix: rows = regimes, cols = strategies
    matrix = np.full((len(all_labels), len(strategy_names)), np.nan)
    for col_idx, strat_name in enumerate(strategy_names):
        for row_idx, lbl in enumerate(all_labels):
            val = strategy_regime_metrics[strat_name].get(lbl, {}).get(metric)
            if val is not None and not (isinstance(val, float) and math.isnan(val)):
                matrix[row_idx, col_idx] = float(val)

    fig, ax = plt.subplots(figsize=figsize)

    # Use diverging palette centred at 0 for Sharpe / return metrics
    cmap = "RdYlGn"
    center = 0.0

    # For drawdown / VaR, flip the palette (more negative = more red)
    if metric in {"max_drawdown", "value_at_risk_95"}:
        cmap = "RdYlGn_r"

    # Build annotation matrix with formatted strings
    annot = np.empty_like(matrix, dtype=object)
    for r in range(matrix.shape[0]):
        for c in range(matrix.shape[1]):
            v = matrix[r, c]
            if np.isnan(v):
                annot[r, c] = "—"
            elif metric in {"annualised_return", "annualised_volatility", "max_drawdown",
                            "value_at_risk_95", "win_rate", "alpha"}:
                annot[r, c] = f"{v * 100:.1f}%"
            else:
                annot[r, c] = f"{v:.2f}"

    sns.heatmap(
        matrix,
        ax=ax,
        xticklabels=strategy_names,
        yticklabels=regime_names,
        annot=annot,
        fmt="",
        cmap=cmap,
        center=center,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"shrink": 0.8},
    )

    metric_label = metric.replace("_", " ").title()
    ax.set_title(
        title or f"Strategy × Regime Heatmap: {metric_label}",
        fontsize=13, fontweight="bold"
    )
    ax.set_xlabel("Strategy", fontsize=11)
    ax.set_ylabel("Regime", fontsize=11)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    return fig


def plot_metric_comparison_bars(
    strategy_metrics: dict[str, dict[str, float]],
    metric: str = "sharpe_ratio",
    figsize: tuple[int, int] = (9, 4),
) -> Figure:
    """
    Bar chart comparing a single metric across strategies.

    Parameters
    ----------
    strategy_metrics : dict[str, dict[str, float]]
        Strategy name -> overall metric dict.
    metric : str
        Metric to compare.
    figsize : tuple[int, int]
        Figure size.

    Returns
    -------
    matplotlib.figure.Figure
    """
    strategy_names = list(strategy_metrics.keys())
    values = [strategy_metrics[name].get(metric, np.nan) for name in strategy_names]

    fig, ax = plt.subplots(figsize=figsize)

    colors = ["#4CAF50" if (not math.isnan(v) and v >= 0) else "#F44336" for v in values]
    bars = ax.bar(strategy_names, values, color=colors, alpha=0.8, edgecolor="white")

    ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
    ax.set_title(f"{metric.replace('_', ' ').title()} by Strategy", fontsize=12, fontweight="bold")
    ax.set_ylabel(metric.replace("_", " ").title())

    # Annotate bars
    for bar, val in zip(bars, values):
        if not math.isnan(val):
            pct_metrics = {"annualised_return", "win_rate", "max_drawdown"}
            label = f"{val * 100:.1f}%" if metric in pct_metrics else f"{val:.3f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (0.01 if val >= 0 else -0.03),
                label,
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    return fig
