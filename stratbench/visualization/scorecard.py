"""
Terminal scorecard rendering using the ``rich`` library.

Prints a formatted table of overall metrics and per-regime breakdowns
directly to stdout. Designed to be readable at a glance in a terminal.
"""

from __future__ import annotations

import math

from rich import box
from rich.console import Console
from rich.table import Table

_CONSOLE = Console()

# Metrics to display and their display labels
_METRIC_LABELS: dict[str, str] = {
    "annualised_return": "Ann. Return",
    "annualised_volatility": "Ann. Volatility",
    "sharpe_ratio": "Sharpe Ratio",
    "sortino_ratio": "Sortino Ratio",
    "calmar_ratio": "Calmar Ratio",
    "max_drawdown": "Max Drawdown",
    "max_drawdown_duration": "MDD Duration (periods)",
    "avg_recovery_periods": "Avg Recovery (periods)",
    "n_drawdown_episodes": "DD Episodes",
    "win_rate": "Win Rate",
    "profit_factor": "Profit Factor",
    "value_at_risk_95": "VaR (95%)",
    "cvar_95": "CVaR (95%)",
    "cornish_fisher_var_95": "CF-VaR (95%)",
    "omega_ratio": "Omega Ratio",
    "tail_ratio": "Tail Ratio",
    "skewness": "Skewness",
    "excess_kurtosis": "Excess Kurtosis",
    "alpha": "Alpha (ann.)",
    "beta": "Beta",
    "information_ratio": "Information Ratio",
    "treynor_ratio": "Treynor Ratio",
}

_PERCENT_METRICS = {
    "annualised_return",
    "annualised_volatility",
    "max_drawdown",
    "value_at_risk_95",
    "cvar_95",
    "cornish_fisher_var_95",
    "alpha",
    "win_rate",
}


def _fmt(metric_name: str, value: float) -> str:
    """Format a metric value for display."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "[dim]—[/dim]"
    if metric_name in _PERCENT_METRICS:
        return f"{value * 100:.2f}%"
    if metric_name == "profit_factor" and math.isinf(value):
        return "∞"
    return f"{value:.3f}"


def _colour_sharpe(value: float) -> str:
    """Colour-code a Sharpe ratio value."""
    if math.isnan(value):
        return "[dim]—[/dim]"
    if value >= 1.5:
        return f"[bold green]{value:.3f}[/bold green]"
    if value >= 0.5:
        return f"[yellow]{value:.3f}[/yellow]"
    return f"[bold red]{value:.3f}[/bold red]"


def _colour_return(value: float) -> str:
    """Colour-code an annualised return."""
    if math.isnan(value):
        return "[dim]—[/dim]"
    pct = value * 100
    if pct > 0:
        return f"[green]{pct:.2f}%[/green]"
    return f"[red]{pct:.2f}%[/red]"


def print_overall_scorecard(
    metrics: dict[str, float],
    strategy_name: str = "Strategy",
    ci: dict[str, dict[str, float]] | None = None,
) -> None:
    """
    Print a formatted overall scorecard table to the terminal.

    Parameters
    ----------
    metrics : dict[str, float]
        Overall metric dict from ``compute_all``.
    strategy_name : str
        Display name for the strategy.
    ci : dict[str, dict[str, float]] | None
        Bootstrap CI dict from ``bootstrap_all_metrics``. When provided,
        adds lower/upper CI columns to the table.
    """
    _CONSOLE.rule(f"[bold cyan]{strategy_name} — Overall Scorecard[/bold cyan]")

    has_ci = ci is not None
    table = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold white")
    table.add_column("Metric", style="dim", width=20)
    table.add_column("Value", justify="right", width=14)
    if has_ci:
        table.add_column("95% CI Lower", justify="right", width=14)
        table.add_column("95% CI Upper", justify="right", width=14)

    for key, label in _METRIC_LABELS.items():
        value = metrics.get(key)
        if value is None:
            continue

        if key == "sharpe_ratio":
            val_str = _colour_sharpe(float(value))
        elif key == "annualised_return":
            val_str = _colour_return(float(value))
        else:
            val_str = _fmt(key, float(value))

        if has_ci and key in ci:
            lower = ci[key].get("lower", float("nan"))
            upper = ci[key].get("upper", float("nan"))
            table.add_row(label, val_str, _fmt(key, lower), _fmt(key, upper))
        else:
            table.add_row(label, val_str)

    _CONSOLE.print(table)


def print_regime_scorecard(
    regime_metrics: dict[int, dict[str, float]],
    name_map: dict[int, str],
    coverage: dict[int, float] | None = None,
) -> None:
    """
    Print a per-regime scorecard table to the terminal.

    Parameters
    ----------
    regime_metrics : dict[int, dict[str, float]]
        Per-regime metric dict from ``compute_regime_metrics``.
    name_map : dict[int, str]
        Regime index -> name from ``assign_regime_names``.
    coverage : dict[int, float] | None
        Optional regime coverage fractions from ``regime_coverage``.
    """
    _CONSOLE.rule("[bold cyan]Per-Regime Scorecard[/bold cyan]")

    # Build columns: Metric | Regime0 | Regime1 | ...
    sorted_labels = sorted(regime_metrics.keys())
    regime_names = [name_map.get(lbl, f"Regime {lbl}") for lbl in sorted_labels]

    table = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold white")
    table.add_column("Metric", style="dim", width=20)
    for i, (lbl, name) in enumerate(zip(sorted_labels, regime_names)):
        cov_str = ""
        if coverage and lbl in coverage:
            cov_str = f" ({coverage[lbl] * 100:.0f}%)"
        table.add_column(f"{name}{cov_str}", justify="right", width=18)

    for key, label in _METRIC_LABELS.items():
        row = [label]
        has_any = False
        for lbl in sorted_labels:
            value = regime_metrics[lbl].get(key)
            if value is not None:
                has_any = True
                if key == "sharpe_ratio":
                    row.append(_colour_sharpe(float(value)))
                elif key == "annualised_return":
                    row.append(_colour_return(float(value)))
                else:
                    row.append(_fmt(key, float(value)))
            else:
                row.append("[dim]—[/dim]")
        if has_any:
            table.add_row(*row)

    _CONSOLE.print(table)


def print_comparison_table(
    comparison: dict[str, dict[str, float]],
    metric_keys: list[str] | None = None,
) -> None:
    """
    Print a multi-strategy comparison table to the terminal.

    Parameters
    ----------
    comparison : dict[str, dict[str, float]]
        Mapping of strategy name -> metric dict.
    metric_keys : list[str] | None
        Which metrics to include. Defaults to all from ``_METRIC_LABELS``.
    """
    _CONSOLE.rule("[bold cyan]Strategy Comparison[/bold cyan]")

    keys_to_show = metric_keys or list(_METRIC_LABELS.keys())
    strategy_names = list(comparison.keys())

    table = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold white")
    table.add_column("Metric", style="dim", width=20)
    for name in strategy_names:
        table.add_column(name, justify="right", width=16)

    for key in keys_to_show:
        label = _METRIC_LABELS.get(key, key)
        row = [label]
        values = [comparison[name].get(key) for name in strategy_names]
        # Find best value for highlighting (higher is better except drawdown/VaR)
        lower_is_better = key in {"max_drawdown", "value_at_risk_95", "annualised_volatility"}
        valid_vals = [v for v in values if v is not None and not math.isnan(float(v))]
        if lower_is_better and valid_vals:
            best = min(valid_vals)
        elif valid_vals:
            best = max(valid_vals)
        else:
            best = None

        for val in values:
            if val is None:
                row.append("[dim]—[/dim]")
                continue
            fv = float(val)
            formatted = _fmt(key, fv)
            if best is not None and not math.isnan(fv) and fv == best:
                formatted = f"[bold green]{_fmt(key, fv).replace('[/]', '')}[/bold green]"
            row.append(formatted)
        table.add_row(*row)

    _CONSOLE.print(table)
