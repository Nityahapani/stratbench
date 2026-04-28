"""
Return attribution — stratbench.analysis.attribution

Regime-conditional Brinson-Hood-Beebower (1986) decomposition.

Why this matters
----------------
A strategy can beat its benchmark for two entirely different reasons:
  1. Regime allocation effect: it happened to run during bull regimes
     more than the benchmark did (luck / timing).
  2. Selection effect: within each regime, it generated higher returns
     than the benchmark did in that same regime (genuine skill).

The BHB decomposition separates these:

  Active return = Allocation effect + Selection effect + Interaction

  Allocation_i  = (w_p,i - w_b,i) × (R_b,i - R_b)
  Selection_i   = w_b,i × (R_p,i - R_b,i)
  Interaction_i = (w_p,i - w_b,i) × (R_p,i - R_b,i)

where:
  w_p,i = fraction of time strategy spent in regime i
  w_b,i = fraction of time benchmark spent in regime i
  R_p,i = strategy return in regime i
  R_b,i = benchmark return in regime i
  R_b   = benchmark total return

If the strategy and benchmark share the same regime labels (typical case),
allocation effects are zero and attribution is pure selection. Attribution
becomes interesting when comparing two strategies with independent HMM fits.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray


def regime_attribution(
    strategy_returns: NDArray[np.float64] | pd.Series,
    benchmark_returns: NDArray[np.float64] | pd.Series,
    strategy_regime_labels: NDArray[np.int32],
    benchmark_regime_labels: NDArray[np.int32] | None = None,
    name_map: dict[int, str] | None = None,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """
    Brinson-Hood-Beebower regime attribution.

    Parameters
    ----------
    strategy_returns : NDArray | pd.Series
        Per-period strategy returns.
    benchmark_returns : NDArray | pd.Series
        Per-period benchmark returns (same length).
    strategy_regime_labels : NDArray[np.int32]
        Regime label per period for the strategy.
    benchmark_regime_labels : NDArray[np.int32] | None
        Regime labels for the benchmark. If None, the strategy labels
        are used for both (allocation effects = 0 by construction).
    name_map : dict[int, str] | None
        Regime index to name mapping.
    periods_per_year : int
        For annualising per-regime returns.

    Returns
    -------
    pd.DataFrame
        One row per regime + one totals row. Columns:
        regime_name, weight_strategy, weight_benchmark,
        return_strategy (ann), return_benchmark (ann),
        allocation_effect, selection_effect, interaction_effect,
        total_active_contribution.
    """
    from stratbench.metrics.core import annualised_return

    if isinstance(strategy_returns, pd.Series):
        r_p = strategy_returns.values.astype(np.float64)
    else:
        r_p = np.asarray(strategy_returns, dtype=np.float64)

    if isinstance(benchmark_returns, pd.Series):
        r_b = benchmark_returns.values.astype(np.float64)
    else:
        r_b = np.asarray(benchmark_returns, dtype=np.float64)

    if len(r_p) != len(r_b):
        raise ValueError(
            f"strategy_returns length {len(r_p)} != "
            f"benchmark_returns length {len(r_b)}"
        )

    lbl_p = strategy_regime_labels
    lbl_b = benchmark_regime_labels if benchmark_regime_labels is not None else lbl_p

    if len(lbl_p) != len(r_p) or len(lbl_b) != len(r_b):
        raise ValueError("Regime label arrays must match returns length.")

    n = len(r_p)
    all_labels = sorted(set(lbl_p.tolist()) | set(lbl_b.tolist()))
    nm = name_map or {}

    # Overall benchmark return (annualised)
    R_b_total = annualised_return(r_b, periods_per_year)

    rows = []
    for lbl in all_labels:
        mask_p = lbl_p == lbl
        mask_b = lbl_b == lbl

        w_p = float(mask_p.sum()) / n  # strategy weight in regime
        w_b = float(mask_b.sum()) / n  # benchmark weight in regime

        r_p_regime = r_p[mask_p]
        r_b_regime = r_b[mask_b]

        R_p_i = annualised_return(r_p_regime, periods_per_year) if len(r_p_regime) >= 2 else np.nan
        R_b_i = annualised_return(r_b_regime, periods_per_year) if len(r_b_regime) >= 2 else np.nan

        if np.isnan(R_b_i):
            R_b_i = 0.0

        # BHB decomposition
        allocation  = (w_p - w_b) * (R_b_i - R_b_total)
        selection   = w_b * ((R_p_i if not np.isnan(R_p_i) else 0.0) - R_b_i)
        interaction = (w_p - w_b) * ((R_p_i if not np.isnan(R_p_i) else 0.0) - R_b_i)
        total       = allocation + selection + interaction

        rows.append({
            "regime":                  lbl,
            "regime_name":             nm.get(lbl, f"Regime {lbl}"),
            "weight_strategy":         w_p,
            "weight_benchmark":        w_b,
            "ann_return_strategy":     R_p_i,
            "ann_return_benchmark":    R_b_i,
            "allocation_effect":       allocation,
            "selection_effect":        selection,
            "interaction_effect":      interaction,
            "total_active_contribution": total,
        })

    df = pd.DataFrame(rows)

    # Totals row
    totals = {
        "regime":                  -1,
        "regime_name":             "TOTAL",
        "weight_strategy":         df["weight_strategy"].sum(),
        "weight_benchmark":        df["weight_benchmark"].sum(),
        "ann_return_strategy":     annualised_return(r_p, periods_per_year),
        "ann_return_benchmark":    R_b_total,
        "allocation_effect":       df["allocation_effect"].sum(),
        "selection_effect":        df["selection_effect"].sum(),
        "interaction_effect":      df["interaction_effect"].sum(),
        "total_active_contribution": df["total_active_contribution"].sum(),
    }
    df = pd.concat([df, pd.DataFrame([totals])], ignore_index=True)
    return df


def print_attribution(df: pd.DataFrame) -> None:
    """
    Print a formatted attribution table to the terminal.

    Parameters
    ----------
    df : pd.DataFrame
        Output from regime_attribution().
    """
    from rich import box
    from rich.console import Console
    from rich.table import Table

    console = Console()
    console.rule("[bold cyan]Regime Attribution (BHB 1986)[/bold cyan]")

    t = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold white")
    t.add_column("Regime",       style="dim", width=26)
    t.add_column("Wt Strat",     justify="right", width=9)
    t.add_column("Wt Bench",     justify="right", width=9)
    t.add_column("Ret Strat",    justify="right", width=10)
    t.add_column("Ret Bench",    justify="right", width=10)
    t.add_column("Alloc",        justify="right", width=8)
    t.add_column("Select",       justify="right", width=8)
    t.add_column("Inter",        justify="right", width=8)
    t.add_column("Total Active", justify="right", width=12)

    def _pct(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "[dim]—[/dim]"
        color = "green" if v > 0 else ("red" if v < 0 else "white")
        return f"[{color}]{v*100:+.2f}%[/{color}]"

    def _wt(v):
        return f"{v*100:.1f}%"

    for _, row in df.iterrows():
        is_total = row["regime_name"] == "TOTAL"
        style = "bold" if is_total else ""
        t.add_row(
            f"[{style}]{row['regime_name']}[/{style}]" if style else row["regime_name"],
            _wt(row["weight_strategy"]),
            _wt(row["weight_benchmark"]),
            _pct(row["ann_return_strategy"]),
            _pct(row["ann_return_benchmark"]),
            _pct(row["allocation_effect"]),
            _pct(row["selection_effect"]),
            _pct(row["interaction_effect"]),
            _pct(row["total_active_contribution"]),
        )

    console.print(t)
