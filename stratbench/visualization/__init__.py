"""
stratbench.visualization
------------------------
Terminal scorecards and matplotlib/seaborn charts.
"""

from stratbench.visualization.heatmap import plot_metric_comparison_bars, plot_regime_heatmap
from stratbench.visualization.plots import plot_strategy_dashboard
from stratbench.visualization.scorecard import (
    print_comparison_table,
    print_overall_scorecard,
    print_regime_scorecard,
)

__all__ = [
    "print_overall_scorecard",
    "print_regime_scorecard",
    "print_comparison_table",
    "plot_strategy_dashboard",
    "plot_regime_heatmap",
    "plot_metric_comparison_bars",
]
