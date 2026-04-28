"""
stratbench.analysis
-------------------
Advanced decomposition and statistical analysis modules.

Modules
-------
rolling         : RollingAnalyser — time-varying metrics over configurable windows
drawdown_decomp : Full episode table, Ulcer Index, Martin Ratio, Pain Index
attribution     : Brinson-Hood-Beebower regime-conditional return attribution
factor_exposure : Multi-factor OLS with Newey-West HAC standard errors
significance    : Sharpe significance, pairwise Sharpe test, JB, Ljung-Box, Runs
"""

from stratbench.analysis.attribution import (
    print_attribution,
    regime_attribution,
)
from stratbench.analysis.drawdown_decomp import (
    drawdown_episodes,
    drawdown_summary,
    martin_ratio,
    pain_index,
    plot_drawdown_decomp,
    ulcer_index,
)
from stratbench.analysis.factor_exposure import (
    build_synthetic_factors,
    factor_regression,
    print_factor_results,
)
from stratbench.analysis.rolling import RollingAnalyser
from stratbench.analysis.significance import (
    compare_sharpe_ratios,
    full_significance_report,
    jarque_bera_test,
    ljung_box_test,
    print_significance_report,
    runs_test,
    sharpe_significance,
)

__all__ = [
    # rolling
    "RollingAnalyser",
    # drawdown
    "drawdown_episodes",
    "drawdown_summary",
    "ulcer_index",
    "pain_index",
    "martin_ratio",
    "plot_drawdown_decomp",
    # attribution
    "regime_attribution",
    "print_attribution",
    # factor exposure
    "factor_regression",
    "build_synthetic_factors",
    "print_factor_results",
    # significance
    "sharpe_significance",
    "compare_sharpe_ratios",
    "jarque_bera_test",
    "ljung_box_test",
    "runs_test",
    "full_significance_report",
    "print_significance_report",
]
