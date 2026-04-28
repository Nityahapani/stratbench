"""
StratBench — Regime-aware algorithmic strategy benchmarking.
"""

from stratbench.benchmark import Benchmark
from stratbench.comparison import ComparisonSuite
from stratbench.io import export_all, load_returns
from stratbench.metrics import (
    alpha_beta,
    annualised_return,
    annualised_volatility,
    bootstrap_all_metrics,
    bootstrap_ci,
    calmar_ratio,
    compute_all,
    compute_regime_metrics,
    cornish_fisher_var,
    cvar,
    drawdown_stats,
    excess_kurtosis,
    information_ratio,
    max_drawdown,
    omega_ratio,
    profit_factor,
    regime_coverage,
    regime_sojourn_times,
    regime_transition_matrix,
    sharpe_ratio,
    skewness,
    sortino_ratio,
    tail_ratio,
    treynor_ratio,
    value_at_risk,
    win_rate,
)
from stratbench.regimes import RegimeDetector, assign_regime_names, regime_summary, relabel_array

__version__ = "0.4.0"

__all__ = [
    "Benchmark",
    "ComparisonSuite",
    "RegimeDetector",
    "assign_regime_names",
    "relabel_array",
    "regime_summary",
    "sharpe_ratio",
    "sortino_ratio",
    "calmar_ratio",
    "max_drawdown",
    "drawdown_stats",
    "annualised_return",
    "annualised_volatility",
    "win_rate",
    "profit_factor",
    "alpha_beta",
    "value_at_risk",
    "cvar",
    "omega_ratio",
    "tail_ratio",
    "skewness",
    "excess_kurtosis",
    "compute_all",
    "bootstrap_ci",
    "bootstrap_all_metrics",
    "compute_regime_metrics",
    "regime_coverage",
    "regime_transition_matrix",
    "load_returns",
    "export_all",
    "cornish_fisher_var",
    "information_ratio",
    "treynor_ratio",
    "regime_sojourn_times",
    "__version__",
]

from stratbench import analysis  # noqa: F401 — expose subpackage
