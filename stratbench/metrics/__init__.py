"""
stratbench.metrics
------------------
Scientifically rigorous performance metrics, bootstrap CI, and per-regime aggregation.
"""

from stratbench.metrics.core import (
    alpha_beta,
    annualised_return,
    annualised_volatility,
    calmar_ratio,
    compute_all,
    cornish_fisher_var,
    cvar,
    drawdown_stats,
    excess_kurtosis,
    information_ratio,
    max_drawdown,
    omega_ratio,
    profit_factor,
    sharpe_ratio,
    skewness,
    sortino_ratio,
    tail_ratio,
    treynor_ratio,
    value_at_risk,
    win_rate,
)
from stratbench.metrics.regime_metrics import (
    compute_regime_metrics,
    regime_coverage,
    regime_sojourn_times,
    regime_transition_matrix,
)
from stratbench.metrics.uncertainty import bootstrap_all_metrics, bootstrap_ci

__all__ = [
    # core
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
    "treynor_ratio",
    "skewness",
    "excess_kurtosis",
    "cornish_fisher_var",
    "information_ratio",
    "compute_all",
    # uncertainty
    "bootstrap_ci",
    "bootstrap_all_metrics",
    # regime
    "compute_regime_metrics",
    "regime_coverage",
    "regime_sojourn_times",
    "regime_transition_matrix",
]
