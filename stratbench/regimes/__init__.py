"""
stratbench.regimes
------------------
Regime detection and labelling via Gaussian Hidden Markov Models.
"""

from stratbench.regimes.detector import RegimeDetector
from stratbench.regimes.labels import assign_regime_names, regime_summary, relabel_array

__all__ = [
    "RegimeDetector",
    "assign_regime_names",
    "relabel_array",
    "regime_summary",
]
