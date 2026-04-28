"""
Regime labelling: maps raw integer HMM states to human-readable names.

After fitting, regimes are sorted and named based on their mean daily return
and mean rolling volatility:

    - High positive return, low vol  → "Bull / Trending"
    - High negative return, high vol → "Bear / Crisis"
    - Low return magnitude, low vol  → "Low-vol Drift"
    - Low return magnitude, high vol → "High-vol Chop"
    - Remaining states               → "Regime N"
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

# Feature column indices (must match _build_feature_matrix order)
_COL_RETURN = 0
_COL_VOL = 1
_COL_MOM = 2

_REGIME_NAMES = [
    "Bull / Trending",
    "Bear / Crisis",
    "Low-vol Drift",
    "High-vol Chop",
    "Mixed / Transitional",
]


def assign_regime_names(
    regime_means: NDArray[np.float64],
) -> dict[int, str]:
    """
    Assign descriptive names to HMM regime indices based on their feature means.

    Parameters
    ----------
    regime_means : NDArray[np.float64]
        Shape (n_regimes, n_features). Typically ``RegimeDetector.regime_means``.
        Columns must be [return, rolling_vol, rolling_momentum].

    Returns
    -------
    dict[int, str]
        Mapping of regime index (int) → human-readable name (str).
    """
    n_regimes = regime_means.shape[0]
    if regime_means.shape[1] < 2:
        # Fall back to generic names if features are missing
        return {i: f"Regime {i}" for i in range(n_regimes)}

    mean_returns = regime_means[:, _COL_RETURN]
    mean_vols = regime_means[:, _COL_VOL]

    assigned: dict[int, str] = {}
    used_names: set[str] = set()

    # Score each regime on two dimensions
    # return_rank: higher = more positive returns
    # vol_rank: lower = lower volatility
    return_ranks = np.argsort(np.argsort(mean_returns))  # 0 = lowest return
    vol_ranks = np.argsort(np.argsort(mean_vols))        # 0 = lowest vol

    for i in range(n_regimes):
        rr = int(return_ranks[i])  # 0-indexed rank among all regimes
        vr = int(vol_ranks[i])

        # Characterise regime
        high_return = rr == n_regimes - 1
        low_return = rr == 0
        low_vol = vr == 0
        high_vol = vr == n_regimes - 1

        if high_return and low_vol:
            candidate = "Bull / Trending"
        elif low_return and high_vol:
            candidate = "Bear / Crisis"
        elif low_vol and not high_return:
            candidate = "Low-vol Drift"
        elif high_vol and not low_return:
            candidate = "High-vol Chop"
        else:
            candidate = "Mixed / Transitional"

        # Deduplicate: if name already taken, append index
        name = candidate
        if name in used_names:
            name = f"{candidate} ({i})"
        used_names.add(name)
        assigned[i] = name

    return assigned


def relabel_array(
    labels: NDArray[np.int32],
    name_map: dict[int, str],
) -> list[str]:
    """
    Convert an integer label array to a list of string regime names.

    Parameters
    ----------
    labels : NDArray[np.int32]
        Integer regime label per period.
    name_map : dict[int, str]
        Mapping from integer label to name (from ``assign_regime_names``).

    Returns
    -------
    list[str]
        String regime name per period.
    """
    return [name_map.get(int(lbl), f"Unknown ({lbl})") for lbl in labels]


def regime_summary(
    labels: NDArray[np.int32],
    name_map: dict[int, str],
) -> list[dict[str, object]]:
    """
    Summarise contiguous regime segments.

    Returns a list of dicts with keys: ``start``, ``end``, ``label``, ``name``,
    ``length`` — one dict per contiguous run of the same regime.

    Parameters
    ----------
    labels : NDArray[np.int32]
        Integer regime label per period.
    name_map : dict[int, str]
        Mapping from integer label to name.

    Returns
    -------
    list[dict[str, object]]
        Sorted list of regime segment descriptors.
    """
    if len(labels) == 0:
        return []

    segments: list[dict[str, object]] = []
    start = 0
    current = int(labels[0])

    for i in range(1, len(labels)):
        if int(labels[i]) != current:
            segments.append(
                {
                    "start": start,
                    "end": i - 1,
                    "label": current,
                    "name": name_map.get(current, f"Regime {current}"),
                    "length": i - start,
                }
            )
            start = i
            current = int(labels[i])

    # Final segment
    segments.append(
        {
            "start": start,
            "end": len(labels) - 1,
            "label": current,
            "name": name_map.get(current, f"Regime {current}"),
            "length": len(labels) - start,
        }
    )

    return segments
