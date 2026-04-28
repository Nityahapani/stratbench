"""
Input validation and loading for return series.

Accepts:
  - pandas Series with a DatetimeIndex
  - pandas DataFrame with a single numeric column and DatetimeIndex
  - path to a CSV file (date column + return column)

All inputs are validated and returned as a (dates, returns) tuple where
``dates`` is a numpy array of datetime64 and ``returns`` is float64.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def load_returns(
    source: "str | Path | object",
    date_col: str | None = None,
    return_col: str | None = None,
) -> tuple[NDArray[np.datetime64], NDArray[np.float64]]:
    """
    Load and validate a return series from various input formats.

    Parameters
    ----------
    source : str | Path | pd.Series | pd.DataFrame
        Input data. Accepted types:

        * ``str`` or ``Path``: path to a CSV file.
        * ``pd.Series``: values are returns; index must be DatetimeIndex.
        * ``pd.DataFrame``: must have exactly one numeric column (or specify
          *return_col*); index must be DatetimeIndex.

    date_col : str | None
        Column name to use as dates when loading from CSV. If None, the first
        column is tried as the date index.
    return_col : str | None
        Column name to use as returns when loading from CSV or DataFrame.
        If None, the first (or only) numeric column is used.

    Returns
    -------
    tuple[NDArray[np.datetime64], NDArray[np.float64]]
        ``(dates, returns)`` — both length-n arrays, sorted chronologically.

    Raises
    ------
    TypeError
        If *source* type is not supported.
    ValueError
        If the data is malformed, empty, or contains non-finite values.
    FileNotFoundError
        If *source* is a path that does not exist.
    """
    import pandas as pd

    if isinstance(source, (str, Path)):
        return _load_from_csv(Path(source), date_col, return_col)
    elif isinstance(source, pd.Series):
        return _load_from_series(source)
    elif isinstance(source, pd.DataFrame):
        return _load_from_dataframe(source, return_col)
    else:
        raise TypeError(
            f"Unsupported source type: {type(source).__name__}. "
            "Expected str, Path, pd.Series, or pd.DataFrame."
        )


def _load_from_csv(
    path: Path,
    date_col: str | None,
    return_col: str | None,
) -> tuple[NDArray[np.datetime64], NDArray[np.float64]]:
    import pandas as pd

    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed to read CSV at {path}: {exc}") from exc

    if df.empty:
        raise ValueError(f"CSV file is empty: {path}")

    # Resolve date column
    if date_col is not None:
        if date_col not in df.columns:
            raise ValueError(f"date_col '{date_col}' not found in CSV columns: {list(df.columns)}")
        df[date_col] = pd.to_datetime(df[date_col], utc=False)
        df = df.set_index(date_col)
    else:
        # Try first column as date
        first_col = df.columns[0]
        try:
            df[first_col] = pd.to_datetime(df[first_col], utc=False)
            df = df.set_index(first_col)
        except Exception:
            raise ValueError(
                "Could not parse date from first column. "
                "Specify date_col= to identify the date column."
            )

    return _load_from_dataframe(df, return_col)


def _load_from_dataframe(
    df: "object",
    return_col: str | None,
) -> tuple[NDArray[np.datetime64], NDArray[np.float64]]:
    import pandas as pd

    df_: pd.DataFrame = df  # type: ignore[assignment]

    if not isinstance(df_.index, pd.DatetimeIndex):
        raise ValueError(
            "DataFrame index must be a DatetimeIndex. "
            "Set the date column as the index before passing."
        )

    # Resolve return column
    numeric_cols = df_.select_dtypes(include=[np.number]).columns.tolist()
    if return_col is not None:
        if return_col not in df_.columns:
            raise ValueError(
                f"return_col '{return_col}' not found in columns: {list(df_.columns)}"
            )
        series = df_[return_col]
    elif len(numeric_cols) == 1:
        series = df_[numeric_cols[0]]
    elif len(numeric_cols) == 0:
        raise ValueError("DataFrame has no numeric columns.")
    else:
        raise ValueError(
            f"DataFrame has multiple numeric columns: {numeric_cols}. "
            "Specify return_col= to select one."
        )

    return _load_from_series(series)


def _load_from_series(
    series: "object",
) -> tuple[NDArray[np.datetime64], NDArray[np.float64]]:
    import pandas as pd

    s: pd.Series = series  # type: ignore[assignment]

    if not isinstance(s.index, pd.DatetimeIndex):
        raise ValueError(
            "Series index must be a DatetimeIndex. "
            "Ensure the date column is set as the index."
        )

    if s.empty:
        raise ValueError("Return series is empty.")

    # Sort chronologically
    s = s.sort_index()

    returns = s.to_numpy(dtype=np.float64)
    dates = s.index.to_numpy(dtype="datetime64[ns]")

    _validate_return_array(returns)
    return dates, returns


def _validate_return_array(returns: NDArray[np.float64]) -> None:
    """Raise ValueError if the return array has issues."""
    if len(returns) == 0:
        raise ValueError("Return array is empty after loading.")
    if not np.isfinite(returns).all():
        n_bad = int(np.sum(~np.isfinite(returns)))
        raise ValueError(
            f"Return series contains {n_bad} NaN/Inf value(s). "
            "Clean or forward-fill missing data before loading."
        )
    if np.all(returns == 0.0):
        raise ValueError("Return series is all zeros — likely a loading error.")
