"""
Export utilities: save scorecards as CSV and plots as PNG.
"""

from __future__ import annotations

from pathlib import Path


def export_scorecard_csv(
    scorecard: dict[str, object],
    output_path: "str | Path",
) -> Path:
    """
    Write a flat metric scorecard dict to a CSV file.

    Parameters
    ----------
    scorecard : dict[str, object]
        Flat mapping of metric name -> value. Values may be scalars or
        nested dicts (e.g. from bootstrap_all_metrics); nested dicts are
        flattened with double-underscore separators.
    output_path : str | Path
        Destination file path (including ``.csv`` extension).

    Returns
    -------
    Path
        Absolute path to the written file.
    """
    import pandas as pd

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    flat = _flatten_dict(scorecard)
    df = pd.DataFrame(list(flat.items()), columns=["metric", "value"])
    df.to_csv(out, index=False)
    return out.resolve()


def export_regime_scorecard_csv(
    regime_metrics: dict[int, dict[str, float]],
    name_map: dict[int, str],
    output_path: "str | Path",
) -> Path:
    """
    Write per-regime metric scorecards to a CSV file.

    Parameters
    ----------
    regime_metrics : dict[int, dict[str, float]]
        Per-regime metrics from ``compute_regime_metrics``.
    name_map : dict[int, str]
        Regime index -> name from ``assign_regime_names``.
    output_path : str | Path
        Destination file path.

    Returns
    -------
    Path
        Absolute path to the written file.
    """
    import pandas as pd

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for label, metrics in regime_metrics.items():
        row = {"regime_label": label, "regime_name": name_map.get(label, f"Regime {label}")}
        row.update(metrics)
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    return out.resolve()


def export_figure(fig: "object", output_path: "str | Path", dpi: int = 150) -> Path:
    """
    Save a matplotlib Figure to a PNG file.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure to save.
    output_path : str | Path
        Destination file path (including ``.png`` extension).
    dpi : int
        Output resolution.

    Returns
    -------
    Path
        Absolute path to the written file.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    return out.resolve()


def export_all(
    output_dir: "str | Path",
    scorecard: dict[str, object] | None = None,
    regime_metrics: dict[int, dict[str, float]] | None = None,
    name_map: dict[int, str] | None = None,
    figures: dict[str, "object"] | None = None,
    dpi: int = 150,
) -> dict[str, Path]:
    """
    Convenience wrapper: export everything to *output_dir* at once.

    Parameters
    ----------
    output_dir : str | Path
        Directory where all outputs will be written.
    scorecard : dict | None
        Overall strategy scorecard.
    regime_metrics : dict | None
        Per-regime metrics dict.
    name_map : dict | None
        Regime name mapping (required if *regime_metrics* is provided).
    figures : dict[str, Figure] | None
        Mapping of filename stem -> matplotlib Figure.
    dpi : int
        PNG resolution.

    Returns
    -------
    dict[str, Path]
        Mapping of export key -> absolute file path.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    if scorecard is not None:
        written["scorecard"] = export_scorecard_csv(scorecard, out_dir / "scorecard.csv")

    if regime_metrics is not None:
        nm = name_map or {}
        written["regime_scorecard"] = export_regime_scorecard_csv(
            regime_metrics, nm, out_dir / "regime_scorecard.csv"
        )

    if figures is not None:
        for stem, fig in figures.items():
            path = export_figure(fig, out_dir / f"{stem}.png", dpi=dpi)
            written[stem] = path

    return written


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _flatten_dict(d: dict, parent_key: str = "", sep: str = "__") -> dict[str, object]:
    """Recursively flatten a nested dict."""
    items: list[tuple[str, object]] = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else str(k)
        if isinstance(v, dict):
            items.extend(_flatten_dict(v, new_key, sep).items())
        else:
            items.append((new_key, v))
    return dict(items)
