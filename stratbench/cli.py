"""
stratbench CLI

Usage:
    stratbench run   --input returns.csv [--name NAME] [--regimes N] [--output DIR]
    stratbench compare --inputs strat1.csv strat2.csv ... [--regimes N] [--output DIR]
"""

from __future__ import annotations

from pathlib import Path

import click
from rich.console import Console

_console = Console()


@click.group()
@click.version_option(package_name="stratbench")
def main() -> None:
    """StratBench — regime-aware algorithmic strategy benchmarking."""


@main.command("run")
@click.option(
    "--input", "-i",
    "input_path",
    required=True,
    type=click.Path(exists=True, path_type=Path),
    help="Path to CSV file containing return data.",
)
@click.option(
    "--name", "-n",
    default="Strategy",
    show_default=True,
    help="Strategy display name.",
)
@click.option(
    "--regimes", "-r",
    default=3,
    show_default=True,
    type=click.IntRange(2, 8),
    help="Number of regimes to detect.",
)
@click.option(
    "--date-col",
    default=None,
    help="Name of the date column in the CSV (default: first column).",
)
@click.option(
    "--return-col",
    default=None,
    help="Name of the return column in the CSV (default: first numeric column).",
)
@click.option(
    "--output", "-o",
    "output_dir",
    default=None,
    type=click.Path(path_type=Path),
    help="Directory to export results. If omitted, only prints to terminal.",
)
@click.option(
    "--no-bootstrap",
    is_flag=True,
    default=False,
    help="Skip bootstrap CI computation (faster).",
)
@click.option(
    "--bootstrap-samples",
    default=1000,
    show_default=True,
    type=click.IntRange(100, 10_000),
    help="Number of bootstrap resamples for CI estimation.",
)
@click.option(
    "--periods-per-year",
    default=252,
    show_default=True,
    help="Trading periods per year (252=daily, 52=weekly, 12=monthly).",
)
def run_command(
    input_path: Path,
    name: str,
    regimes: int,
    date_col: str | None,
    return_col: str | None,
    output_dir: Path | None,
    no_bootstrap: bool,
    bootstrap_samples: int,
    periods_per_year: int,
) -> None:
    """
    Benchmark a single strategy from a CSV return file.
    """
    from stratbench.benchmark import Benchmark

    _console.print(f"\n[bold cyan]StratBench[/bold cyan] — benchmarking "
                f"[white]{name}[/white]")
    _console.print(f"  Input : {input_path}")
    _console.print(f"  Regimes: {regimes}\n")

    try:
        bench = Benchmark(
            returns=input_path,
            strategy_name=name,
            date_col=date_col,
            return_col=return_col,
            periods_per_year=periods_per_year,
        )
    except (ValueError, FileNotFoundError) as exc:
        _console.print(f"[bold red]Error loading data:[/bold red] {exc}")
        raise SystemExit(1)

    try:
        bench.detect_regimes(n_regimes=regimes)
    except Exception as exc:
        _console.print(f"[bold red]Regime detection failed:[/bold red] {exc}")
        raise SystemExit(1)

    try:
        bench.score(
            n_bootstrap=None if no_bootstrap else bootstrap_samples,
        )
    except Exception as exc:
        _console.print(f"[bold red]Scoring failed:[/bold red] {exc}")
        raise SystemExit(1)

    bench.report()

    if output_dir is not None:
        try:
            written = bench.export(output_dir)
            _console.print(
                f"\n[bold green]Exported {len(written)} file(s) to:"
                f"[/bold green] {output_dir.resolve()}"
            )
            for key, path in written.items():
                _console.print(f"  [dim]{key}[/dim] → {path}")
        except Exception as exc:
            _console.print(f"[bold red]Export failed:[/bold red] {exc}")
            raise SystemExit(1)


@main.command("compare")
@click.option(
    "--inputs", "-i",
    "input_paths",
    required=True,
    multiple=True,
    type=click.Path(exists=True, path_type=Path),
    help="Paths to CSV files (one per strategy). Use --inputs multiple times.",
)
@click.option(
    "--names", "-n",
    multiple=True,
    help="Strategy names in same order as --inputs. Defaults to filenames.",
)
@click.option(
    "--regimes", "-r",
    default=3,
    show_default=True,
    type=click.IntRange(2, 8),
    help="Number of regimes to detect per strategy.",
)
@click.option(
    "--output", "-o",
    "output_dir",
    default=None,
    type=click.Path(path_type=Path),
    help="Directory to export comparison results.",
)
@click.option(
    "--bootstrap-samples",
    default=1000,
    show_default=True,
    type=click.IntRange(100, 10_000),
    help="Number of bootstrap resamples.",
)
@click.option(
    "--periods-per-year",
    default=252,
    show_default=True,
    help="Trading periods per year.",
)
def compare_command(
    input_paths: tuple[Path, ...],
    names: tuple[str, ...],
    regimes: int,
    output_dir: Path | None,
    bootstrap_samples: int,
    periods_per_year: int,
) -> None:
    """
    Compare multiple strategies from CSV return files.
    """
    from stratbench.comparison import ComparisonSuite

    if len(input_paths) < 2:
        _console.print("[bold red]Error:[/bold red] provide at least 2 --inputs for comparison.")
        raise SystemExit(1)

    # Resolve strategy names
    resolved_names: list[str] = []
    for i, path in enumerate(input_paths):
        if i < len(names) and names[i]:
            resolved_names.append(names[i])
        else:
            resolved_names.append(path.stem)

    _console.print(f"\n[bold cyan]StratBench[/bold cyan] — comparing {len(input_paths)} strategies")
    for n, p in zip(resolved_names, input_paths):
        _console.print(f"  [white]{n}[/white] ← {p}")
    _console.print()

    suite = ComparisonSuite(
        periods_per_year=periods_per_year,
        n_regimes=regimes,
        n_bootstrap=bootstrap_samples,
    )

    for name, path in zip(resolved_names, input_paths):
        try:
            suite.add(name, path)
        except (ValueError, FileNotFoundError) as exc:
            _console.print(f"[bold red]Error loading '{name}':[/bold red] {exc}")
            raise SystemExit(1)

    try:
        suite.run()
    except Exception as exc:
        _console.print(f"[bold red]Run failed:[/bold red] {exc}")
        raise SystemExit(1)

    suite.compare()

    if output_dir is not None:
        try:
            written = suite.export(output_dir)
            _console.print(
                f"\n[bold green]Exported {len(written)} "
                f"file(s) to:[/bold green] {output_dir.resolve()}"
            )
        except Exception as exc:
            _console.print(f"[bold red]Export failed:[/bold red] {exc}")
            raise SystemExit(1)
