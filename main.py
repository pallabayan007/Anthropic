"""
CLI entry point:

  python -m llm_drift capture-baseline
  python -m llm_drift measure-drift
  python -m llm_drift history
"""
import sys
import click
from rich.console import Console

from .config import DriftConfig
from .drift_calculator import DriftCalculator
from .reporter import print_drift_report, print_history_report
from .storage import ResponseStorage

console = Console()


@click.group()
def cli() -> None:
    """LLM Outcome Drift Calculator — monitor behavioural changes in LLM responses."""


@cli.command("capture-baseline")
@click.option("--model", default="claude-opus-5", show_default=True, help="Claude model ID")
@click.option("--max-tokens", default=2048, show_default=True, help="Max output tokens per call")
@click.option("--storage", default="llm_drift_data", show_default=True, help="Storage directory")
def capture_baseline(model: str, max_tokens: int, storage: str) -> None:
    """Query all benchmark prompts and save responses as the comparison baseline."""
    config = DriftConfig(model=model, max_tokens=max_tokens, storage_path=storage)
    calc = DriftCalculator(config)
    try:
        calc.capture_baseline()
    except Exception as exc:
        console.print(f"[red]Error:[/red] {exc}")
        sys.exit(1)


@cli.command("measure-drift")
@click.option("--model", default="claude-opus-5", show_default=True, help="Claude model ID")
@click.option("--max-tokens", default=2048, show_default=True, help="Max output tokens per call")
@click.option("--storage", default="llm_drift_data", show_default=True, help="Storage directory")
@click.option("--threshold", default=0.30, show_default=True, help="Drift alert threshold (0–1)")
def measure_drift(model: str, max_tokens: int, storage: str, threshold: float) -> None:
    """Query all prompts and compare responses to the baseline."""
    config = DriftConfig(
        model=model,
        max_tokens=max_tokens,
        storage_path=storage,
        drift_threshold=threshold,
    )
    calc = DriftCalculator(config)
    try:
        report = calc.measure_drift()
        print_drift_report(report)
        status = report["aggregate"]["overall_status"]
        sys.exit(1 if status == "DRIFTED" else 0)
    except RuntimeError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        sys.exit(1)


@cli.command("history")
@click.option("--storage", default="llm_drift_data", show_default=True, help="Storage directory")
def history(storage: str) -> None:
    """Show the full drift run history."""
    store = ResponseStorage(storage)
    print_history_report(store.load_history())


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
