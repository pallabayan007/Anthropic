from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.columns import Columns
from rich import box

console = Console()

_STATUS_COLOR = {
    "STABLE": "green",
    "WARNING": "yellow",
    "DRIFTED": "red",
}


def _drift_bar(score: float, width: int = 20) -> str:
    filled = int(score * width)
    bar = "█" * filled + "░" * (width - filled)
    color = "green" if score < 0.15 else ("yellow" if score < 0.30 else "red")
    return f"[{color}]{bar}[/{color}] {score:.2%}"


def print_drift_report(report: dict) -> None:
    agg = report["aggregate"]
    dist = report["distribution_drift"]
    status = agg["overall_status"]
    color = _STATUS_COLOR.get(status, "white")

    # Header panel
    header_lines = [
        f"[bold]Run ID:[/bold]  {report['run_id']}",
        f"[bold]Model:[/bold]   {report['model']}",
        f"[bold]Time:[/bold]    {report['timestamp']}",
        f"[bold]Baseline:[/bold]{report.get('baseline_timestamp', 'N/A')}",
    ]
    console.print(
        Panel(
            "\n".join(header_lines),
            title=f"[bold {color}]LLM Drift Report — {status}[/bold {color}]",
            border_style=color,
            expand=False,
        )
    )

    # Per-prompt table
    table = Table(
        title="Per-Prompt Drift Metrics",
        box=box.ROUNDED,
        show_lines=True,
        header_style="bold magenta",
    )
    table.add_column("#", justify="right", style="dim", width=3)
    table.add_column("Prompt", max_width=45, no_wrap=False)
    table.add_column("Semantic", justify="center", width=8)
    table.add_column("Lexical", justify="center", width=8)
    table.add_column("Length", justify="center", width=8)
    table.add_column("Drift Score", min_width=28)
    table.add_column("Status", justify="center", width=9)

    for i, m in enumerate(report["per_prompt_metrics"], 1):
        prompt_short = m["prompt"][:80] + ("…" if len(m["prompt"]) > 80 else "")
        status_cell = (
            "[red]DRIFTED[/red]" if m["is_drifted"] else "[green]OK[/green]"
        )
        table.add_row(
            str(i),
            prompt_short,
            f"{m['semantic_similarity']:.2f}",
            f"{m['lexical_similarity']:.2f}",
            f"{m['length_similarity']:.2f}",
            _drift_bar(m["drift_score"]),
            status_cell,
        )

    console.print(table)

    # Aggregate panel
    agg_lines = [
        f"Mean drift score   : [bold]{agg['mean_drift_score']:.4f}[/bold]",
        f"Max drift score    : [bold]{agg['max_drift_score']:.4f}[/bold]",
        f"Drifted prompts    : {agg['drifted_prompt_count']} / {agg['total_prompt_count']}",
        f"Drift threshold    : {agg['drift_threshold']:.2f}",
        "",
        f"KS statistic       : {dist['ks_statistic']:.4f}",
        f"KS p-value         : {dist['ks_p_value']:.4f}",
        f"Length distribution: {'[red]SHIFTED[/red]' if dist['distribution_drifted'] else '[green]STABLE[/green]'}",
        "",
        f"Overall status     : [bold {color}]{status}[/bold {color}]",
    ]
    console.print(
        Panel(
            "\n".join(agg_lines),
            title="Aggregate Summary",
            border_style=color,
            expand=False,
        )
    )


def print_history_report(history: list[dict]) -> None:
    if not history:
        console.print("[yellow]No drift runs recorded yet.[/yellow]")
        return

    table = Table(
        title=f"Drift History ({len(history)} runs)",
        box=box.ROUNDED,
        header_style="bold cyan",
        show_lines=True,
    )
    table.add_column("Run ID", width=10)
    table.add_column("Timestamp", width=26)
    table.add_column("Model", width=20)
    table.add_column("Mean Drift", justify="center", width=12)
    table.add_column("Max Drift", justify="center", width=10)
    table.add_column("Drifted", justify="center", width=10)
    table.add_column("Status", justify="center", width=10)

    for run in history:
        agg = run.get("aggregate", {})
        status = agg.get("overall_status", "?")
        color = _STATUS_COLOR.get(status, "white")
        table.add_row(
            run.get("run_id", "?"),
            run.get("timestamp", "?")[:19],
            run.get("model", "?"),
            f"{agg.get('mean_drift_score', 0):.4f}",
            f"{agg.get('max_drift_score', 0):.4f}",
            f"{agg.get('drifted_prompt_count', 0)}/{agg.get('total_prompt_count', 0)}",
            f"[{color}]{status}[/{color}]",
        )

    console.print(table)
