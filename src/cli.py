"""Command-line interface for LLM Eval Bench."""

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from src.config import Settings
from src.datasets import load_dataset
from src.metrics.accuracy import ExactMatchMetric, FuzzyMatchMetric
from src.metrics.base import BaseMetric
from src.metrics.relevance import RelevanceMetric
from src.reports.json_report import generate_json_report
from src.reports.markdown_report import generate_markdown_report
from src.runner import EvalRunner

app = typer.Typer(
    name="eval-bench",
    help="LLM Eval Bench - Evaluation framework with Agno agents as judges.",
)
console = Console()


@app.command()
def run(
    dataset_path: Annotated[str, typer.Argument(help="Path to the YAML dataset file")],
    model: Annotated[str, typer.Option(help="Model to evaluate")] = "gpt-4o-mini",
    output: Annotated[str | None, typer.Option(help="Output file path")] = None,
    format: Annotated[str, typer.Option(help="Output format: json or markdown")] = "json",
) -> None:
    """Run evaluation on a dataset."""
    settings = Settings()
    metrics: dict[str, BaseMetric] = {
        "exact_match": ExactMatchMetric(),
        "fuzzy_match": FuzzyMatchMetric(),
        "relevance": RelevanceMetric(),
    }
    runner = EvalRunner(settings=settings, metrics=metrics)

    console.print(f"[bold]Loading dataset from {dataset_path}...[/bold]")
    data = load_dataset(dataset_path)
    console.print(f"[green]Loaded {len(data)} items[/green]")

    results = runner.run_dataset(data, model=model)

    if format == "markdown":
        report = generate_markdown_report(results)
    else:
        report = generate_json_report(results)

    if output:
        Path(output).write_text(report)
        console.print(f"[green]Report saved to {output}[/green]")
    else:
        console.print(report)


@app.command()
def compare(
    file_a: Annotated[str, typer.Argument(help="First results JSON file")],
    file_b: Annotated[str, typer.Argument(help="Second results JSON file")],
) -> None:
    """Compare two model evaluation results."""
    import json

    path_a = Path(file_a)
    path_b = Path(file_b)

    if not path_a.exists():
        console.print(f"[red]File not found: {file_a}[/red]")
        raise typer.Exit(code=1)
    if not path_b.exists():
        console.print(f"[red]File not found: {file_b}[/red]")
        raise typer.Exit(code=1)

    data_a = json.loads(path_a.read_text())
    data_b = json.loads(path_b.read_text())

    table = Table(title="Model Comparison")
    table.add_column("Metric", style="cyan")
    table.add_column("Model A", style="green")
    table.add_column("Model B", style="yellow")
    table.add_column("Diff", style="magenta")

    avg_a = data_a.get("summary", {}).get("average_metrics", {})
    avg_b = data_b.get("summary", {}).get("average_metrics", {})

    all_metrics = set(avg_a.keys()) | set(avg_b.keys())
    for metric in sorted(all_metrics):
        val_a = avg_a.get(metric, 0.0)
        val_b = avg_b.get(metric, 0.0)
        diff = val_a - val_b
        table.add_row(metric, f"{val_a:.4f}", f"{val_b:.4f}", f"{diff:+.4f}")

    console.print(table)


@app.command()
def report(
    input_file: Annotated[str, typer.Argument(help="Input results JSON file")],
    format: Annotated[str, typer.Option(help="Output format: json or markdown")] = "markdown",
    output: Annotated[str | None, typer.Option(help="Output file path")] = None,
) -> None:
    """Generate a report from evaluation results."""
    import json

    path = Path(input_file)
    if not path.exists():
        console.print(f"[red]File not found: {input_file}[/red]")
        raise typer.Exit(code=1)

    data = json.loads(path.read_text())
    from src.runner import EvalResult

    results = [
        EvalResult(
            prompt=r["prompt"],
            expected=r["expected"],
            prediction=r["prediction"],
            metrics_scores=r.get("metrics_scores", {}),
            judge_verdicts=r.get("judge_verdicts", {}),
        )
        for r in data.get("results", [])
    ]

    if format == "markdown":
        report_text = generate_markdown_report(results)
    else:
        report_text = generate_json_report(results)

    if output:
        Path(output).write_text(report_text)
        console.print(f"[green]Report saved to {output}[/green]")
    else:
        console.print(report_text)
