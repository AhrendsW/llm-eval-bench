"""Markdown report generation for evaluation results."""

from src.runner import EvalResult


def generate_markdown_report(results: list[EvalResult]) -> str:
    """Generate a Markdown report from evaluation results.

    Args:
        results: List of EvalResult objects.

    Returns:
        A Markdown-formatted string containing the report.
    """
    lines: list[str] = []
    lines.append("# Evaluation Report")
    lines.append("")
    lines.append(f"**Total evaluations:** {len(results)}")
    lines.append("")

    # Summary table
    averages = _compute_averages(results)
    if averages:
        lines.append("## Summary")
        lines.append("")
        lines.append("| Metric | Average Score |")
        lines.append("|--------|--------------|")
        for name, avg in averages.items():
            lines.append(f"| {name} | {avg:.4f} |")
        lines.append("")

    # Detailed results
    lines.append("## Detailed Results")
    lines.append("")
    for i, result in enumerate(results, 1):
        lines.append(f"### Evaluation {i}")
        lines.append("")
        lines.append(f"- **Prompt:** {result.prompt}")
        lines.append(f"- **Expected:** {result.expected}")
        lines.append(f"- **Prediction:** {result.prediction}")
        if result.metrics_scores:
            lines.append("- **Metrics:**")
            for name, score in result.metrics_scores.items():
                lines.append(f"  - {name}: {score:.4f}")
        lines.append("")

    return "\n".join(lines)


def _compute_averages(results: list[EvalResult]) -> dict[str, float]:
    """Compute average scores across all results for each metric."""
    if not results:
        return {}

    all_metrics: dict[str, list[float]] = {}
    for result in results:
        for name, score in result.metrics_scores.items():
            if name not in all_metrics:
                all_metrics[name] = []
            all_metrics[name].append(score)

    return {name: sum(scores) / len(scores) for name, scores in all_metrics.items()}
