"""JSON report generation for evaluation results."""

import json
from dataclasses import asdict

from src.runner import EvalResult


def generate_json_report(results: list[EvalResult]) -> str:
    """Generate a JSON report from evaluation results.

    Args:
        results: List of EvalResult objects.

    Returns:
        A JSON-formatted string containing the report.
    """
    report = {
        "summary": {
            "total_evaluations": len(results),
            "average_metrics": _compute_averages(results),
        },
        "results": [asdict(r) for r in results],
    }
    return json.dumps(report, indent=2)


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
