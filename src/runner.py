"""Evaluation runner that orchestrates metrics and judges."""

from dataclasses import dataclass, field

import structlog

from src.config import Settings
from src.metrics.base import BaseMetric

logger = structlog.get_logger()


@dataclass
class EvalResult:
    """Result of evaluating a single prompt."""

    prompt: str
    expected: str
    prediction: str
    metrics_scores: dict[str, float] = field(default_factory=dict)
    judge_verdicts: dict[str, dict] = field(default_factory=dict)


class EvalRunner:
    """Orchestrates running evaluations with metrics and judges.

    Attributes:
        settings: Application configuration.
        metrics: Dictionary mapping metric names to metric instances.
        judges: Dictionary mapping judge names to judge agent instances.
    """

    def __init__(
        self,
        settings: Settings,
        metrics: dict[str, BaseMetric] | None = None,
        judges: dict | None = None,
    ) -> None:
        self.settings = settings
        self.metrics = metrics or {}
        self.judges = judges or {}

    def run_single(self, prompt: str, expected: str, model: str = "") -> EvalResult:
        """Run evaluation on a single prompt.

        Args:
            prompt: The input prompt.
            expected: The expected/reference answer.
            model: The model identifier (used for logging).

        Returns:
            An EvalResult with computed metric scores.
        """
        # For now, prediction is a placeholder since we don't call a live model
        prediction = expected  # In production, this would call the LLM

        logger.info("running_single_eval", prompt=prompt[:50], model=model)

        metrics_scores: dict[str, float] = {}
        for name, metric in self.metrics.items():
            score = metric.compute(prediction, expected)
            metrics_scores[name] = score
            logger.debug("metric_computed", metric=name, score=score)

        return EvalResult(
            prompt=prompt,
            expected=expected,
            prediction=prediction,
            metrics_scores=metrics_scores,
        )

    def run_dataset(self, dataset: list[dict], model: str = "") -> list[EvalResult]:
        """Run evaluation on an entire dataset.

        Args:
            dataset: List of dicts with 'prompt' and 'expected_answer' keys.
            model: The model identifier.

        Returns:
            A list of EvalResult objects.
        """
        results: list[EvalResult] = []
        for item in dataset:
            prompt = item["prompt"]
            expected = item["expected_answer"]
            result = self.run_single(prompt, expected, model)
            results.append(result)

        logger.info("dataset_evaluation_complete", total=len(results))
        return results
