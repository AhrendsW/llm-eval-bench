"""Base metric protocol for all evaluation metrics."""

from typing import Protocol, runtime_checkable


@runtime_checkable
class BaseMetric(Protocol):
    """Protocol that all evaluation metrics must implement."""

    def compute(self, prediction: str, reference: str) -> float:
        """Compute the metric score between prediction and reference.

        Args:
            prediction: The model's output.
            reference: The expected/reference answer.

        Returns:
            A float score, typically between 0.0 and 1.0.
        """
        ...
