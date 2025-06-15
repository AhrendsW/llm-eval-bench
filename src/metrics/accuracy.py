"""Accuracy metrics for exact and fuzzy string matching."""

from difflib import SequenceMatcher


class ExactMatchMetric:
    """Compares prediction vs reference exactly (case-insensitive, stripped)."""

    def compute(self, prediction: str, reference: str) -> float:
        """Return 1.0 if prediction matches reference exactly, else 0.0.

        Comparison is case-insensitive and strips leading/trailing whitespace.
        """
        return 1.0 if prediction.strip().lower() == reference.strip().lower() else 0.0


class FuzzyMatchMetric:
    """Computes similarity between prediction and reference using SequenceMatcher."""

    def compute(self, prediction: str, reference: str) -> float:
        """Return a similarity ratio between 0.0 and 1.0.

        Uses difflib.SequenceMatcher for string similarity comparison.
        """
        return SequenceMatcher(None, prediction.strip().lower(), reference.strip().lower()).ratio()
