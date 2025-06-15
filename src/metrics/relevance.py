"""Relevance metric based on keyword overlap."""


class RelevanceMetric:
    """Computes relevance score based on keyword overlap between prediction and reference."""

    def compute(self, prediction: str, reference: str) -> float:
        """Return the proportion of reference keywords found in prediction.

        Tokenizes both strings into lowercase word sets and computes
        the fraction of reference tokens present in the prediction.
        """
        pred_tokens = set(prediction.strip().lower().split())
        ref_tokens = set(reference.strip().lower().split())

        if not ref_tokens:
            return 1.0 if not pred_tokens else 0.0

        overlap = pred_tokens & ref_tokens
        return len(overlap) / len(ref_tokens)
