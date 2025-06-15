"""Cost metric that estimates token cost based on model pricing."""

# Pricing per 1K tokens (input, output) in USD
MODEL_PRICING: dict[str, dict[str, float]] = {
    "gpt-4o": {"input": 0.0025, "output": 0.01},
    "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
    "gpt-4-turbo": {"input": 0.01, "output": 0.03},
    "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015},
    "o1-mini": {"input": 0.003, "output": 0.012},
}

# Rough estimate: 1 token ~ 4 characters
CHARS_PER_TOKEN = 4


class CostMetric:
    """Estimates the cost of a model call based on token count and model pricing.

    Attributes:
        model: The model identifier for pricing lookup.
    """

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self.model = model

    def _estimate_tokens(self, text: str) -> int:
        """Estimate the number of tokens in a text string."""
        return max(1, len(text) // CHARS_PER_TOKEN)

    def compute(self, prediction: str, reference: str) -> float:
        """Estimate the cost in USD for the prediction.

        Uses the reference as a proxy for the input prompt and the
        prediction as the output. Returns cost in USD.
        """
        pricing = MODEL_PRICING.get(self.model, MODEL_PRICING["gpt-4o-mini"])

        input_tokens = self._estimate_tokens(reference)
        output_tokens = self._estimate_tokens(prediction)

        input_cost = (input_tokens / 1000) * pricing["input"]
        output_cost = (output_tokens / 1000) * pricing["output"]

        return input_cost + output_cost
