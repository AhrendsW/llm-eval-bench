"""Tests for all metric classes."""

from src.metrics.accuracy import ExactMatchMetric, FuzzyMatchMetric
from src.metrics.cost import CostMetric
from src.metrics.latency import LatencyMetric
from src.metrics.relevance import RelevanceMetric


class TestExactMatchMetric:
    """Tests for ExactMatchMetric."""

    def test_exact_match(self) -> None:
        metric = ExactMatchMetric()
        assert metric.compute("Paris", "Paris") == 1.0

    def test_exact_match_case_insensitive(self) -> None:
        metric = ExactMatchMetric()
        assert metric.compute("paris", "Paris") == 1.0

    def test_exact_match_with_whitespace(self) -> None:
        metric = ExactMatchMetric()
        assert metric.compute("  Paris  ", "Paris") == 1.0

    def test_no_match(self) -> None:
        metric = ExactMatchMetric()
        assert metric.compute("London", "Paris") == 0.0


class TestFuzzyMatchMetric:
    """Tests for FuzzyMatchMetric."""

    def test_identical_strings(self) -> None:
        metric = FuzzyMatchMetric()
        assert metric.compute("Paris", "Paris") == 1.0

    def test_similar_strings(self) -> None:
        metric = FuzzyMatchMetric()
        score = metric.compute("Pari", "Paris")
        assert 0.5 < score < 1.0

    def test_completely_different(self) -> None:
        metric = FuzzyMatchMetric()
        score = metric.compute("xyz", "abc")
        assert score < 0.5

    def test_empty_strings(self) -> None:
        metric = FuzzyMatchMetric()
        assert metric.compute("", "") == 1.0


class TestRelevanceMetric:
    """Tests for RelevanceMetric."""

    def test_full_overlap(self) -> None:
        metric = RelevanceMetric()
        score = metric.compute("the capital of France is Paris", "capital France Paris")
        assert score == 1.0

    def test_partial_overlap(self) -> None:
        metric = RelevanceMetric()
        score = metric.compute("the capital is Paris", "capital France Paris")
        assert 0.0 < score < 1.0

    def test_no_overlap(self) -> None:
        metric = RelevanceMetric()
        score = metric.compute("hello world", "capital France Paris")
        assert score == 0.0

    def test_empty_reference(self) -> None:
        metric = RelevanceMetric()
        score = metric.compute("hello", "")
        assert score == 0.0

    def test_both_empty(self) -> None:
        metric = RelevanceMetric()
        score = metric.compute("", "")
        assert score == 1.0


class TestLatencyMetric:
    """Tests for LatencyMetric."""

    def test_initial_state(self) -> None:
        metric = LatencyMetric()
        assert metric.elapsed_seconds == 0.0

    def test_timing(self) -> None:
        metric = LatencyMetric()
        metric.start()
        # Do a tiny bit of work
        _ = sum(range(1000))
        metric.stop()
        assert metric.elapsed_seconds > 0.0

    def test_compute_returns_elapsed(self) -> None:
        metric = LatencyMetric()
        metric.elapsed_seconds = 1.5
        assert metric.compute("any", "thing") == 1.5


class TestCostMetric:
    """Tests for CostMetric."""

    def test_default_model(self) -> None:
        metric = CostMetric()
        assert metric.model == "gpt-4o-mini"

    def test_cost_computation(self) -> None:
        metric = CostMetric(model="gpt-4o-mini")
        cost = metric.compute("This is the output", "This is the input")
        assert cost > 0.0

    def test_different_model_pricing(self) -> None:
        metric_mini = CostMetric(model="gpt-4o-mini")
        metric_4o = CostMetric(model="gpt-4o")
        cost_mini = metric_mini.compute("output text here", "input text here")
        cost_4o = metric_4o.compute("output text here", "input text here")
        assert cost_4o > cost_mini

    def test_unknown_model_falls_back(self) -> None:
        metric = CostMetric(model="unknown-model")
        cost = metric.compute("output", "input")
        assert cost > 0.0
