"""Tests for the evaluation runner."""

from src.config import Settings
from src.metrics.accuracy import ExactMatchMetric, FuzzyMatchMetric
from src.metrics.relevance import RelevanceMetric
from src.runner import EvalResult, EvalRunner


class TestEvalResult:
    """Tests for EvalResult dataclass."""

    def test_create_eval_result(self) -> None:
        result = EvalResult(
            prompt="What is 2+2?",
            expected="4",
            prediction="4",
        )
        assert result.prompt == "What is 2+2?"
        assert result.expected == "4"
        assert result.prediction == "4"
        assert result.metrics_scores == {}
        assert result.judge_verdicts == {}

    def test_create_eval_result_with_scores(self) -> None:
        result = EvalResult(
            prompt="What is 2+2?",
            expected="4",
            prediction="4",
            metrics_scores={"exact_match": 1.0, "fuzzy_match": 1.0},
        )
        assert result.metrics_scores["exact_match"] == 1.0
        assert result.metrics_scores["fuzzy_match"] == 1.0

    def test_create_eval_result_with_verdicts(self) -> None:
        result = EvalResult(
            prompt="What is 2+2?",
            expected="4",
            prediction="4",
            judge_verdicts={"correctness": {"score": 1.0, "is_correct": True}},
        )
        assert result.judge_verdicts["correctness"]["score"] == 1.0


class TestEvalRunner:
    """Tests for EvalRunner class."""

    def test_runner_initialization(self, settings: Settings) -> None:
        runner = EvalRunner(settings=settings)
        assert runner.settings == settings
        assert runner.metrics == {}
        assert runner.judges == {}

    def test_runner_initialization_with_metrics(self, settings: Settings) -> None:
        metrics = {
            "exact_match": ExactMatchMetric(),
            "fuzzy_match": FuzzyMatchMetric(),
        }
        runner = EvalRunner(settings=settings, metrics=metrics)
        assert len(runner.metrics) == 2
        assert "exact_match" in runner.metrics

    def test_run_single(self, settings: Settings) -> None:
        metrics = {"exact_match": ExactMatchMetric()}
        runner = EvalRunner(settings=settings, metrics=metrics)
        result = runner.run_single("What is 2+2?", "4", model="test")
        assert isinstance(result, EvalResult)
        assert result.metrics_scores["exact_match"] == 1.0

    def test_run_dataset(self, settings: Settings, sample_dataset: list[dict]) -> None:
        metrics = {"exact_match": ExactMatchMetric()}
        runner = EvalRunner(settings=settings, metrics=metrics)
        results = runner.run_dataset(sample_dataset, model="test")
        assert len(results) == 3
        assert all(isinstance(r, EvalResult) for r in results)

    def test_run_single_returns_all_fields(self, settings: Settings) -> None:
        """Test that run_single returns EvalResult with all expected fields."""
        metrics = {
            "exact_match": ExactMatchMetric(),
            "fuzzy_match": FuzzyMatchMetric(),
            "relevance": RelevanceMetric(),
        }
        runner = EvalRunner(settings=settings, metrics=metrics)
        result = runner.run_single("What is 2+2?", "4", model="test-model")

        assert result.prompt == "What is 2+2?"
        assert result.expected == "4"
        assert result.prediction == "4"
        assert "exact_match" in result.metrics_scores
        assert "fuzzy_match" in result.metrics_scores
        assert "relevance" in result.metrics_scores

    def test_run_dataset_with_multiple_metrics(
        self, settings: Settings, sample_dataset: list[dict]
    ) -> None:
        """Test run_dataset with multiple metric types."""
        metrics = {
            "exact_match": ExactMatchMetric(),
            "fuzzy_match": FuzzyMatchMetric(),
            "relevance": RelevanceMetric(),
        }
        runner = EvalRunner(settings=settings, metrics=metrics)
        results = runner.run_dataset(sample_dataset, model="test")

        assert len(results) == 3
        for result in results:
            assert len(result.metrics_scores) == 3
            assert result.metrics_scores["exact_match"] == 1.0  # prediction == expected
            assert result.metrics_scores["fuzzy_match"] == 1.0

    def test_runner_with_empty_dataset(self, settings: Settings) -> None:
        """Test running with an empty dataset returns empty list."""
        metrics = {"exact_match": ExactMatchMetric()}
        runner = EvalRunner(settings=settings, metrics=metrics)
        results = runner.run_dataset([], model="test")
        assert results == []

    def test_runner_with_no_metrics(self, settings: Settings, sample_dataset: list[dict]) -> None:
        """Test running with no metrics still produces results."""
        runner = EvalRunner(settings=settings, metrics={})
        results = runner.run_dataset(sample_dataset, model="test")
        assert len(results) == 3
        for result in results:
            assert result.metrics_scores == {}
