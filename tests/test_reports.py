"""Tests for report generation modules."""

import json

from src.reports.json_report import generate_json_report
from src.reports.markdown_report import generate_markdown_report
from src.runner import EvalResult


def _make_sample_results() -> list[EvalResult]:
    """Create sample EvalResults for testing."""
    return [
        EvalResult(
            prompt="What is 2+2?",
            expected="4",
            prediction="4",
            metrics_scores={"exact_match": 1.0, "fuzzy_match": 1.0},
        ),
        EvalResult(
            prompt="Capital of France?",
            expected="Paris",
            prediction="paris",
            metrics_scores={"exact_match": 1.0, "fuzzy_match": 0.9},
        ),
    ]


class TestJsonReport:
    """Tests for JSON report generation."""

    def test_generate_json_report_with_sample_results(self) -> None:
        """Test that generate_json_report produces valid output."""
        results = _make_sample_results()
        report = generate_json_report(results)
        assert isinstance(report, str)
        assert len(report) > 0

    def test_json_report_is_valid_json(self) -> None:
        """Test that the JSON report is parseable as valid JSON."""
        results = _make_sample_results()
        report = generate_json_report(results)
        data = json.loads(report)
        assert "summary" in data
        assert "results" in data

    def test_json_report_summary_has_correct_total(self) -> None:
        """Test that JSON report summary shows correct total."""
        results = _make_sample_results()
        report = generate_json_report(results)
        data = json.loads(report)
        assert data["summary"]["total_evaluations"] == 2

    def test_json_report_average_metrics(self) -> None:
        """Test that JSON report computes average metrics correctly."""
        results = _make_sample_results()
        report = generate_json_report(results)
        data = json.loads(report)
        averages = data["summary"]["average_metrics"]
        assert averages["exact_match"] == 1.0
        assert averages["fuzzy_match"] == 0.95

    def test_json_report_with_empty_results(self) -> None:
        """Test JSON report generation with an empty results list."""
        report = generate_json_report([])
        data = json.loads(report)
        assert data["summary"]["total_evaluations"] == 0
        assert data["summary"]["average_metrics"] == {}
        assert data["results"] == []

    def test_json_report_contains_all_results(self) -> None:
        """Test that JSON report includes all individual results."""
        results = _make_sample_results()
        report = generate_json_report(results)
        data = json.loads(report)
        assert len(data["results"]) == 2
        assert data["results"][0]["prompt"] == "What is 2+2?"
        assert data["results"][1]["prompt"] == "Capital of France?"


class TestMarkdownReport:
    """Tests for Markdown report generation."""

    def test_generate_markdown_report_with_sample_results(self) -> None:
        """Test that generate_markdown_report produces valid output."""
        results = _make_sample_results()
        report = generate_markdown_report(results)
        assert isinstance(report, str)
        assert "# Evaluation Report" in report

    def test_markdown_report_contains_summary_table(self) -> None:
        """Test that Markdown report contains a summary table."""
        results = _make_sample_results()
        report = generate_markdown_report(results)
        assert "## Summary" in report
        assert "| Metric | Average Score |" in report
        assert "exact_match" in report

    def test_markdown_report_contains_detailed_results(self) -> None:
        """Test that Markdown report includes detailed results."""
        results = _make_sample_results()
        report = generate_markdown_report(results)
        assert "## Detailed Results" in report
        assert "What is 2+2?" in report
        assert "Capital of France?" in report

    def test_markdown_report_with_empty_results(self) -> None:
        """Test Markdown report generation with empty results."""
        report = generate_markdown_report([])
        assert "# Evaluation Report" in report
        assert "**Total evaluations:** 0" in report

    def test_markdown_report_total_evaluations(self) -> None:
        """Test that Markdown report shows correct total evaluations count."""
        results = _make_sample_results()
        report = generate_markdown_report(results)
        assert "**Total evaluations:** 2" in report
