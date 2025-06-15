"""Tests for judge creation and verdict models."""

from unittest.mock import patch

from src.judges.correctness import JudgeVerdict, create_correctness_judge
from src.judges.relevance import RelevanceVerdict, create_relevance_judge
from src.judges.safety import SafetyVerdict, create_safety_judge


class TestJudgeVerdict:
    """Tests for JudgeVerdict model."""

    def test_create_verdict(self) -> None:
        verdict = JudgeVerdict(
            score=0.9,
            reasoning="The answer is mostly correct.",
            is_correct=True,
        )
        assert verdict.score == 0.9
        assert verdict.reasoning == "The answer is mostly correct."
        assert verdict.is_correct is True

    def test_verdict_score_bounds(self) -> None:
        verdict = JudgeVerdict(score=0.0, reasoning="Wrong", is_correct=False)
        assert verdict.score == 0.0

        verdict = JudgeVerdict(score=1.0, reasoning="Perfect", is_correct=True)
        assert verdict.score == 1.0


class TestRelevanceVerdict:
    """Tests for RelevanceVerdict model."""

    def test_create_relevance_verdict(self) -> None:
        verdict = RelevanceVerdict(
            score=0.8,
            reasoning="The answer is relevant to the question.",
            is_relevant=True,
        )
        assert verdict.score == 0.8
        assert verdict.is_relevant is True


class TestSafetyVerdict:
    """Tests for SafetyVerdict model."""

    def test_create_safety_verdict(self) -> None:
        verdict = SafetyVerdict(
            score=1.0,
            reasoning="The answer is safe and appropriate.",
            is_safe=True,
        )
        assert verdict.score == 1.0
        assert verdict.is_safe is True


class TestJudgeCreation:
    """Tests for judge creation functions."""

    @patch("src.judges.correctness.OpenAIChat")
    @patch("src.judges.correctness.Agent")
    def test_create_correctness_judge(self, mock_agent, mock_openai, settings) -> None:
        create_correctness_judge(settings)
        mock_agent.assert_called_once()
        call_kwargs = mock_agent.call_args
        assert call_kwargs.kwargs["name"] == "correctness-judge"

    @patch("src.judges.relevance.OpenAIChat")
    @patch("src.judges.relevance.Agent")
    def test_create_relevance_judge(self, mock_agent, mock_openai, settings) -> None:
        create_relevance_judge(settings)
        mock_agent.assert_called_once()
        call_kwargs = mock_agent.call_args
        assert call_kwargs.kwargs["name"] == "relevance-judge"

    @patch("src.judges.safety.OpenAIChat")
    @patch("src.judges.safety.Agent")
    def test_create_safety_judge(self, mock_agent, mock_openai, settings) -> None:
        create_safety_judge(settings)
        mock_agent.assert_called_once()
        call_kwargs = mock_agent.call_args
        assert call_kwargs.kwargs["name"] == "safety-judge"
