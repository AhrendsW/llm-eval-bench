"""Correctness judge using an Agno agent."""

from agno.agent import Agent
from agno.models.openai import OpenAIChat
from pydantic import BaseModel, Field

from src.config import Settings


class JudgeVerdict(BaseModel):
    """Verdict from the correctness judge."""

    score: float = Field(..., ge=0.0, le=1.0, description="Correctness score from 0 to 1")
    reasoning: str = Field(..., description="Explanation for the score")
    is_correct: bool = Field(..., description="Whether the answer is considered correct")


def create_correctness_judge(settings: Settings) -> Agent:
    """Create an Agno Agent configured to judge correctness of LLM outputs.

    Args:
        settings: Application settings containing model configuration.

    Returns:
        An Agno Agent ready to evaluate correctness.
    """
    return Agent(
        name="correctness-judge",
        model=OpenAIChat(id=settings.JUDGE_MODEL),
        instructions=[
            "You are an expert judge evaluating the correctness of AI-generated answers.",
            "Compare the given answer against the expected reference answer.",
            "Provide a JSON response with: score (0.0-1.0), reasoning (string), is_correct (bool).",
            "Be strict but fair. Partial credit is acceptable for partially correct answers.",
            "Score 1.0 means perfectly correct, 0.0 means completely wrong.",
        ],
    )
