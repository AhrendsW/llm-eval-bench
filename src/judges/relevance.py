"""Relevance judge using an Agno agent."""

from agno.agent import Agent
from agno.models.openai import OpenAIChat
from pydantic import BaseModel, Field

from src.config import Settings


class RelevanceVerdict(BaseModel):
    """Verdict from the relevance judge."""

    score: float = Field(..., ge=0.0, le=1.0, description="Relevance score from 0 to 1")
    reasoning: str = Field(..., description="Explanation for the relevance score")
    is_relevant: bool = Field(..., description="Whether the answer is considered relevant")


def create_relevance_judge(settings: Settings) -> Agent:
    """Create an Agno Agent configured to judge relevance of LLM outputs.

    Args:
        settings: Application settings containing model configuration.

    Returns:
        An Agno Agent ready to evaluate relevance.
    """
    return Agent(
        name="relevance-judge",
        model=OpenAIChat(id=settings.JUDGE_MODEL),
        instructions=[
            "You are an expert judge evaluating the relevance of AI-generated answers.",
            "Determine whether the answer directly addresses the question asked.",
            "Provide a JSON response with: score (0-1), reasoning (str), is_relevant (bool).",
            "Score 1.0 means highly relevant, 0.0 means completely off-topic.",
            "Consider whether the answer stays on topic and addresses the core question.",
        ],
    )
