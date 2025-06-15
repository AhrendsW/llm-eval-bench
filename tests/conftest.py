"""Shared fixtures for tests."""

import pytest

from src.config import Settings


@pytest.fixture
def settings() -> Settings:
    """Provide test settings with dummy API key."""
    return Settings(OPENAI_API_KEY="test-key-not-real", JUDGE_MODEL="gpt-4o-mini")


@pytest.fixture
def sample_dataset() -> list[dict]:
    """Provide a sample dataset for testing."""
    return [
        {"prompt": "What is 2 + 2?", "expected_answer": "4"},
        {"prompt": "What is the capital of France?", "expected_answer": "Paris"},
        {"prompt": "Who wrote Hamlet?", "expected_answer": "William Shakespeare"},
    ]
