"""Application settings using pydantic-settings."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Configuration for the LLM Eval Bench framework."""

    OPENAI_API_KEY: str = ""
    JUDGE_MODEL: str = "gpt-4o-mini"
    DEFAULT_TIMEOUT: int = 30

    model_config = {"env_prefix": "", "env_file": ".env", "extra": "ignore"}
