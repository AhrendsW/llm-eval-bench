"""Dataset loading utilities for YAML-based evaluation datasets."""

from pathlib import Path

import yaml


def load_dataset(path: str) -> list[dict]:
    """Load an evaluation dataset from a YAML file.

    Each item in the dataset should have 'prompt' and 'expected_answer' keys.

    Args:
        path: Path to the YAML file.

    Returns:
        A list of dictionaries, each containing prompt and expected_answer.

    Raises:
        FileNotFoundError: If the YAML file does not exist.
        ValueError: If the YAML file has invalid structure.
    """
    file_path = Path(path)

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    with open(file_path) as f:
        data = yaml.safe_load(f)

    if not isinstance(data, list):
        raise ValueError(f"Expected a list of items in {path}, got {type(data).__name__}")

    for i, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"Item {i} in {path} is not a dictionary")
        if "prompt" not in item:
            raise ValueError(f"Item {i} in {path} missing 'prompt' key")
        if "expected_answer" not in item:
            raise ValueError(f"Item {i} in {path} missing 'expected_answer' key")

    return data
