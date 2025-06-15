"""Tests for the dataset loading module."""

from pathlib import Path

import pytest

from src.datasets import load_dataset


class TestLoadDataset:
    """Tests for the load_dataset function."""

    def test_load_dataset_with_valid_yaml(self, tmp_path: Path) -> None:
        """Test loading a valid YAML dataset file."""
        yaml_content = (
            '- prompt: "What is 2+2?"\n'
            '  expected_answer: "4"\n'
            '- prompt: "Capital of France?"\n'
            '  expected_answer: "Paris"\n'
        )
        yaml_file = tmp_path / "test_dataset.yml"
        yaml_file.write_text(yaml_content)

        data = load_dataset(str(yaml_file))
        assert len(data) == 2
        assert data[0]["prompt"] == "What is 2+2?"
        assert data[0]["expected_answer"] == "4"

    def test_load_dataset_missing_file_raises_error(self) -> None:
        """Test that loading a non-existent file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="Dataset file not found"):
            load_dataset("/nonexistent/path/data.yml")

    def test_load_dataset_returns_list_of_dicts(self, tmp_path: Path) -> None:
        """Test that load_dataset returns a list of dictionaries with expected keys."""
        yaml_content = '- prompt: "Test question"\n  expected_answer: "Test answer"\n'
        yaml_file = tmp_path / "test.yml"
        yaml_file.write_text(yaml_content)

        data = load_dataset(str(yaml_file))
        assert isinstance(data, list)
        for item in data:
            assert isinstance(item, dict)
            assert "prompt" in item
            assert "expected_answer" in item

    def test_load_actual_general_qa_benchmark(self) -> None:
        """Test loading the actual benchmarks/general_qa.yml file."""
        benchmark_path = str(Path(__file__).parent.parent / "benchmarks" / "general_qa.yml")
        data = load_dataset(benchmark_path)
        assert len(data) > 0
        for item in data:
            assert "prompt" in item
            assert "expected_answer" in item

    def test_load_dataset_invalid_structure_not_list(self, tmp_path: Path) -> None:
        """Test that a YAML file with non-list root raises ValueError."""
        yaml_file = tmp_path / "bad.yml"
        yaml_file.write_text('key: "value"\n')

        with pytest.raises(ValueError, match="Expected a list"):
            load_dataset(str(yaml_file))

    def test_load_dataset_missing_prompt_key(self, tmp_path: Path) -> None:
        """Test that missing 'prompt' key raises ValueError."""
        yaml_content = '- expected_answer: "4"\n'
        yaml_file = tmp_path / "no_prompt.yml"
        yaml_file.write_text(yaml_content)

        with pytest.raises(ValueError, match="missing 'prompt'"):
            load_dataset(str(yaml_file))

    def test_load_dataset_missing_expected_answer_key(self, tmp_path: Path) -> None:
        """Test that missing 'expected_answer' key raises ValueError."""
        yaml_content = '- prompt: "What is 2+2?"\n'
        yaml_file = tmp_path / "no_answer.yml"
        yaml_file.write_text(yaml_content)

        with pytest.raises(ValueError, match="missing 'expected_answer'"):
            load_dataset(str(yaml_file))
