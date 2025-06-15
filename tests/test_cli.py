"""Tests for the CLI interface."""

from typer.testing import CliRunner

from src.cli import app

runner = CliRunner()


def test_help_shows_commands() -> None:
    """Test that --help shows all available commands."""
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "run" in result.output
    assert "compare" in result.output
    assert "report" in result.output


def test_run_help_shows_options() -> None:
    """Test that run --help shows expected options."""
    result = runner.invoke(app, ["run", "--help"])
    assert result.exit_code == 0
    assert "DATASET_PATH" in result.output
    assert "--model" in result.output
    assert "--output" in result.output
    assert "--format" in result.output


def test_compare_help_shows_options() -> None:
    """Test that compare --help shows expected options."""
    result = runner.invoke(app, ["compare", "--help"])
    assert result.exit_code == 0
    assert "FILE_A" in result.output
    assert "FILE_B" in result.output


def test_report_help_shows_options() -> None:
    """Test that report --help shows expected options."""
    result = runner.invoke(app, ["report", "--help"])
    assert result.exit_code == 0
    assert "INPUT_FILE" in result.output
    assert "--format" in result.output
    assert "--output" in result.output
