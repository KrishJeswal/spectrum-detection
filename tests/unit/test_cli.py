from pathlib import Path

from typer.testing import CliRunner

from spectrum.cli import app

runner = CliRunner()
DEFAULT = Path(__file__).parents[2] / "configs" / "default.yaml"


def test_help_lists_all_command_groups():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for group in ("data", "features", "eval", "report", "demo"):
        assert group in result.output


def test_invalid_config_fails_before_any_command(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("paths: {}\n")
    for args in (["data"], ["data", "--help"]):
        result = runner.invoke(app, ["--config", str(bad), *args])
        assert result.exit_code == 2
        assert "missing keys" in result.output


def test_root_help_does_not_load_config(tmp_path):
    result = runner.invoke(app, ["--config", str(tmp_path / "nope.yaml"), "--help"])
    assert result.exit_code == 0


def test_missing_config_file_fails(tmp_path):
    result = runner.invoke(app, ["--config", str(tmp_path / "nope.yaml"), "data"])
    assert result.exit_code != 0
    assert "nope.yaml" in result.output


def test_valid_config_reaches_group():
    result = runner.invoke(app, ["--config", str(DEFAULT), "data"])
    assert result.exit_code == 0
