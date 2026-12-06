from pathlib import Path

import typer
from typer.testing import CliRunner

from spectrum.cli import app

runner = CliRunner()
DEFAULT = Path(__file__).parents[2] / "configs" / "default.yaml"


def test_command_groups_are_exactly_the_five_stages():
    names = set(typer.main.get_command(app).commands)  # type: ignore[attr-defined]
    assert names == {"data", "features", "eval", "report", "demo"}


def test_oserror_without_strerror_still_explains(tmp_path, monkeypatch):
    def boom(_path):
        raise OSError("disk on fire")

    monkeypatch.setattr("spectrum.cli.load_config", boom)
    result = runner.invoke(app, ["--config", str(tmp_path / "x.yaml"), "data"])
    assert result.exit_code == 2
    assert "disk on fire" in result.output
    assert "None" not in result.output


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
    assert result.exit_code == 2
    assert "nope.yaml" in result.output


def test_valid_config_reaches_group():
    result = runner.invoke(app, ["--config", str(DEFAULT), "data"])
    assert result.exit_code == 0


def test_malformed_yaml_exits_cleanly(tmp_path):
    bad = tmp_path / "broken.yaml"
    bad.write_text("paths: [unclosed\n")
    result = runner.invoke(app, ["--config", str(bad), "data"])
    assert result.exit_code == 2
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "YAML" in result.output


def test_directory_as_config_exits_cleanly(tmp_path):
    result = runner.invoke(app, ["--config", str(tmp_path), "data"])
    assert result.exit_code == 2
    assert isinstance(result.exception, SystemExit)
    assert str(tmp_path) in result.output


def test_non_utf8_config_exits_cleanly(tmp_path):
    bad = tmp_path / "bin.yaml"
    bad.write_bytes(b"\xff\xfe\x00")
    result = runner.invoke(app, ["--config", str(bad), "data"])
    assert result.exit_code == 2
    assert isinstance(result.exception, SystemExit)
