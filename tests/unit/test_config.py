import dataclasses
from pathlib import Path

import pytest
import yaml

from spectrum.config import Condition, ConfigError, load_config

DEFAULT = Path(__file__).parents[2] / "configs" / "default.yaml"


def _write(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def _default_dict() -> dict:
    return yaml.safe_load(DEFAULT.read_text())


def test_default_config_loads_with_twelve_conditions():
    cfg = load_config(DEFAULT)
    ids = [c.id for c in cfg.conditions]
    assert len(ids) == 12
    assert len(set(ids)) == 12
    assert "r128_qnone" in ids
    assert "r32_q50" in ids


def test_condition_ids_and_none_quality():
    assert Condition(64, 75).id == "r64_q75"
    assert Condition(128, None).id == "r128_qnone"


def test_paths_are_path_objects():
    cfg = load_config(DEFAULT)
    assert isinstance(cfg.paths.raw, Path)
    assert isinstance(cfg.paths.processed, Path)


def test_config_is_frozen():
    cfg = load_config(DEFAULT)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.data.seed = 1  # type: ignore[misc]


def test_unknown_top_level_key_rejected(tmp_path):
    data = _default_dict()
    data["extra"] = 1
    with pytest.raises(ConfigError, match="extra"):
        load_config(_write(tmp_path, data))


def test_unknown_nested_key_rejected(tmp_path):
    data = _default_dict()
    data["data"]["n_trian"] = 5
    with pytest.raises(ConfigError, match="n_trian"):
        load_config(_write(tmp_path, data))


def test_missing_key_rejected(tmp_path):
    data = _default_dict()
    del data["eval"]["seeds"]
    with pytest.raises(ConfigError, match="seeds"):
        load_config(_write(tmp_path, data))


@pytest.mark.parametrize("bad", [0, 101, "high", 75.5])
def test_invalid_jpeg_quality_rejected(tmp_path, bad):
    data = _default_dict()
    data["data"]["jpeg_qualities"] = ["none", bad]
    with pytest.raises(ConfigError, match="jpeg_qualities"):
        load_config(_write(tmp_path, data))


@pytest.mark.parametrize("bad", [0, -32, "64", 300])
def test_invalid_resolution_rejected(tmp_path, bad):
    data = _default_dict()
    data["data"]["resolutions"] = [32, bad]
    with pytest.raises(ConfigError, match="resolutions"):
        load_config(_write(tmp_path, data))


def test_wrong_scalar_type_rejected(tmp_path):
    data = _default_dict()
    data["data"]["seed"] = "zero"
    with pytest.raises(ConfigError, match="seed"):
        load_config(_write(tmp_path, data))


def test_empty_file_rejected(tmp_path):
    path = tmp_path / "empty.yaml"
    path.write_text("")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(path)


def test_bool_is_not_an_int(tmp_path):
    data = _default_dict()
    data["data"]["seed"] = True
    with pytest.raises(ConfigError, match="seed"):
        load_config(_write(tmp_path, data))


def test_malformed_yaml_rejected(tmp_path):
    path = tmp_path / "broken.yaml"
    path.write_text("paths: [unclosed\n")
    with pytest.raises(ConfigError, match="YAML"):
        load_config(path)
