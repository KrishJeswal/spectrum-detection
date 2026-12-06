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


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("data", "resolutions", [32, 32]),
        ("data", "jpeg_qualities", ["none", 75, 75]),
        ("data", "jpeg_qualities", ["none", "none"]),
        ("eval", "seeds", [0, 0]),
        ("eval", "lr_C", [0.1, 0.1]),
        ("eval", "mlp_hidden", [128, 128]),
        ("eval", "mlp_alpha", [0.01, 0.01]),
    ],
)
def test_duplicates_rejected(tmp_path, section, key, value):
    data = _default_dict()
    data[section][key] = value
    with pytest.raises(ConfigError, match=key):
        load_config(_write(tmp_path, data))


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("data", "seed", -1),
        ("data", "source_size", 0),
        ("data", "n_train", 0),
        ("data", "n_val", -5),
        ("data", "n_test", 0),
        ("data", "n_xtest", 0),
        ("data", "phash_max_distance", -1),
        ("data", "phash_max_distance", 65),
        ("eval", "seeds", [0, -1]),
        ("eval", "lr_C", [0.0]),
        ("eval", "lr_C", [-1.0]),
        ("eval", "lr_C", [float("nan")]),
        ("eval", "lr_C", [float("inf")]),
        ("eval", "mlp_hidden", [0]),
        ("eval", "mlp_alpha", [-0.1]),
        ("eval", "mlp_alpha", [float("nan")]),
        ("eval", "n_bootstrap", 0),
        ("eval", "ci_level", 0),
        ("eval", "ci_level", 1),
        ("eval", "ci_level", 95),
    ],
)
def test_out_of_range_rejected(tmp_path, section, key, value):
    data = _default_dict()
    data[section][key] = value
    with pytest.raises(ConfigError, match=key):
        load_config(_write(tmp_path, data))


def test_zero_mlp_alpha_allowed(tmp_path):
    data = _default_dict()
    data["eval"]["mlp_alpha"] = [0, 0.01]
    assert load_config(_write(tmp_path, data)).eval.mlp_alpha == (0.0, 0.01)


def test_non_string_key_rejected(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text(DEFAULT.read_text().replace("  seed: 0", "  seed: 0\n  1: x"))
    with pytest.raises(ConfigError, match="non-string key"):
        load_config(path)


def test_non_utf8_file_rejected(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_bytes(b"paths:\n  raw: \xff\xfe\n")
    with pytest.raises(ConfigError, match="UTF-8"):
        load_config(path)


def test_non_ascii_path_loads_as_utf8(tmp_path):
    path = tmp_path / "cfg.yaml"
    text = DEFAULT.read_text(encoding="utf-8").replace("raw: data/raw", "raw: data/rāw")
    path.write_bytes(text.encode("utf-8"))
    assert load_config(path).paths.raw == Path("data/rāw")


def test_duplicate_yaml_key_rejected(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text(DEFAULT.read_text().replace("  seed: 0", "  seed: 0\n  seed: 7"))
    with pytest.raises(ConfigError, match="duplicate key 'seed'"):
        load_config(path)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [("data", "seed", 2**32), ("eval", "seeds", [0, 2**32])],
)
def test_seed_above_uint32_rejected(tmp_path, section, key, value):
    data = _default_dict()
    data[section][key] = value
    with pytest.raises(ConfigError, match=key):
        load_config(_write(tmp_path, data))


def test_max_uint32_seed_allowed(tmp_path):
    data = _default_dict()
    data["data"]["seed"] = 2**32 - 1
    assert load_config(_write(tmp_path, data)).data.seed == 2**32 - 1
