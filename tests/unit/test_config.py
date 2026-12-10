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


@pytest.mark.parametrize("resolutions", [[32, 100], [96], [255]])
def test_resolution_must_divide_source_size(tmp_path, resolutions):
    d = _default_dict()
    d["data"]["resolutions"] = resolutions
    with pytest.raises(ConfigError, match=r"data\.resolutions.*divide.*256"):
        load_config(_write(tmp_path, d))


def test_resolution_equal_to_source_size_allowed(tmp_path):
    d = _default_dict()
    d["data"]["resolutions"] = [1, 256]
    assert load_config(_write(tmp_path, d)).data.resolutions == (1, 256)


def _with_data_block(tmp_path: Path, data_lines: list[str]) -> Path:
    text = DEFAULT.read_text(encoding="utf-8")
    head, rest = text.split("data:\n", 1)
    tail = rest[rest.index("\neval:") :]
    path = tmp_path / "cfg.yaml"
    path.write_text(head + "data:\n" + "\n".join(data_lines) + tail, encoding="utf-8")
    return path


DATA_LINES = [
    "  seed: 0",
    "  source_size: 256",
    "  n_train: 20000",
    "  n_val: 5000",
    "  n_test: 10000",
    "  n_xtest: 10000",
    "  phash_max_distance: 4",
    "  resolutions: [32, 64, 128]",
    "  jpeg_qualities: [none, 90, 75, 50]",
]


@pytest.mark.parametrize(
    ("key_lines", "kind"),
    [(["  ? [a, b]", "  : 1"], "sequence"), (["  ? {a: 1}", "  : 1"], "mapping")],
    ids=["list-key", "map-key"],
)
def test_unhashable_key_is_a_config_error(tmp_path, key_lines, kind):
    path = _with_data_block(tmp_path, [*DATA_LINES, *key_lines])
    with pytest.raises(ConfigError, match=rf"unhashable key \(a YAML {kind}\) at line \d+"):
        load_config(path)


def test_merge_key_supplies_values(tmp_path):
    lines = ["  <<: {seed: 7, source_size: 256}", *DATA_LINES[2:]]
    cfg = load_config(_with_data_block(tmp_path, lines))
    assert cfg.data.seed == 7


def test_explicit_key_overrides_merged_key(tmp_path):
    lines = ["  <<: {seed: 7, n_train: 2}", *DATA_LINES]
    cfg = load_config(_with_data_block(tmp_path, lines))
    assert cfg.data.seed == 0
    assert cfg.data.n_train == 20000


def test_explicit_duplicate_still_rejected_alongside_merge(tmp_path):
    lines = ["  <<: {n_val: 1}", *DATA_LINES, "  seed: 3"]
    with pytest.raises(ConfigError, match="duplicate key 'seed'"):
        load_config(_with_data_block(tmp_path, lines))


@pytest.mark.parametrize(
    ("resolution", "quality"), [(0, None), (-32, 75), (64, 0), (64, 101), (64.0, 75), (64, True)]
)
def test_condition_rejects_impossible_values(resolution, quality):
    from spectrum.config import Condition

    with pytest.raises(ValueError, match=r"resolution|JPEG quality"):
        Condition(resolution, quality)


def test_condition_accepts_the_grid_edges():
    from spectrum.config import Condition

    assert Condition(1, 1).id == "r1_q1"
    assert Condition(256, 100).id == "r256_q100"
    assert Condition(32, None).id == "r32_qnone"
