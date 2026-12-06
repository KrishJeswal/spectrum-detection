from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Condition:
    resolution: int
    jpeg_quality: int | None

    @property
    def id(self) -> str:
        q = "none" if self.jpeg_quality is None else str(self.jpeg_quality)
        return f"r{self.resolution}_q{q}"


@dataclass(frozen=True)
class PathsConfig:
    raw: Path
    processed: Path
    features: Path
    results: Path


@dataclass(frozen=True)
class DataConfig:
    seed: int
    source_size: int
    n_train: int
    n_val: int
    n_test: int
    n_xtest: int
    phash_max_distance: int
    resolutions: tuple[int, ...]
    jpeg_qualities: tuple[int | None, ...]


@dataclass(frozen=True)
class EvalConfig:
    seeds: tuple[int, ...]
    lr_C: tuple[float, ...]
    mlp_hidden: tuple[int, ...]
    mlp_alpha: tuple[float, ...]
    n_bootstrap: int
    ci_level: float


@dataclass(frozen=True)
class Config:
    paths: PathsConfig
    data: DataConfig
    eval: EvalConfig

    @property
    def conditions(self) -> tuple[Condition, ...]:
        return tuple(
            Condition(r, q) for r in self.data.resolutions for q in self.data.jpeg_qualities
        )


def _check_keys(section: str, raw: Any, cls: type) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ConfigError(f"{section}: expected a mapping, got {type(raw).__name__}")
    expected = {f.name for f in fields(cls)}
    unknown = sorted(set(raw) - expected)
    missing = sorted(expected - set(raw))
    if unknown:
        raise ConfigError(f"{section}: unknown keys {unknown}")
    if missing:
        raise ConfigError(f"{section}: missing keys {missing}")
    return raw


def _int(where: str, v: Any) -> int:
    # bool is a subclass of int; YAML `yes`/`true` must not pass as a number
    if isinstance(v, bool) or not isinstance(v, int):
        raise ConfigError(f"{where}: expected int, got {v!r}")
    return v


def _float(where: str, v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, int | float):
        raise ConfigError(f"{where}: expected number, got {v!r}")
    return float(v)


def _list(where: str, v: Any) -> list[Any]:
    if not isinstance(v, list) or not v:
        raise ConfigError(f"{where}: expected a non-empty list, got {v!r}")
    return v


def _quality(where: str, v: Any) -> int | None:
    if v == "none":
        return None
    if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 100:
        raise ConfigError(f"{where}: expected 'none' or an int in 1..100, got {v!r}")
    return v


def _paths(raw: Any) -> PathsConfig:
    d = _check_keys("paths", raw, PathsConfig)
    for k, v in d.items():
        if not isinstance(v, str):
            raise ConfigError(f"paths.{k}: expected a string path, got {v!r}")
    return PathsConfig(**{k: Path(v) for k, v in d.items()})


def _data(raw: Any) -> DataConfig:
    d = _check_keys("data", raw, DataConfig)
    source_size = _int("data.source_size", d["source_size"])
    resolutions = tuple(
        _int("data.resolutions", r) for r in _list("data.resolutions", d["resolutions"])
    )
    for r in resolutions:
        if not 0 < r <= source_size:
            raise ConfigError(f"data.resolutions: {r} must be in 1..source_size ({source_size})")
    qualities = tuple(
        _quality("data.jpeg_qualities", q)
        for q in _list("data.jpeg_qualities", d["jpeg_qualities"])
    )
    return DataConfig(
        seed=_int("data.seed", d["seed"]),
        source_size=source_size,
        n_train=_int("data.n_train", d["n_train"]),
        n_val=_int("data.n_val", d["n_val"]),
        n_test=_int("data.n_test", d["n_test"]),
        n_xtest=_int("data.n_xtest", d["n_xtest"]),
        phash_max_distance=_int("data.phash_max_distance", d["phash_max_distance"]),
        resolutions=resolutions,
        jpeg_qualities=qualities,
    )


def _eval(raw: Any) -> EvalConfig:
    d = _check_keys("eval", raw, EvalConfig)
    return EvalConfig(
        seeds=tuple(_int("eval.seeds", s) for s in _list("eval.seeds", d["seeds"])),
        lr_C=tuple(_float("eval.lr_C", c) for c in _list("eval.lr_C", d["lr_C"])),
        mlp_hidden=tuple(
            _int("eval.mlp_hidden", h) for h in _list("eval.mlp_hidden", d["mlp_hidden"])
        ),
        mlp_alpha=tuple(
            _float("eval.mlp_alpha", a) for a in _list("eval.mlp_alpha", d["mlp_alpha"])
        ),
        n_bootstrap=_int("eval.n_bootstrap", d["n_bootstrap"]),
        ci_level=_float("eval.ci_level", d["ci_level"]),
    )


def load_config(path: str | Path) -> Config:
    try:
        raw = yaml.safe_load(Path(path).read_text())
    except yaml.YAMLError as e:
        raise ConfigError(f"invalid YAML: {e}") from e
    d = _check_keys("config", raw, Config)
    return Config(paths=_paths(d["paths"]), data=_data(d["data"]), eval=_eval(d["eval"]))
