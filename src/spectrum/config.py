from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    pass


_MAX_SEED = 2**32 - 1


class _StrictLoader(yaml.SafeLoader):
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen: set[Any] = set()
        for key_node, _ in node.value:
            # Merge keys (`<<`) are expanded by SafeLoader; only explicit keys count as
            # duplicates, so an explicit key may still override a merged one.
            if key_node.tag == "tag:yaml.org,2002:merge":
                continue
            key = self.construct_object(key_node, deep=deep)
            line = key_node.start_mark.line + 1
            try:
                hash(key)
            except TypeError:
                # A shallow-constructed list/dict key is still empty here, so name the node type.
                raise ConfigError(f"unhashable key (a YAML {key_node.id}) at line {line}") from None
            if key in seen:
                raise ConfigError(f"duplicate key {key!r} (line {line})")
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


@dataclass(frozen=True)
class Condition:
    resolution: int
    jpeg_quality: int | None

    def __post_init__(self) -> None:
        if isinstance(self.resolution, bool) or not isinstance(self.resolution, int):
            raise ValueError(f"resolution must be an int, got {self.resolution!r}")
        if self.resolution < 1:
            raise ValueError(f"resolution must be at least 1, got {self.resolution}")
        q = self.jpeg_quality
        if q is not None and (isinstance(q, bool) or not isinstance(q, int) or not 1 <= q <= 100):
            raise ValueError(f"JPEG quality must be 1..100 or none, got {q!r}")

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
    bad = [k for k in raw if not isinstance(k, str)]
    if bad:
        raise ConfigError(f"{section}: non-string key {bad[0]!r}")
    expected = {f.name for f in fields(cls)}
    unknown = sorted(set(raw) - expected)
    missing = sorted(expected - set(raw))
    if unknown:
        raise ConfigError(f"{section}: unknown keys {unknown}")
    if missing:
        raise ConfigError(f"{section}: missing keys {missing}")
    return raw


def _int(where: str, v: Any, *, ge: int | None = None, le: int | None = None) -> int:
    # bool is a subclass of int; YAML `yes`/`true` must not pass as a number
    if isinstance(v, bool) or not isinstance(v, int):
        raise ConfigError(f"{where}: expected int, got {v!r}")
    if (ge is not None and v < ge) or (le is not None and v > le):
        raise ConfigError(f"{where}: {v} out of range [{ge}, {le}]")
    return v


def _float(
    where: str,
    v: Any,
    *,
    gt: float | None = None,
    ge: float | None = None,
    lt: float | None = None,
) -> float:
    if isinstance(v, bool) or not isinstance(v, int | float):
        raise ConfigError(f"{where}: expected number, got {v!r}")
    f = float(v)
    if not math.isfinite(f):
        raise ConfigError(f"{where}: expected a finite number, got {v!r}")
    if (gt is not None and f <= gt) or (ge is not None and f < ge) or (lt is not None and f >= lt):
        raise ConfigError(f"{where}: {v} out of range (gt={gt}, ge={ge}, lt={lt})")
    return f


def _list(where: str, v: Any) -> list[Any]:
    if not isinstance(v, list) or not v:
        raise ConfigError(f"{where}: expected a non-empty list, got {v!r}")
    return v


def _unique[T](where: str, items: tuple[T, ...]) -> tuple[T, ...]:
    if len(set(items)) != len(items):
        raise ConfigError(f"{where}: duplicate values in {list(items)}")
    return items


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
    source_size = _int("data.source_size", d["source_size"], ge=1)
    w = "data.resolutions"
    resolutions = _unique(
        w, tuple(_int(w, r, ge=1, le=source_size) for r in _list(w, d["resolutions"]))
    )
    not_dividing = [r for r in resolutions if source_size % r]
    if not_dividing:
        # Otherwise BOX downsampling is no longer an exact block mean of the source pixels.
        raise ConfigError(f"{w}: {not_dividing} must divide data.source_size {source_size}")
    w = "data.jpeg_qualities"
    qualities = _unique(w, tuple(_quality(w, q) for q in _list(w, d["jpeg_qualities"])))
    return DataConfig(
        seed=_int("data.seed", d["seed"], ge=0, le=_MAX_SEED),
        source_size=source_size,
        n_train=_int("data.n_train", d["n_train"], ge=1),
        n_val=_int("data.n_val", d["n_val"], ge=1),
        n_test=_int("data.n_test", d["n_test"], ge=1),
        n_xtest=_int("data.n_xtest", d["n_xtest"], ge=1),
        # 64-bit pHash: Hamming distance is in 0..64
        phash_max_distance=_int("data.phash_max_distance", d["phash_max_distance"], ge=0, le=64),
        resolutions=resolutions,
        jpeg_qualities=qualities,
    )


def _eval(raw: Any) -> EvalConfig:
    d = _check_keys("eval", raw, EvalConfig)
    w = "eval.seeds"
    seeds = _unique(w, tuple(_int(w, s, ge=0, le=_MAX_SEED) for s in _list(w, d["seeds"])))
    w = "eval.lr_C"
    lr_c = _unique(w, tuple(_float(w, c, gt=0) for c in _list(w, d["lr_C"])))
    w = "eval.mlp_hidden"
    hidden = _unique(w, tuple(_int(w, h, ge=1) for h in _list(w, d["mlp_hidden"])))
    w = "eval.mlp_alpha"
    alpha = _unique(w, tuple(_float(w, a, ge=0) for a in _list(w, d["mlp_alpha"])))
    return EvalConfig(
        seeds=seeds,
        lr_C=lr_c,
        mlp_hidden=hidden,
        mlp_alpha=alpha,
        n_bootstrap=_int("eval.n_bootstrap", d["n_bootstrap"], ge=1),
        ci_level=_float("eval.ci_level", d["ci_level"], gt=0, lt=1),
    )


def load_config(path: str | Path) -> Config:
    try:
        raw = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=_StrictLoader)
    except UnicodeDecodeError as e:
        raise ConfigError(f"not valid UTF-8: {e}") from e
    except yaml.YAMLError as e:
        raise ConfigError(f"invalid YAML: {e}") from e
    d = _check_keys("config", raw, Config)
    return Config(paths=_paths(d["paths"]), data=_data(d["data"]), eval=_eval(d["eval"]))
