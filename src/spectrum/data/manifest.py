import hashlib
import os
from collections.abc import Iterable
from pathlib import Path

import polars as pl

SPLIT_ORDER = ("train", "val", "test", "xtest")

SCHEMA: dict[str, pl.DataType] = {
    "image_id": pl.String(),
    "source": pl.String(),
    "split": pl.String(),
    "label": pl.Int8(),
    "orig_path": pl.String(),
    "md5": pl.String(),
    "phash": pl.String(),
    "group_id": pl.Int64(),
    "lap_mean": pl.Float64(),
}


def id_hash(image_ids: Iterable[str]) -> str:
    return hashlib.sha256("\n".join(image_ids).encode()).hexdigest()


def rows_hash(df: pl.DataFrame) -> str:
    # Binds derived arrays to both row order and source bytes, not just the ids.
    lines = (f"{i}\t{m}" for i, m in zip(df["image_id"], df["md5"], strict=True))
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate(df: pl.DataFrame) -> None:
    if list(df.columns) != list(SCHEMA):
        raise ValueError(f"manifest columns {df.columns} != expected {list(SCHEMA)}")
    for name, dtype in SCHEMA.items():
        if df.schema[name] != dtype:
            raise ValueError(f"manifest column {name} is {df.schema[name]}, expected {dtype}")


def write_manifest(df: pl.DataFrame, path: Path) -> None:
    validate(df)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    # No statistics: keeps the file bytes a pure function of the data across rebuilds.
    df.write_parquet(tmp, compression="zstd", statistics=False)
    os.replace(tmp, path)


def read_manifest(path: Path) -> pl.DataFrame:
    try:
        df = pl.read_parquet(path)
    except pl.exceptions.PolarsError as e:
        raise ValueError(f"cannot read manifest {path}: {e}") from e
    validate(df)
    return df
