import hashlib
import io
import json
import os
import traceback
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
import polars as pl
from PIL import Image

from spectrum.config import Condition
from spectrum.data.manifest import id_hash, rows_hash
from spectrum.fsutil import write_text_atomic
from spectrum.imageops import degrade
from spectrum.parallel import run_parallel

CHUNK = 256


class DegradeError(Exception):
    pass


def array_path(images_dir: Path, cond: Condition) -> Path:
    return images_dir / f"{cond.id}.npy"


def sidecar_path(images_dir: Path, cond: Condition) -> Path:
    return images_dir / f"{cond.id}.json"


def _tmp_path(images_dir: Path, cond: Condition) -> Path:
    return images_dir / f"{cond.id}.npy.tmp"


def _shape(n: int, cond: Condition) -> list[int]:
    return [n, cond.resolution, cond.resolution, 3]


def _status(
    images_dir: Path, cond: Condition, n: int, manifest_rows: str
) -> Literal["present", "absent", "stale"]:
    # The sidecar is written last, so an array without one is an interrupted build.
    sc = sidecar_path(images_dir, cond)
    if not sc.exists() or not array_path(images_dir, cond).exists():
        return "absent"
    try:
        meta = json.loads(sc.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "stale"
    if not isinstance(meta, dict):
        return "stale"
    if meta.get("manifest_rows_sha256") != manifest_rows or meta.get("shape") != _shape(n, cond):
        return "stale"
    return "present"


class _Job(NamedTuple):
    raw_root: Path
    rel_paths: list[str]
    md5s: list[str]
    start: int
    conditions: list[Condition]
    tmp_paths: list[Path]


def _run_job(job: _Job) -> None:
    arrays = [np.load(p, mmap_mode="r+") for p in job.tmp_paths]
    for k, (rel, md5) in enumerate(zip(job.rel_paths, job.md5s, strict=True)):
        data = (job.raw_root / rel).read_bytes()
        if hashlib.md5(data).hexdigest() != md5:
            raise DegradeError(f"{rel}: md5 differs from the manifest (source changed since build)")
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            for arr, cond in zip(arrays, job.conditions, strict=True):
                arr[job.start + k] = degrade(im, cond)
    for arr in arrays:
        arr.flush()


def _array_sha256(path: Path) -> str:
    arr = np.load(path, mmap_mode="r")
    h = hashlib.sha256()
    for i in range(0, arr.shape[0], 4096):
        h.update(np.ascontiguousarray(arr[i : i + 4096]).tobytes())
    return h.hexdigest()


def _write_json(path: Path, obj: object) -> None:
    write_text_atomic(path, json.dumps(obj, indent=2) + "\n")


def degrade_all(
    raw_root: Path,
    manifest: pl.DataFrame,
    conditions: Sequence[Condition],
    images_dir: Path,
    workers: int,
    force: bool = False,
) -> dict[str, Literal["present", "written"]]:
    n = manifest.height
    manifest_rows = rows_hash(manifest)
    status = {c.id: _status(images_dir, c, n, manifest_rows) for c in conditions}
    stale = [cid for cid, s in status.items() if s == "stale"]
    if stale and not force:
        raise DegradeError(
            f"{', '.join(stale)}: built from a different manifest (or unreadable sidecar); "
            "rerun with --force"
        )
    pending = [c for c in conditions if status[c.id] != "present"]
    result: dict[str, Literal["present", "written"]] = {
        c.id: "present" for c in conditions if status[c.id] == "present"
    }
    if not pending:
        return result

    images_dir.mkdir(parents=True, exist_ok=True)
    tmps = [_tmp_path(images_dir, c) for c in pending]
    rels, md5s = manifest["orig_path"].to_list(), manifest["md5"].to_list()
    try:
        for c, tmp in zip(pending, tmps, strict=True):
            np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=tuple(_shape(n, c)))
        jobs = [
            _Job(raw_root, rels[s : s + CHUNK], md5s[s : s + CHUNK], s, pending, tmps)
            for s in range(0, n, CHUNK)
        ]
        run_parallel(_run_job, jobs, workers)
        for c, tmp in zip(pending, tmps, strict=True):
            sidecar_path(images_dir, c).unlink(missing_ok=True)
            os.replace(tmp, array_path(images_dir, c))
            meta = {
                "condition": c.id,
                "shape": _shape(n, c),
                "dtype": "uint8",
                "manifest_id_sha256": id_hash(manifest["image_id"]),
                "manifest_rows_sha256": manifest_rows,
                "array_sha256": _array_sha256(array_path(images_dir, c)),
            }
            _write_json(sidecar_path(images_dir, c), meta)
            result[c.id] = "written"
    except BaseException as e:
        # Frames kept alive by the traceback still hold the worker's memmaps; Windows can't
        # delete a mapped file, so drop them before unlinking. Finished conditions keep their
        # array + sidecar; an array without a sidecar is rebuilt on the next run.
        traceback.clear_frames(e.__traceback__)
        for tmp in tmps:
            tmp.unlink(missing_ok=True)
        raise
    return {c.id: result[c.id] for c in conditions}


def load_condition(images_dir: Path, cond: Condition, manifest: pl.DataFrame) -> np.memmap:
    status = _status(images_dir, cond, manifest.height, rows_hash(manifest))
    if status == "absent":
        raise DegradeError(f"{cond.id}: not built; run `spectrum data degrade`")
    if status == "stale":
        raise DegradeError(f"{cond.id}: built from a different manifest")
    arr = np.load(array_path(images_dir, cond), mmap_mode="r")
    if arr.dtype != np.uint8 or list(arr.shape) != _shape(manifest.height, cond):
        raise DegradeError(f"{cond.id}: array is {arr.dtype} {arr.shape}, sidecar disagrees")
    return arr


def image_array_sha256(images_dir: Path, cond: Condition, manifest: pl.DataFrame) -> str:
    load_condition(images_dir, cond, manifest)
    meta = json.loads(sidecar_path(images_dir, cond).read_text(encoding="utf-8"))
    sha = meta.get("array_sha256")
    if not isinstance(sha, str):
        raise DegradeError(f"{cond.id}: image sidecar has no array_sha256")
    return sha
