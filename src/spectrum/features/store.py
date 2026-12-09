import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from spectrum.config import Condition
from spectrum.data.degrade import DegradeError, image_array_sha256
from spectrum.data.manifest import id_hash
from spectrum.features.dct import DEFAULT_PARAMS
from spectrum.features.registry import VIT_MODELS
from spectrum.fsutil import write_atomic, write_text_atomic

BRANCH_DIMS = {"clip": 768, "imagenet": 768, "dct": 442}
REQUIRED_FIELDS = (
    "branch",
    "dim",
    "manifest_sha256",
    "source_array_sha256",
    "extractor",
    "created_at",
)
_CHUNK = 8192


class FeatureError(Exception):
    pass


def feature_path(features_dir: Path, branch: str, cond: Condition) -> Path:
    return features_dir / branch / f"{cond.id}.npy"


def feature_sidecar(features_dir: Path, branch: str, cond: Condition) -> Path:
    return features_dir / branch / f"{cond.id}.json"


def _check_branch(branch: str) -> int:
    if branch not in BRANCH_DIMS:
        raise FeatureError(f"unknown branch {branch!r}; choose from {', '.join(BRANCH_DIMS)}")
    return BRANCH_DIMS[branch]


def expected_extractor(branch: str) -> dict[str, object]:
    _check_branch(branch)
    if branch == "dct":
        return {"model": "dct", "params": DEFAULT_PARAMS.as_dict()}
    return {"model": VIT_MODELS[branch]}


def source_hash(images_dir: Path, cond: Condition, manifest: pl.DataFrame) -> str:
    try:
        return image_array_sha256(images_dir, cond, manifest)
    except DegradeError as e:
        raise FeatureError(f"source images for {cond.id} are not current: {e}") from e


def _all_finite(arr: np.ndarray) -> bool:
    return all(np.isfinite(arr[i : i + _CHUNK]).all() for i in range(0, arr.shape[0], _CHUNK))


def write_features(
    features_dir: Path,
    branch: str,
    cond: Condition,
    array: np.ndarray,
    manifest: pl.DataFrame,
    images_dir: Path,
    extractor: Mapping[str, object],
    *,
    source_array_sha256: str,
) -> None:
    dim = _check_branch(branch)
    if array.ndim != 2:
        raise FeatureError(f"{branch}/{cond.id}: expected a 2-D array, got shape {array.shape}")
    if array.dtype != np.float32:
        raise FeatureError(f"{branch}/{cond.id}: dtype {array.dtype}, expected float32")
    if array.shape[0] != manifest.height:
        raise FeatureError(
            f"{branch}/{cond.id}: {array.shape[0]} rows, manifest has {manifest.height}"
        )
    if array.shape[1] != dim:
        raise FeatureError(f"{branch}/{cond.id}: dim {array.shape[1]}, expected {dim}")
    if not _all_finite(array):
        raise FeatureError(f"{branch}/{cond.id}: array has non-finite values")
    source = source_hash(images_dir, cond, manifest)
    if source_array_sha256 != source:
        raise FeatureError(f"{branch}/{cond.id}: source images changed during extraction; rerun")

    path, sidecar = (
        feature_path(features_dir, branch, cond),
        feature_sidecar(features_dir, branch, cond),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    sidecar.unlink(missing_ok=True)
    write_atomic(path, lambda f: np.save(f, array))
    meta = {
        "branch": branch,
        "dim": dim,
        "manifest_sha256": id_hash(manifest["image_id"]),
        "source_array_sha256": source,
        "extractor": dict(extractor),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    write_text_atomic(sidecar, json.dumps(meta, indent=2) + "\n")


def _extractor_problems(
    meta: dict[str, object], branch: str, identity: Mapping[str, object] | None
) -> list[str]:
    if "extractor" not in meta:
        return []
    got = meta["extractor"]
    if not isinstance(got, dict):
        return ["sidecar extractor is not a JSON object"]
    # JSON round trip so tuples/ints compare the way the sidecar stored them.
    want = json.loads(json.dumps(expected_extractor(branch) if identity is None else identity))
    problems = []
    for key, value in want.items():
        if got.get(key) != value:
            shown = "" if isinstance(value, dict) else f": {got.get(key)!r}, expected {value!r}"
            problems.append(f"extractor {key} differs{shown}")
    return problems


def validate_features(
    features_dir: Path,
    branch: str,
    cond: Condition,
    manifest: pl.DataFrame,
    images_dir: Path,
    identity: Mapping[str, object] | None = None,
) -> list[str]:
    dim = _check_branch(branch)
    path, sidecar = (
        feature_path(features_dir, branch, cond),
        feature_sidecar(features_dir, branch, cond),
    )
    if not path.exists() or not sidecar.exists():
        return ["not extracted"]
    try:
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"sidecar unreadable: {e}"]
    if not isinstance(meta, dict):
        return ["sidecar is not a JSON object"]

    problems = []
    missing = [k for k in REQUIRED_FIELDS if k not in meta]
    if missing:
        problems.append(f"sidecar missing fields {missing}")
    if meta.get("branch", branch) != branch:
        problems.append(f"sidecar branch {meta['branch']!r} != {branch!r}")
    if meta.get("dim", dim) != dim:
        problems.append(f"sidecar dim {meta['dim']} != {dim}")
    problems.extend(_extractor_problems(meta, branch, identity))
    if "manifest_sha256" in meta and meta["manifest_sha256"] != id_hash(manifest["image_id"]):
        problems.append("manifest hash differs: features were built from another manifest")
    try:
        source = source_hash(images_dir, cond, manifest)
    except FeatureError as e:
        problems.append(str(e))
    else:
        if "source_array_sha256" in meta and meta["source_array_sha256"] != source:
            problems.append("source images changed since extraction")

    try:
        arr = np.load(path, mmap_mode="r")
    except (OSError, ValueError) as e:
        return [*problems, f"array unreadable: {e}"]
    if arr.dtype != np.float32:
        problems.append(f"array dtype {arr.dtype}, expected float32")
    elif arr.shape != (manifest.height, dim):
        problems.append(f"array shape {arr.shape}, expected {(manifest.height, dim)}")
    elif not _all_finite(arr):
        problems.append("array has non-finite values")
    return problems


def load_features(
    features_dir: Path,
    branch: str,
    cond: Condition,
    manifest: pl.DataFrame,
    images_dir: Path,
) -> np.memmap:
    problems = validate_features(features_dir, branch, cond, manifest, images_dir)
    if problems:
        raise FeatureError(f"{branch}/{cond.id}: {'; '.join(problems)}")
    return np.load(feature_path(features_dir, branch, cond), mmap_mode="r")
