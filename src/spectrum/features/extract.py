import json
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl
from tqdm import tqdm

from spectrum.config import Condition
from spectrum.data.degrade import DegradeError, load_condition
from spectrum.features.dct import DEFAULT_PARAMS, DCTParams, dct_features_batch
from spectrum.features.registry import VIT_MODELS
from spectrum.features.store import (
    BRANCH_DIMS,
    FeatureError,
    source_hash,
    validate_features,
    write_features,
)

Loader = Callable[[str, str], tuple[Any, Any, Any, dict[str, Any]]]
Compute = Callable[[np.ndarray, Callable[[int], object]], np.ndarray]
Status = dict[str, Literal["present", "written"]]


def load_model(branch: str, device: str) -> tuple[Any, Any, Any, dict[str, Any]]:
    # torch/timm load only when ViT work is actually pending; the DCT path stays torch-free.
    from spectrum.features.vit import load_model as load

    return load(branch, device)


# Pixels per DCT chunk: 1024 images at r64. Larger resolutions get proportionally fewer rows so the
# float64 working copies stay ~100 MB (phase 05 review R4).
_DCT_CHUNK_PIXELS = 1024 * 64 * 64


def chunk_rows(resolution: int, chunk: int) -> int:
    return max(1, min(chunk, _DCT_CHUNK_PIXELS // (resolution * resolution)))


def log_path(features_dir: Path, branch: str) -> Path:
    return features_dir / branch / "extract_log.jsonl"


def _extract_conditions(
    features_dir: Path,
    images_dir: Path,
    manifest: pl.DataFrame,
    branch: str,
    conditions: Sequence[Condition],
    force: bool,
    prepare: Callable[[], tuple[Compute, dict[str, Any]]],
    device: str,
    show_progress: bool,
    identity: Mapping[str, object] | None = None,
) -> Status:
    status: Status = {}
    pending: list[Condition] = []
    invalid: list[str] = []
    for cond in conditions:
        problems = validate_features(features_dir, branch, cond, manifest, images_dir, identity)
        if not problems:
            status[cond.id] = "present"
        elif problems == ["not extracted"] or force:
            pending.append(cond)
        else:
            invalid.append(f"{cond.id} ({'; '.join(problems)})")
    if invalid:
        raise FeatureError(f"existing features invalid: {', '.join(invalid)}; rerun with --force")
    if not pending:
        return status

    compute, extractor = prepare()
    log = log_path(features_dir, branch)
    log.parent.mkdir(parents=True, exist_ok=True)
    for cond in pending:
        source = source_hash(images_dir, cond, manifest)
        try:
            images = load_condition(images_dir, cond, manifest)
        except DegradeError as e:
            raise FeatureError(f"source images for {cond.id} are not current: {e}") from e
        bar = tqdm(total=len(images), desc=f"{branch} {cond.id}", disable=not show_progress)
        start = time.perf_counter()
        feats = compute(images, bar.update)
        seconds = time.perf_counter() - start
        bar.close()
        write_features(
            features_dir,
            branch,
            cond,
            feats,
            manifest,
            images_dir,
            extractor,
            source_array_sha256=source,
        )
        entry = {
            "condition": cond.id,
            "rows": len(images),
            "seconds": round(seconds, 3),
            "images_per_s": round(len(images) / seconds, 1),
            "device": device,
            "model": extractor.get("model"),
            "batch_size": extractor.get("batch_size"),
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        with log.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(entry) + "\n")
        status[cond.id] = "written"
    return {c.id: status[c.id] for c in conditions}


def extract_vit(
    features_dir: Path,
    images_dir: Path,
    manifest: pl.DataFrame,
    branch: str,
    conditions: Sequence[Condition],
    device: str,
    batch_size: int = 64,
    force: bool = False,
    loader: Loader | None = None,
    show_progress: bool = False,
) -> Status:
    if branch not in VIT_MODELS:
        raise FeatureError(f"unknown ViT branch {branch!r}; choose from {', '.join(VIT_MODELS)}")

    def prepare() -> tuple[Compute, dict[str, Any]]:
        from spectrum.features.vit import extract

        model, mean, std, info = (loader or load_model)(branch, device)

        def compute(images: np.ndarray, progress: Callable[[int], object]) -> np.ndarray:
            return extract(model, images, mean, std, device, batch_size, progress=progress)

        return compute, {**info, "batch_size": batch_size}

    return _extract_conditions(
        features_dir,
        images_dir,
        manifest,
        branch,
        conditions,
        force,
        prepare,
        device,
        show_progress,
    )


def extract_dct(
    features_dir: Path,
    images_dir: Path,
    manifest: pl.DataFrame,
    conditions: Sequence[Condition],
    force: bool = False,
    params: DCTParams = DEFAULT_PARAMS,
    chunk: int = 1024,
    show_progress: bool = False,
) -> Status:
    if chunk < 1:
        raise FeatureError(f"chunk must be >= 1, got {chunk}")
    if params.dim != BRANCH_DIMS["dct"]:
        raise FeatureError(f"DCT params give dim {params.dim}, contract is {BRANCH_DIMS['dct']}")
    step = params.block * 2 ** (params.levels - 1)
    small = [c.id for c in conditions if c.resolution % step]
    if small:
        raise FeatureError(f"DCT needs a resolution that is a multiple of {step}: {small}")

    def prepare() -> tuple[Compute, dict[str, Any]]:
        def compute(images: np.ndarray, progress: Callable[[int], object]) -> np.ndarray:
            out = np.empty((len(images), params.dim), dtype=np.float32)
            rows = chunk_rows(images.shape[1], chunk)
            for start in range(0, len(images), rows):
                block = np.ascontiguousarray(images[start : start + rows])
                out[start : start + len(block)] = dct_features_batch(block, params)
                progress(len(block))
            return out

        return compute, {"model": "dct", "params": params.as_dict(), "batch_size": chunk}

    return _extract_conditions(
        features_dir,
        images_dir,
        manifest,
        "dct",
        conditions,
        force,
        prepare,
        "cpu",
        show_progress,
        identity={"model": "dct", "params": params.as_dict()},
    )
