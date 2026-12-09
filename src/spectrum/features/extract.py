import json
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import polars as pl
from tqdm import tqdm

from spectrum.config import Condition
from spectrum.data.degrade import DegradeError, load_condition
from spectrum.features.store import FeatureError, validate_features, write_features
from spectrum.features.vit import MODELS, extract, load_model

Loader = Callable[[str, str], tuple[Any, Any, Any, dict[str, Any]]]


def log_path(features_dir: Path, branch: str) -> Path:
    return features_dir / branch / "extract_log.jsonl"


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
) -> dict[str, Literal["present", "written"]]:
    if branch not in MODELS:
        raise FeatureError(f"unknown ViT branch {branch!r}; choose from {', '.join(MODELS)}")
    status: dict[str, Literal["present", "written"]] = {}
    pending: list[Condition] = []
    invalid: list[str] = []
    for cond in conditions:
        problems = validate_features(features_dir, branch, cond, manifest, images_dir)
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

    model, mean, std, info = (loader or load_model)(branch, device)
    log = log_path(features_dir, branch)
    log.parent.mkdir(parents=True, exist_ok=True)
    for cond in pending:
        try:
            images = load_condition(images_dir, cond, manifest)
        except DegradeError as e:
            raise FeatureError(f"source images for {cond.id} are not current: {e}") from e
        bar = tqdm(total=len(images), desc=f"{branch} {cond.id}", disable=not show_progress)
        start = time.perf_counter()
        feats = extract(model, images, mean, std, device, batch_size, progress=bar.update)
        seconds = time.perf_counter() - start
        bar.close()
        write_features(
            features_dir, branch, cond, feats, manifest, images_dir,
            {**info, "batch_size": batch_size},
        )  # fmt: skip
        entry = {
            "condition": cond.id,
            "rows": len(images),
            "seconds": round(seconds, 3),
            "images_per_s": round(len(images) / seconds, 1),
            "device": device,
            "model": info.get("model"),
            "batch_size": batch_size,
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        with log.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(entry) + "\n")
        status[cond.id] = "written"
    return {c.id: status[c.id] for c in conditions}
