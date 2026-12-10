import dataclasses
import hashlib
import json
import subprocess
import time
import zipfile
from collections.abc import Callable, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import sklearn

from spectrum.config import Condition, Config
from spectrum.data.manifest import file_sha256, id_hash
from spectrum.eval.bootstrap import bootstrap_ci, cluster_weights
from spectrum.eval.heads import HEADS, Fit, Grid, fit_head, score, standardise
from spectrum.eval.metrics import class_rates
from spectrum.features.store import (
    FeatureError,
    feature_path,
    load_features,
    validate_features,
)
from spectrum.fsutil import write_atomic, write_text_atomic

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "dct": ("dct",),
    "imagenet": ("imagenet",),
    "clip": ("clip",),
    "dct+clip": ("dct", "clip"),
}
EVAL_SETS = ("test", "xtest")
METRIC_COLUMNS = [f"{m}{s}" for m in ("auc", "eer", "acc") for s in ("", "_lo", "_hi")]
# Bump when heads, standardisation, scoring or the threshold rule change: cached scores made by
# older code are then refitted.
CACHE_VERSION = 2

Log = Callable[[str], object]


class EvalError(Exception):
    pass


@dataclasses.dataclass(frozen=True)
class Split:
    labels: np.ndarray
    groups: np.ndarray
    rows: dict[str, np.ndarray]

    @classmethod
    def of(cls, manifest: pl.DataFrame) -> "Split":
        split = manifest["split"].to_numpy()
        rows = {s: np.flatnonzero(split == s) for s in ("train", "val", *EVAL_SETS)}
        empty = [s for s, r in rows.items() if not len(r)]
        if empty:
            raise EvalError(f"manifest has no rows for split(s) {empty}")
        return cls(
            labels=manifest["label"].to_numpy().astype(np.int64),
            groups=manifest["group_id"].to_numpy(),
            rows=rows,
        )


def eval_dir(cfg: Config) -> Path:
    return cfg.paths.features.parent / "eval"


def grid_of(cfg: Config) -> Grid:
    return Grid(cfg.eval.lr_C, cfg.eval.mlp_hidden, cfg.eval.mlp_alpha)


def cache_path(cache_dir: Path, cond: Condition, feature_set: str, head: str, seed: int) -> Path:
    return cache_dir / cond.id / f"{feature_set}__{head}__s{seed}.npz"


def _binding(
    branch_hashes: dict[str, str],
    feature_set: str,
    head: str,
    seed: int,
    grid: Grid,
    manifest: pl.DataFrame,
    labels: np.ndarray,
    tag: str,
) -> str:
    payload = [
        CACHE_VERSION,
        sklearn.__version__,
        id_hash(manifest["image_id"]),
        hashlib.sha256("\n".join(manifest["split"].to_list()).encode()).hexdigest(),
        hashlib.sha256(np.ascontiguousarray(labels, dtype=np.int64).tobytes()).hexdigest(),
        [branch_hashes[b] for b in FEATURE_SETS[feature_set]],
        feature_set,
        head,
        seed,
        dataclasses.asdict(grid),
        tag,
    ]
    return hashlib.sha256(json.dumps(payload).encode()).hexdigest()


def load_feature_set(
    features_dir: Path,
    images_dir: Path,
    manifest: pl.DataFrame,
    cond: Condition,
    feature_set: str,
) -> np.ndarray:
    parts = [
        np.asarray(load_features(features_dir, b, cond, manifest, images_dir))
        for b in FEATURE_SETS[feature_set]
    ]
    return parts[0] if len(parts) == 1 else np.hstack(parts)


def _read_cache(path: Path, binding: str) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            # A fit that can't be tied to a clean commit (dirty tree, or no git at all) is never
            # reused. Entries without the keys predate provenance (f605da2) and stay valid.
            if (
                meta.get("binding") != binding
                or meta.get("fit_dirty") is True
                or meta.get("fit_sha") == "unknown"
            ):
                return None
            return {**meta, **{s: np.array(z[s]) for s in EVAL_SETS}}
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        return None


def _write_cache(path: Path, meta: dict[str, Any], scores: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    test, xtest = (np.asarray(scores[s], dtype=np.float64) for s in EVAL_SETS)

    def save(f: Any) -> None:
        np.savez(f, meta=np.array(json.dumps(meta)), test=test, xtest=xtest)

    write_atomic(path, save)


def _fit_meta(
    fit: Fit, seconds: float, binding: str, fit_sha: str, fit_dirty: bool | None, reused: bool
) -> dict[str, Any]:
    return {
        "binding": binding,
        "fit_sha": fit_sha,
        "fit_dirty": fit_dirty,
        "reused": reused,
        "params": fit.params,
        "val_auc": fit.val_auc,
        "threshold": fit.threshold,
        "grid": fit.grid,
        "n_iter": fit.n_iter,
        "seconds": round(seconds, 3),
    }


def score_condition(
    features_dir: Path,
    images_dir: Path,
    manifest: pl.DataFrame,
    split: Split,
    cond: Condition,
    feature_sets: Sequence[str],
    heads: Sequence[str],
    seeds: Sequence[int],
    grid: Grid,
    cache_dir: Path,
    labels: np.ndarray | None = None,
    tag: str = "",
    fit_sha: str = "unknown",
    fit_dirty: bool | None = None,
    branch_hashes: dict[str, str] | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield one record per (feature set, head, seed): fit meta + test/xtest scores, from the
    cache when it is bound to the same inputs. `labels` overrides train/val labels (controls;
    give them a distinct `tag` and cache_dir). Callers that score one condition many times pass
    `branch_hashes` from `feature_hashes` (the features are then already validated)."""
    y = split.labels if labels is None else labels
    tr, va = split.rows["train"], split.rows["val"]
    hashes = (
        feature_hashes(features_dir, images_dir, manifest, cond, feature_sets)
        if branch_hashes is None
        else branch_hashes
    )
    for fs in feature_sets:
        todo = []
        for head in heads:
            for seed in seeds:
                binding = _binding(hashes, fs, head, seed, grid, manifest, y, tag)
                path = cache_path(cache_dir, cond, fs, head, seed)
                cached = _read_cache(path, binding)
                if cached is not None:
                    yield {"feature_set": fs, "head": head, "seed": seed, "cached": True, **cached}
                else:
                    todo.append((head, seed, binding, path))
        if not todo:
            continue
        x = load_feature_set(features_dir, images_dir, manifest, cond, fs)
        z_tr, z_va, *z_eval = standardise(x[tr], x[va], *(x[split.rows[s]] for s in EVAL_SETS))
        del x
        lr_fit: Fit | None = None
        for head, seed, binding, path in todo:
            start = time.perf_counter()
            # LR (lbfgs) is deterministic: one fit serves every seed.
            reused = head == "lr" and lr_fit is not None
            if head == "lr" and lr_fit is not None:
                fit, seconds = lr_fit, 0.0
            else:
                fit = fit_head(head, z_tr, y[tr], z_va, y[va], grid, seed)
                seconds = time.perf_counter() - start
                if head == "lr":
                    lr_fit = fit
            scores = {s: score(fit, z) for s, z in zip(EVAL_SETS, z_eval, strict=True)}
            meta = _fit_meta(fit, seconds, binding, fit_sha, fit_dirty, reused)
            _write_cache(path, meta, scores)
            yield {"feature_set": fs, "head": head, "seed": seed, "cached": False, **meta, **scores}


def feature_hashes(
    features_dir: Path,
    images_dir: Path,
    manifest: pl.DataFrame,
    cond: Condition,
    feature_sets: Sequence[str],
) -> dict[str, str]:
    check_features(features_dir, images_dir, manifest, [cond], feature_sets)
    return {
        b: file_sha256(feature_path(features_dir, b, cond))
        for b in dict.fromkeys(b for fs in feature_sets for b in FEATURE_SETS[fs])
    }


def check_features(
    features_dir: Path,
    images_dir: Path,
    manifest: pl.DataFrame,
    conditions: Sequence[Condition],
    feature_sets: Sequence[str],
) -> None:
    for cond in conditions:
        for branch in dict.fromkeys(b for fs in feature_sets for b in FEATURE_SETS[fs]):
            problems = validate_features(features_dir, branch, cond, manifest, images_dir)
            if problems:
                raise FeatureError(f"{branch}/{cond.id}: {'; '.join(problems)}")


def git_state(root: Path | None = None) -> dict[str, Any]:
    """Commit of the repo holding `root` (default: this package's checkout, not the cwd)."""
    root = Path(__file__).resolve().parent if root is None else root

    def git(*args: str, cwd: Path) -> str:
        return subprocess.run(
            ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        top = Path(git("rev-parse", "--show-toplevel", cwd=root))
        # A non-editable install lives in the ignored .venv; HEAD would not describe that code.
        ignored = subprocess.run(
            ["git", "check-ignore", "-q", str(root)], cwd=top, capture_output=True, check=False
        )
        if ignored.returncode == 0:
            return {"sha": "unknown", "dirty": None}
        sha = git("rev-parse", "HEAD", cwd=top)
        # Untracked sources count; the run's own outputs under results/ and data/ don't.
        dirty = git("status", "--porcelain", "--", ".", ":!results", ":!data", cwd=top)
    except (OSError, subprocess.CalledProcessError):
        return {"sha": "unknown", "dirty": None}
    return {"sha": sha, "dirty": bool(dirty)}


def _config_json(cfg: Config) -> str:
    def default(o: object) -> object:
        return str(o) if isinstance(o, Path) else o

    return json.dumps(dataclasses.asdict(cfg), indent=2, default=default) + "\n"


def new_run_dir(runs: Path, started: datetime) -> Path:
    runs.mkdir(parents=True, exist_ok=True)
    stem = started.strftime("%Y%m%dT%H%M%SZ")
    for k in range(1, 1000):
        path = runs / (stem if k == 1 else f"{stem}-{k}")
        try:
            path.mkdir()
        except FileExistsError:
            continue
        return path
    raise EvalError(f"cannot create a run folder under {runs}")


def write_parquet(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, lambda f: df.write_parquet(f, statistics=False))


def run_eval(
    cfg: Config,
    manifest: pl.DataFrame,
    conditions: Sequence[Condition] | None = None,
    feature_sets: Sequence[str] | None = None,
    heads: Sequence[str] = HEADS,
    repo_root: Path | None = None,
    log: Log = print,
) -> tuple[pl.DataFrame, Path]:
    conditions = list(cfg.conditions if conditions is None else conditions)
    feature_sets = list(FEATURE_SETS if feature_sets is None else feature_sets)
    unknown = [f for f in feature_sets if f not in FEATURE_SETS] + [
        h for h in heads if h not in HEADS
    ]
    if unknown:
        raise EvalError(f"unknown feature set(s) or head(s): {unknown}")
    split = Split.of(manifest)
    grid = grid_of(cfg)
    images_dir = cfg.paths.processed / "images"
    check_features(cfg.paths.features, images_dir, manifest, conditions, feature_sets)
    started = datetime.now(UTC)
    git = git_state(repo_root)
    run_dir = new_run_dir(cfg.paths.results / "runs", started)
    write_text_atomic(run_dir / "config.json", _config_json(cfg))
    write_text_atomic(run_dir / "git.json", json.dumps(git, indent=2) + "\n")
    log_file = run_dir / "log.jsonl"

    weights = {
        (s, seed): cluster_weights(
            split.groups[split.rows[s]], cfg.eval.n_bootstrap, seed * len(EVAL_SETS) + i
        )
        for i, s in enumerate(EVAL_SETS)
        for seed in cfg.eval.seeds
    }
    records = []
    for cond in conditions:
        for rec in score_condition(
            cfg.paths.features,
            images_dir,
            manifest,
            split,
            cond,
            feature_sets,
            heads,
            cfg.eval.seeds,
            grid,
            eval_dir(cfg),
            fit_sha=git["sha"],
            fit_dirty=git["dirty"],
        ):
            entry = {
                "condition": cond.id,
                **{k: rec[k] for k in ("feature_set", "head", "seed", "cached", "params")},
                **{k: rec[k] for k in ("val_auc", "n_iter", "seconds")},
                "fit_sha": rec.get("fit_sha", "unknown"),
                "fit_dirty": rec.get("fit_dirty"),
                "reused": rec.get("reused", False),
                "at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            with log_file.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(entry) + "\n")
            log(
                f"{cond.id} {rec['feature_set']} {rec['head']} s{rec['seed']}: "
                f"val AUC {rec['val_auc']:.4f} {rec['params']}"
                + (" (cached)" if rec["cached"] else f" in {rec['seconds']:.1f}s")
            )
            for s in EVAL_SETS:
                idx = split.rows[s]
                ci = bootstrap_ci(
                    split.labels[idx],
                    rec[s],
                    weights[(s, rec["seed"])],
                    rec["threshold"],
                    cfg.eval.ci_level,
                )
                records.append(
                    {
                        "condition": cond.id,
                        "resolution": cond.resolution,
                        "jpeg_quality": cond.jpeg_quality,
                        "feature_set": rec["feature_set"],
                        "head": rec["head"],
                        "seed": rec["seed"],
                        "eval_set": s,
                        **{m: ci[m] for m in METRIC_COLUMNS},
                        **class_rates(split.labels[idx], rec[s], rec["threshold"]),
                        "val_auc": rec["val_auc"],
                        "threshold": rec["threshold"],
                        "params": json.dumps(rec["params"], sort_keys=True),
                        "n_iter": rec["n_iter"],
                        "n": len(idx),
                    }
                )
    df = pl.DataFrame(records, schema_overrides={"jpeg_quality": pl.Int64})
    write_parquet(df, cfg.paths.results / "metrics.parquet")
    finished = datetime.now(UTC)
    summary = {
        "started": started.isoformat(timespec="seconds"),
        "finished": finished.isoformat(timespec="seconds"),
        "rows": df.height,
        "conditions": [c.id for c in conditions],
        "feature_sets": list(feature_sets),
        "heads": list(heads),
        "manifest_sha256": id_hash(manifest["image_id"]),
        "versions": _versions(),
    }
    write_text_atomic(run_dir / "summary.json", json.dumps(summary, indent=2) + "\n")
    return df, run_dir


def _versions() -> dict[str, str]:
    from importlib.metadata import version

    return {p: version(p) for p in ("numpy", "scikit-learn", "polars")}
