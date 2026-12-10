from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

from spectrum.config import Condition, Config
from spectrum.eval.bootstrap import bootstrap_ci, cluster_weights
from spectrum.eval.metrics import youden_threshold
from spectrum.eval.run import (
    EVAL_SETS,
    METRIC_COLUMNS,
    Log,
    Split,
    eval_dir,
    feature_hashes,
    git_state,
    grid_of,
    score_condition,
    write_parquet,
)

FEATURE_SET = "dct+clip"
HEAD = "lr"
LEAK_BOUND = (0.40, 0.60)


def shuffled_labels(split: Split, seed: int, perm: int) -> np.ndarray:
    """Train and val labels permuted within each split; test/xtest labels untouched."""
    rng = np.random.default_rng([seed, perm])
    y = split.labels.copy()
    for s in ("train", "val"):
        idx = split.rows[s]
        y[idx] = y[rng.permutation(idx)]
    return y


def summarise(per_fit: pl.DataFrame, n_conditions: int, alpha: float = 0.05) -> pl.DataFrame:
    level = 1 - alpha / n_conditions
    rows = []
    for cond, g in per_fit.group_by("condition", maintain_order=True):
        auc = g["auc"].to_numpy()
        k = len(auc)
        mean, sd = float(auc.mean()), float(auc.std(ddof=1))
        half = float(stats.t.ppf(1 - (1 - level) / 2, k - 1)) * sd / np.sqrt(k)
        in_bounds = bool(((auc >= LEAK_BOUND[0]) & (auc <= LEAK_BOUND[1])).all())
        covers = mean - half <= 0.5 <= mean + half
        rows.append(
            {
                "condition": cond[0],
                "n_perm": k,
                "mean_auc": mean,
                "sd_auc": sd,
                "lo": mean - half,
                "hi": mean + half,
                "level": level,
                "min_auc": float(auc.min()),
                "max_auc": float(auc.max()),
                "covers_0_5": covers,
                "within_leak_bound": in_bounds,
                "pass": covers and in_bounds,
            }
        )
    return pl.DataFrame(rows)


def run_controls(
    cfg: Config,
    manifest: pl.DataFrame,
    conditions: Sequence[Condition] | None = None,
    n_perm: int = 10,
    log: Log = print,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    conditions = list(cfg.conditions if conditions is None else conditions)
    split = Split.of(manifest)
    grid = grid_of(cfg)
    images_dir = cfg.paths.processed / "images"
    cache = eval_dir(cfg) / "controls"
    level = cfg.eval.ci_level
    weights = {
        s: cluster_weights(split.groups[split.rows[s]], cfg.eval.n_bootstrap, i)
        for i, s in enumerate(EVAL_SETS)
    }
    y_test = split.labels[split.rows["test"]]
    git = git_state()
    records = []
    for cond in conditions:
        hashes = feature_hashes(cfg.paths.features, images_dir, manifest, cond, [FEATURE_SET])
        for perm in range(n_perm):
            labels = shuffled_labels(split, cfg.data.seed, perm)
            (rec,) = score_condition(
                cfg.paths.features,
                images_dir,
                manifest,
                split,
                cond,
                [FEATURE_SET],
                [HEAD],
                [0],
                grid,
                cache / f"perm{perm:03d}",
                labels=labels,
                fit_sha=git["sha"],
                fit_dirty=git["dirty"],
                branch_hashes=hashes,
                tag=f"label-shuffle:{cfg.data.seed}:{perm}",
            )
            ci = bootstrap_ci(y_test, rec["test"], weights["test"], rec["threshold"], level)
            log(
                f"{cond.id} shuffle {perm}: test AUC {ci['auc']:.4f} {rec['params']}"
                + (" (cached)" if rec["cached"] else "")
            )
            records.append(
                {
                    "kind": "label_shuffle",
                    "condition": cond.id,
                    "perm": perm,
                    "eval_set": "test",
                    "feature_set": FEATURE_SET,
                    "head": HEAD,
                    "auc": ci["auc"],
                    "auc_lo": ci["auc_lo"],
                    "auc_hi": ci["auc_hi"],
                    "val_auc": rec["val_auc"],
                    "fit_sha": rec["fit_sha"],
                }
            )
    per_fit = pl.DataFrame(records)
    summary = summarise(per_fit, len(conditions)).with_columns(
        pl.lit(",".join(sorted(set(per_fit["fit_sha"].to_list())))).alias("fit_sha")
    )
    shortcut = _lap_mean_rows(manifest, split, weights, level)
    write_parquet(pl.concat([per_fit, shortcut], how="diagonal"), _out(cfg, "controls"))
    write_parquet(summary, _out(cfg, "controls_summary"))
    return per_fit, summary


def _lap_mean_rows(
    manifest: pl.DataFrame, split: Split, weights: dict[str, np.ndarray], level: float
) -> pl.DataFrame:
    # Shortcut baseline (phase 02): a per-image noise statistic of the source, no model.
    lap = manifest["lap_mean"].to_numpy().astype(np.float64)
    va = split.rows["val"]
    threshold = youden_threshold(split.labels[va], lap[va])
    rows = []
    for s in EVAL_SETS:
        idx = split.rows[s]
        y = split.labels[idx]
        ci = bootstrap_ci(y, lap[idx], weights[s], threshold, level)
        rows.append(
            {
                "kind": "shortcut_lap_mean",
                "eval_set": s,
                **{k: ci[k] for k in METRIC_COLUMNS},
                "threshold": threshold,
            }
        )
    return pl.DataFrame(rows)


def _out(cfg: Config, name: str) -> Path:
    return cfg.paths.results / f"{name}.parquet"
