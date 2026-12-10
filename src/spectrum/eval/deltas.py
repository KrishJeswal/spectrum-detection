from collections.abc import Sequence

import numpy as np
import polars as pl

from spectrum.config import Condition, Config
from spectrum.eval.bootstrap import cluster_weights, paired_delta
from spectrum.eval.heads import HEADS
from spectrum.eval.run import (
    EVAL_SETS,
    Log,
    Split,
    eval_dir,
    git_state,
    grid_of,
    score_condition,
    write_parquet,
)

FUSION = "dct+clip"
SINGLES = ("dct", "imagenet", "clip")


def claim(los: Sequence[float], his: Sequence[float]) -> str:
    """D-017 claims rule over seeds: a direction is claimed only if every seed's CI agrees."""
    if all(lo > 0 for lo in los):
        return "fusion better"
    if all(hi < 0 for hi in his):
        return "fusion worse"
    return "no claim"


def run_deltas(
    cfg: Config,
    manifest: pl.DataFrame,
    conditions: Sequence[Condition] | None = None,
    heads: Sequence[str] = HEADS,
    log: Log = print,
) -> pl.DataFrame:
    """dAUC = AUC(dct+clip) - AUC(single branch) for every single branch, paired on the same
    cluster-bootstrap resamples as metrics.parquet; the best single branch per condition and head
    is the one with the highest mean val AUC over seeds (never chosen on test)."""
    conditions = list(cfg.conditions if conditions is None else conditions)
    split = Split.of(manifest)
    seeds = cfg.eval.seeds
    weights = {
        (s, seed): cluster_weights(
            split.groups[split.rows[s]], cfg.eval.n_bootstrap, seed * len(EVAL_SETS) + i
        )
        for i, s in enumerate(EVAL_SETS)
        for seed in seeds
    }
    git = git_state()
    rows = []
    for cond in conditions:
        recs = {
            (r["feature_set"], r["head"], r["seed"]): r
            for r in score_condition(
                cfg.paths.features,
                cfg.paths.processed / "images",
                manifest,
                split,
                cond,
                [*SINGLES, FUSION],
                heads,
                seeds,
                grid_of(cfg),
                eval_dir(cfg),
                fit_sha=git["sha"],
                fit_dirty=git["dirty"],
            )
        }
        for head in heads:
            val = {
                b: float(np.mean([recs[(b, head, s)]["val_auc"] for s in seeds])) for b in SINGLES
            }
            best = max(SINGLES, key=lambda b: val[b])
            for s in EVAL_SETS:
                y = split.labels[split.rows[s]]
                for branch in SINGLES:
                    per_seed = []
                    for seed in seeds:
                        d = paired_delta(
                            y,
                            recs[(FUSION, head, seed)][s],
                            recs[(branch, head, seed)][s],
                            weights[(s, seed)],
                            cfg.eval.ci_level,
                        )
                        per_seed.append(
                            {
                                "seed": seed,
                                **d,
                                "fit_sha": recs[(FUSION, head, seed)]["fit_sha"],
                                "baseline_fit_sha": recs[(branch, head, seed)]["fit_sha"],
                            }
                        )
                    verdict = claim([d["lo"] for d in per_seed], [d["hi"] for d in per_seed])
                    for d in per_seed:
                        rows.append(
                            {
                                "condition": cond.id,
                                "resolution": cond.resolution,
                                "jpeg_quality": cond.jpeg_quality,
                                "head": head,
                                "eval_set": s,
                                "baseline": branch,
                                "best_single": branch == best,
                                "baseline_val_auc": val[branch],
                                **d,
                                "claim": verdict,
                            }
                        )
                    if branch == best:
                        mean = np.mean([d["delta"] for d in per_seed])
                        log(f"{cond.id} {head} {s}: {FUSION} - {best} = {mean:+.4f} ({verdict})")
    df = pl.DataFrame(rows, schema_overrides={"jpeg_quality": pl.Int64})
    write_parquet(df, cfg.paths.results / "deltas.parquet")
    return df
