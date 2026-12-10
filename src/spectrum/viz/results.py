from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path

import numpy as np
import polars as pl

from spectrum.viz.style import (
    DELTA,
    GRID,
    MINUS,
    MUTED,
    SEQ_BLUE,
    TEXT,
    save_figure,
    style_axes,
    write_csv,
)

FIGURES = ("auc_vs_resolution", "auc_heatmap", "cross_dataset_drop", "delta_forest")
# Fixed slot order (validated palette slots 1-4, adjacent-pair CVD ΔE ≥ 11.8); each feature set
# keeps its colour and marker in every figure.
SERIES_ORDER = ("dct+clip", "clip", "imagenet", "dct")
SERIES_COLOR = {"dct+clip": "#257de0", "clip": "#f47230", "imagenet": "#00b894", "dct": "#f2a600"}
SERIES_MARKER = {"dct+clip": "o", "clip": "s", "imagenet": "^", "dct": "D"}
HEADS = ("lr", "mlp")
HEAD_NAME = {"lr": "logistic regression", "mlp": "MLP"}
EVAL_SETS = ("test", "xtest")
EVAL_NAME = {"test": "test (primary, held out)", "xtest": "xtest (cross-dataset)"}
QUALITIES: tuple[int | None, ...] = (None, 90, 75, 50)
CLAIM_MARKER = {"fusion better": "o", "no claim": "o", "fusion worse": "X"}
KEY = ["condition", "resolution", "jpeg_quality", "feature_set", "head", "eval_set"]


class ResultsError(Exception):
    pass


def load_results(results_dir: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    out = []
    for name, cmd in (("metrics", "spectrum eval run"), ("deltas", "spectrum eval deltas")):
        path = results_dir / f"{name}.parquet"
        if not path.exists():
            raise ResultsError(f"{path} not found; run `{cmd}` first")
        out.append(pl.read_parquet(path))
    return out[0], out[1]


def _q_label(q: int | None) -> str:
    return "none" if q is None else f"q{q}"


def _cond_order(df: pl.DataFrame) -> pl.DataFrame:
    rank = {q: i for i, q in enumerate(QUALITIES)}
    return df.with_columns(
        pl.col("jpeg_quality")
        .map_elements(lambda q: rank.get(q, len(rank)), return_dtype=pl.Int64)
        .fill_null(rank[None])
        .alias("_q")
    )


def summarise_metrics(metrics: pl.DataFrame) -> pl.DataFrame:
    """Mean over seeds per condition, feature set, head and eval set (NaN AUCs skipped);
    auc_lo/auc_hi are the mean of the per-seed 95 % cluster-bootstrap bounds."""
    clean = metrics.with_columns(pl.col(c).fill_nan(None) for c in ("auc", "auc_lo", "auc_hi"))
    s = clean.group_by(KEY).agg(
        pl.col("auc").mean(),
        pl.col("auc_lo").mean(),
        pl.col("auc_hi").mean(),
        pl.col("auc").std().alias("auc_sd"),
        pl.col("auc").count().alias("n_seeds"),
    )
    fs_rank = {f: i for i, f in enumerate(SERIES_ORDER)}
    s = _cond_order(s).with_columns(
        pl.col("feature_set").replace_strict(fs_rank, default=len(fs_rank)).alias("_f")
    )
    return s.sort("resolution", "_q", "_f", "head", "eval_set").drop("_q", "_f")


def _require(summary: pl.DataFrame) -> None:
    missing = [
        f"{col}={v}"
        for col, wanted in (("feature_set", SERIES_ORDER), ("head", HEADS), ("eval_set", EVAL_SETS))
        for v in wanted
        if v not in set(summary[col].to_list())
    ]
    if missing:
        raise ResultsError(f"metrics.parquet is missing {missing}; rerun `spectrum eval run`")


def _conditions(summary: pl.DataFrame) -> list[tuple[str, int, int | None]]:
    rows = summary.unique("condition", maintain_order=True)
    return list(
        zip(
            rows["condition"].to_list(),
            rows["resolution"].to_list(),
            rows["jpeg_quality"].to_list(),
            strict=True,
        )
    )


def _cell(summary: pl.DataFrame, **match: object) -> dict | None:
    rows = summary.filter(
        pl.all_horizontal(
            pl.col(k).is_null() if v is None else pl.col(k) == v for k, v in match.items()
        )
    )
    return rows.row(0, named=True) if rows.height else None


def _spread(ys: list[float], gap: float) -> list[float]:
    # Nudges end labels apart so overlapping lines keep readable labels.
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for a, b in pairwise(order):
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out.tolist()


def _auc_vs_resolution(summary: pl.DataFrame, out: Path) -> list[Path]:
    from matplotlib.figure import Figure

    resolutions = sorted(set(summary["resolution"].to_list()))
    qualities = [q for q in QUALITIES if q in set(summary["jpeg_quality"].to_list())]
    rows = [(es, h) for es in EVAL_SETS for h in HEADS]
    fig = Figure(figsize=(3.1 * len(qualities) + 0.8, 2.6 * len(rows)))
    axes = fig.subplots(len(rows), len(qualities), squeeze=False, sharex=True)
    for i, (es, head) in enumerate(rows):
        part = summary.filter((pl.col("eval_set") == es) & (pl.col("head") == head))
        lo = float(np.nanmin(part["auc_lo"].fill_null(np.nan).to_numpy()))
        hi = float(np.nanmax(part["auc_hi"].fill_null(np.nan).to_numpy()))
        for j, q in enumerate(qualities):
            ax = axes[i, j]
            ends: dict[str, float] = {}
            for fs in SERIES_ORDER:
                cells = [
                    _cell(part, feature_set=fs, resolution=r, jpeg_quality=q) for r in resolutions
                ]
                pts = [
                    (r, c)
                    for r, c in zip(resolutions, cells, strict=True)
                    if c and c["auc"] is not None
                ]
                if not pts:
                    continue
                x = [r for r, _ in pts]
                y = [c["auc"] for _, c in pts]
                ax.fill_between(
                    x,
                    [c["auc_lo"] for _, c in pts],
                    [c["auc_hi"] for _, c in pts],
                    color=SERIES_COLOR[fs],
                    alpha=0.12,
                    linewidth=0,
                )
                ax.plot(
                    x,
                    y,
                    color=SERIES_COLOR[fs],
                    marker=SERIES_MARKER[fs],
                    markersize=5,
                    markeredgecolor="white",
                    markeredgewidth=1,
                    linewidth=2,
                )
                ends[fs] = y[-1]
            if j == len(qualities) - 1 and ends:
                names = list(ends)
                ys = _spread([ends[n] for n in names], (hi - lo) * 0.07)
                for name, yl in zip(names, ys, strict=True):
                    ax.annotate(
                        name,
                        (resolutions[-1], yl),
                        xytext=(8, 0),
                        textcoords="offset points",
                        va="center",
                        fontsize=8,
                        color=TEXT,
                        annotation_clip=False,
                    )
            ax.set_ylim(lo - 0.01, hi + 0.01)
            ax.set_xscale("log", base=2)
            ax.set_xticks(resolutions, [str(r) for r in resolutions])
            ax.minorticks_off()
            style_axes(ax)
            if i == 0:
                ax.set_title(f"JPEG {_q_label(q)}", fontsize=9, color=TEXT)
            if j == 0:
                ax.set_ylabel(f"{es} AUC\n{HEAD_NAME[head]}", fontsize=8, color=MUTED)
            if i == len(rows) - 1:
                ax.set_xlabel("resolution (px)", fontsize=8, color=MUTED)
    fig.suptitle(
        "AUC vs resolution per JPEG quality "
        "(mean of 3 seeds; band = mean 95 % cluster-bootstrap CI)",
        fontsize=10,
        color=TEXT,
    )
    fig.tight_layout(rect=(0, 0, 0.95, 1))
    png = out / "auc_vs_resolution.png"
    save_figure(fig, png)
    return [png, _summary_csv(summary, png.with_suffix(".csv"))]


def _summary_csv(summary: pl.DataFrame, path: Path) -> Path:
    cols = [*KEY, "auc", "auc_lo", "auc_hi", "auc_sd", "n_seeds"]
    rows = [
        [None if v is None else round(v, 6) if isinstance(v, float) else v for v in r]
        for r in summary.select(cols).iter_rows()
    ]
    write_csv(path, cols, rows)
    return path


def _auc_heatmap(summary: pl.DataFrame, out: Path) -> list[Path]:
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure

    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE).with_extremes(bad="#f5f5f5")
    resolutions = sorted(set(summary["resolution"].to_list()))
    qualities = [q for q in QUALITIES if q in set(summary["jpeg_quality"].to_list())]
    rows = [(es, h) for es in EVAL_SETS for h in HEADS]
    fig = Figure(figsize=(2.9 * len(SERIES_ORDER) + 1.0, 2.3 * len(rows)))
    axes = fig.subplots(len(rows), len(SERIES_ORDER), squeeze=False)
    for i, (es, head) in enumerate(rows):
        part = summary.filter(pl.col("eval_set") == es)
        vals = part["auc"].fill_null(np.nan).to_numpy()
        vmin, vmax = float(np.nanmin(vals)), float(np.nanmax(vals))
        for j, fs in enumerate(SERIES_ORDER):
            grid = np.full((len(resolutions), len(qualities)), np.nan)
            for a, r in enumerate(resolutions):
                for b, q in enumerate(qualities):
                    c = _cell(part, feature_set=fs, head=head, resolution=r, jpeg_quality=q)
                    if c and c["auc"] is not None:
                        grid[a, b] = c["auc"]
            ax = axes[i, j]
            im = ax.imshow(grid, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
            mid = (vmin + vmax) / 2
            for a in range(len(resolutions)):
                for b in range(len(qualities)):
                    v = grid[a, b]
                    ax.text(
                        b,
                        a,
                        "n/a" if np.isnan(v) else f"{v:.3f}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if not np.isnan(v) and v > mid else TEXT,
                    )
            ax.set_xticks(range(len(qualities)), [_q_label(q) for q in qualities])
            ax.set_yticks(range(len(resolutions)), [f"r{r}" for r in resolutions])
            ax.tick_params(labelsize=7, colors=MUTED, length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i == 0:
                ax.set_title(fs, fontsize=9, color=TEXT)
            if j == 0:
                ax.set_ylabel(f"{es}\n{HEAD_NAME[head]}", fontsize=8, color=MUTED)
            if j == len(SERIES_ORDER) - 1:
                cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.04)
                cb.ax.tick_params(labelsize=7, colors=MUTED)
    fig.suptitle(
        "AUC per condition (rows = resolution, columns = JPEG quality; mean of 3 seeds; "
        "colour scale shared within an eval set)",
        fontsize=10,
        color=TEXT,
    )
    fig.tight_layout()
    png = out / "auc_heatmap.png"
    save_figure(fig, png)
    cols = ["condition", "feature_set", "head", "eval_set", "auc"]
    rows_out = [
        [*r[:-1], None if r[-1] is None else round(r[-1], 6)]
        for r in summary.select(cols).iter_rows()
    ]
    csv_path = png.with_suffix(".csv")
    write_csv(csv_path, cols, rows_out)
    return [png, csv_path]


def _cross_dataset_drop(summary: pl.DataFrame, out: Path) -> list[Path]:
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    conds = _conditions(summary)
    wide = summary.pivot(on="eval_set", index=["condition", "feature_set", "head"], values="auc")
    fig = Figure(figsize=(2.9 * len(SERIES_ORDER) + 0.6, 0.32 * len(conds) * len(HEADS) + 1.8))
    axes = fig.subplots(len(HEADS), len(SERIES_ORDER), squeeze=False, sharex=True, sharey=True)
    csv_rows: list[list[object]] = []
    y = np.arange(len(conds))[::-1]
    for i, head in enumerate(HEADS):
        for j, fs in enumerate(SERIES_ORDER):
            ax = axes[i, j]
            for k, (cid, _, _) in enumerate(conds):
                c = _cell(wide, condition=cid, feature_set=fs, head=head)
                if not c or c["test"] is None or c["xtest"] is None:
                    continue
                t, x = c["test"], c["xtest"]
                ax.plot([x, t], [y[k], y[k]], color=GRID, linewidth=2, zorder=1)
                ax.scatter(
                    [t],
                    [y[k]],
                    s=30,
                    color=SERIES_COLOR[fs],
                    zorder=3,
                    edgecolors="white",
                    linewidths=1,
                )
                ax.scatter(
                    [x],
                    [y[k]],
                    s=30,
                    facecolors="white",
                    edgecolors=SERIES_COLOR[fs],
                    linewidths=1.5,
                    zorder=3,
                )
                csv_rows.append([cid, fs, head, round(t, 6), round(x, 6), round(t - x, 6)])
            ax.axvline(0.5, color=MUTED, linewidth=0.8, linestyle=":")
            ax.set_yticks(y, [cid for cid, _, _ in conds])
            style_axes(ax)
            ax.tick_params(labelsize=7)
            if i == 0:
                ax.set_title(fs, fontsize=9, color=TEXT)
            if j == 0:
                ax.set_ylabel(HEAD_NAME[head], fontsize=8, color=MUTED)
            if i == len(HEADS) - 1:
                ax.set_xlabel("AUC", fontsize=8, color=MUTED)
    handles = [
        Line2D([], [], marker="o", linestyle="", color=TEXT, markersize=6, label="test (primary)"),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markerfacecolor="white",
            markeredgecolor=TEXT,
            markersize=6,
            label="xtest (cross-dataset)",
        ),
        Line2D([], [], linestyle=":", color=MUTED, label="chance (0.5)"),
    ]
    fig.legend(handles=handles, loc="upper right", frameon=False, fontsize=8, ncol=3)
    fig.suptitle(
        "Cross-dataset drop: test → xtest AUC (mean of 3 seeds)",
        fontsize=10,
        color=TEXT,
        x=0.02,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    png = out / "cross_dataset_drop.png"
    save_figure(fig, png)
    csv_path = png.with_suffix(".csv")
    write_csv(
        csv_path, ["condition", "feature_set", "head", "test_auc", "xtest_auc", "drop"], csv_rows
    )
    return [png, csv_path]


def _delta_forest(deltas: pl.DataFrame, out: Path) -> list[Path]:
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    best = _cond_order(deltas.filter(pl.col("best_single"))).sort("resolution", "_q", "seed")
    conds = list(dict.fromkeys(best["condition"].to_list()))
    seeds = sorted(set(best["seed"].to_list()))
    fig = Figure(figsize=(10, 0.34 * len(conds) * len(HEADS) + 2.0))
    axes = fig.subplots(len(HEADS), len(EVAL_SETS), squeeze=False, sharey=True)
    y = np.arange(len(conds))[::-1]
    offsets = np.linspace(-0.22, 0.22, len(seeds)) if len(seeds) > 1 else np.zeros(1)
    csv_rows: list[list[object]] = []
    for i, head in enumerate(HEADS):
        for j, es in enumerate(EVAL_SETS):
            ax = axes[i, j]
            part = best.filter((pl.col("head") == head) & (pl.col("eval_set") == es))
            for k, cid in enumerate(conds):
                for s, off in zip(seeds, offsets, strict=True):
                    c = _cell(part, condition=cid, seed=s)
                    if not c:
                        continue
                    yy = y[k] + off
                    ax.plot([c["lo"], c["hi"]], [yy, yy], color=MUTED, linewidth=1.2, zorder=1)
                    filled = c["claim"] == "fusion better"
                    ax.scatter(
                        [c["delta"]],
                        [yy],
                        s=26 if c["claim"] != "fusion worse" else 34,
                        marker=CLAIM_MARKER.get(c["claim"], "o"),
                        facecolors=TEXT if filled or c["claim"] == "fusion worse" else "white",
                        edgecolors=TEXT,
                        linewidths=1,
                        zorder=3,
                    )
                    csv_rows.append(
                        [
                            cid,
                            c["resolution"],
                            c["jpeg_quality"],
                            head,
                            es,
                            c["baseline"],
                            s,
                            round(c["delta"], 6),
                            round(c["lo"], 6),
                            round(c["hi"], 6),
                            c["claim"],
                        ]
                    )
            ax.axvline(0, color=MUTED, linewidth=0.9)
            baselines = sorted(set(part["baseline"].to_list()))
            ax.set_yticks(y, conds)
            style_axes(ax)
            ax.tick_params(labelsize=7)
            ax.set_title(
                f"{HEAD_NAME[head]} · {EVAL_NAME[es]} · vs {', '.join(baselines)}",
                fontsize=8,
                color=TEXT,
            )
            if i == len(HEADS) - 1:
                ax.set_xlabel(f"{DELTA}AUC = fusion {MINUS} best single", fontsize=8, color=MUTED)
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            color=TEXT,
            markersize=6,
            label="fusion better (all seeds' CI > 0)",
        ),
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markerfacecolor="white",
            markeredgecolor=TEXT,
            markersize=6,
            label="no claim",
        ),
        Line2D(
            [],
            [],
            marker="X",
            linestyle="",
            color=TEXT,
            markersize=7,
            label="fusion worse (all seeds' CI < 0)",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.015, 0.965),
        frameon=False,
        fontsize=8,
        ncol=3,
    )
    fig.suptitle(
        f"Paired {DELTA}AUC of dct+clip over the best single branch (chosen on val); "
        "one row per seed, 95 % paired cluster-bootstrap CI; x scales differ per panel",
        fontsize=10,
        color=TEXT,
        x=0.02,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    png = out / "delta_forest.png"
    save_figure(fig, png)
    csv_path = png.with_suffix(".csv")
    write_csv(
        csv_path,
        [
            "condition",
            "resolution",
            "jpeg_quality",
            "head",
            "eval_set",
            "baseline",
            "seed",
            "delta",
            "lo",
            "hi",
            "claim",
        ],
        csv_rows,
    )
    return [png, csv_path]


def holm(p_values: Sequence[float] | np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Holm step-down: reject in ascending p order while p <= alpha / (m - k)."""
    p = np.asarray(p_values, dtype=float)
    reject = np.zeros(len(p), dtype=bool)
    for k, i in enumerate(np.argsort(p, kind="stable")):
        if p[i] > alpha / (len(p) - k):
            break
        reject[i] = True
    return reject


def claims_table(deltas: pl.DataFrame, n_boot: int, alpha: float = 0.05) -> pl.DataFrame:
    """Family-wise view of the fusion-vs-best-single claims (one per condition, head, eval set).

    A claim needs every seed to agree (intersection-union), so its p-value is the largest
    per-seed bootstrap p, with the add-one correction (k + 1) / (B + 1). Holm runs over all
    claims, two-sided (the direction-free form of D-017's per-claim rule) and one-sided in each
    direction (post hoc).
    With B resamples no p falls below 1 / (B + 1), which caps what a correction can confirm."""
    best = deltas.filter(pl.col("best_single"))
    t = (
        best.group_by("condition", "resolution", "jpeg_quality", "head", "eval_set", "baseline")
        .agg(
            pl.col("claim").first(),
            pl.col("delta").mean().alias("delta_mean"),
            pl.col("lo").min().alias("lo_min"),
            pl.col("hi").max().alias("hi_max"),
            ((pl.col("p_le_0") * n_boot + 1) / (n_boot + 1)).max().alias("p_better"),
            (((1 - pl.col("p_le_0")) * n_boot + 1) / (n_boot + 1)).max().alias("p_worse"),
        )
        .with_columns(
            pl.min_horizontal(pl.lit(1.0), 2 * pl.min_horizontal("p_better", "p_worse")).alias(
                "p_two_sided"
            )
        )
    )
    t = _cond_order(t).sort("resolution", "_q", "head", "eval_set").drop("_q")
    return t.with_columns(
        pl.Series("holm_two_sided", holm(t["p_two_sided"].to_numpy(), alpha)),
        pl.Series("holm_better", holm(t["p_better"].to_numpy(), alpha)),
        pl.Series("holm_worse", holm(t["p_worse"].to_numpy(), alpha)),
    )


def _claims_csv(deltas: pl.DataFrame, n_boot: int, out: Path) -> Path:
    t = claims_table(deltas, n_boot)
    path = out / "claims.csv"
    write_csv(
        path,
        t.columns,
        [[round(v, 6) if isinstance(v, float) else v for v in r] for r in t.iter_rows()],
    )
    return path


def results_figures(
    metrics: pl.DataFrame, deltas: pl.DataFrame, out_dir: Path, n_boot: int = 1000
) -> list[Path]:
    summary = summarise_metrics(metrics)
    _require(summary)
    if not deltas.filter(pl.col("best_single")).height:
        raise ResultsError("deltas.parquet has no best-single rows; rerun `spectrum eval deltas`")
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        *_auc_vs_resolution(summary, out_dir),
        *_auc_heatmap(summary, out_dir),
        *_cross_dataset_drop(summary, out_dir),
        *_delta_forest(deltas, out_dir),
        _claims_csv(deltas, n_boot, out_dir),
    ]
