import csv
import json
from collections.abc import Sequence
from dataclasses import fields
from pathlib import Path

import numpy as np
import polars as pl

from spectrum.config import Condition
from spectrum.features.dct import DEFAULT_PARAMS, DCTParams
from spectrum.features.store import feature_sidecar, load_features

REAL, FAKE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_BLUE = ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0e3d7e"]
DIVERGING = ["#1757ac", "#84b9f3", "#efefef", "#f4a3a3", "#ec4647"]
MINUS, TIMES, PLUSMINUS = "−", "×", "±"  # noqa: RUF001


def _block_width(params: DCTParams) -> int:
    return params.block * params.block - 1


def radial_profile(
    features: np.ndarray, labels: np.ndarray, params: DCTParams = DEFAULT_PARAMS
) -> dict[str, np.ndarray]:
    radial = features[:, params.dim - params.radial_bins : params.dim].astype(np.float64)
    real, fake = radial[labels == 0], radial[labels == 1]
    return {
        "real_mean": real.mean(axis=0),
        "real_sd": real.std(axis=0),
        "fake_mean": fake.mean(axis=0),
        "fake_sd": fake.std(axis=0),
        "diff": fake.mean(axis=0) - real.mean(axis=0),
    }


def ac_grid(
    features: np.ndarray, labels: np.ndarray, level: int = 0, params: DCTParams = DEFAULT_PARAMS
) -> tuple[np.ndarray, np.ndarray]:
    w = _block_width(params)
    means = features[:, level * 2 * w : level * 2 * w + w].astype(np.float64)
    grids = []
    for y in (0, 1):
        g = np.full(params.block * params.block, np.nan)
        g[1:] = means[labels == y].mean(axis=0)
        grids.append(g.reshape(params.block, params.block))
    return grids[0], grids[1]


def sidecar_params(features_dir: Path, cond: Condition) -> DCTParams:
    meta = json.loads(feature_sidecar(features_dir, "dct", cond).read_text(encoding="utf-8"))
    stored = meta["extractor"]["params"]
    return DCTParams(**{f.name: stored[f.name] for f in fields(DCTParams)})


def style_axes(ax) -> None:
    ax.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def _save(fig, path: Path) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    FigureCanvasAgg(fig)
    fig.savefig(path, dpi=150, facecolor="white")


def dct_figures(
    features_dir: Path,
    images_dir: Path,
    manifest: pl.DataFrame,
    conditions: Sequence[Condition],
    out_dir: Path,
    split: str = "train",
) -> list[Path]:
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.figure import Figure

    rows = (manifest["split"] == split).to_numpy()
    labels = manifest["label"].to_numpy()[rows]
    if not rows.any() or set(np.unique(labels)) != {0, 1}:
        splits = sorted(set(manifest["split"].to_list()))
        raise ValueError(f"split {split!r} has no real and fake rows; choose from {splits}")
    seq = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE).with_extremes(bad="#f5f5f5")
    div = LinearSegmentedColormap.from_list("div_blue_red", DIVERGING).with_extremes(bad="#f5f5f5")
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for r in sorted({c.resolution for c in conditions}):
        conds = [c for c in conditions if c.resolution == r]
        data = {
            c.id: np.asarray(load_features(features_dir, "dct", c, manifest, images_dir))[rows]
            for c in conds
        }
        params = {c.id: sidecar_params(features_dir, c) for c in conds}
        n = len(conds)

        fig = Figure(figsize=(3.2 * n, 4.6))
        axes = fig.subplots(
            2, n, sharex=True, squeeze=False, gridspec_kw={"height_ratios": [3, 1.2]}
        )
        radial_rows: list[list[object]] = []
        for j, c in enumerate(conds):
            p = radial_profile(data[c.id], labels, params[c.id])
            bins = np.arange(params[c.id].radial_bins)
            top, bottom = axes[0, j], axes[1, j]
            for key, color, name in (("real", REAL, "Real"), ("fake", FAKE, "Fake")):
                m, s = p[f"{key}_mean"], p[f"{key}_sd"]
                top.fill_between(bins, m - s, m + s, color=color, alpha=0.15, linewidth=0)
                top.plot(bins, m, color=color, linewidth=2, label=name)
            bottom.axhline(0, color=MUTED, linewidth=0.8)
            bottom.plot(bins, p["diff"], color=TEXT, linewidth=1.5)
            top.set_title(c.id, fontsize=9, color=TEXT)
            bottom.set_xlabel("radial bin (low → high frequency)", fontsize=8, color=MUTED)
            for ax in (top, bottom):
                style_axes(ax)
            keys = ("real_mean", "real_sd", "fake_mean", "fake_sd", "diff")
            for k in bins:
                radial_rows.append([c.id, int(k), *(round(float(p[x][k]), 6) for x in keys)])
        eps = params[conds[0].id].eps
        axes[0, 0].set_ylabel(f"mean log(|DCT| + {eps:g})", fontsize=8, color=MUTED)
        axes[1, 0].set_ylabel(f"fake {MINUS} real", fontsize=8, color=MUTED)
        axes[0, 0].legend(frameon=False, fontsize=8, loc="upper right")
        fig.suptitle(
            f"Radial DCT spectrum, {r}{TIMES}{r} faces ({split} split, mean {PLUSMINUS} 1 SD)",
            fontsize=10,
            color=TEXT,
        )
        fig.tight_layout()
        png = out_dir / f"dct_radial_r{r}.png"
        _save(fig, png)
        csv_path = png.with_suffix(".csv")
        header = ["condition", "bin", "real_mean", "real_sd", "fake_mean", "fake_sd"]
        _write_csv(csv_path, [*header, "fake_minus_real"], radial_rows)
        written += [png, csv_path]

        grids = {c.id: ac_grid(data[c.id], labels, 0, params[c.id]) for c in conds}
        lo = min(np.nanmin(g) for pair in grids.values() for g in pair)
        hi = max(np.nanmax(g) for pair in grids.values() for g in pair)
        lim = max(float(np.nanmax(np.abs(f - rl))) for rl, f in grids.values()) or 1.0
        fig = Figure(figsize=(2.6 * n, 7.4))
        axes = fig.subplots(3, n, squeeze=False)
        ac_rows: list[list[object]] = []
        for j, c in enumerate(conds):
            real, fake = grids[c.id]
            b = params[c.id].block
            panels = (
                (real, seq, None, "Real"),
                (fake, seq, None, "Fake"),
                (fake - real, div, TwoSlopeNorm(0, -lim, lim), f"Fake {MINUS} real"),
            )
            for i, (g, cmap, norm, name) in enumerate(panels):
                ax = axes[i, j]
                kw = {"norm": norm} if norm else {"vmin": lo, "vmax": hi}
                im = ax.imshow(g, cmap=cmap, **kw)
                ax.set_xticks(range(b))
                ax.set_yticks(range(b))
                ax.tick_params(labelsize=7, colors=MUTED, length=0)
                ax.set_title(f"{c.id} · {name}" if i == 0 else name, fontsize=8, color=TEXT)
                if j == n - 1:
                    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                    cb.ax.tick_params(labelsize=7, colors=MUTED)
            for u in range(b):
                for v in range(b):
                    if (u, v) != (0, 0):
                        d = fake[u, v] - real[u, v]
                        ac_rows.append(
                            [c.id, u, v, *(round(float(x), 6) for x in (real[u, v], fake[u, v], d))]
                        )
        fig.suptitle(
            f"Mean log(|AC| + {eps:g}) per 8{TIMES}8 coefficient, {r}{TIMES}{r} faces "
            f"({split} split; u = row, v = column; DC blank)",
            fontsize=9,
            color=TEXT,
        )
        fig.tight_layout()
        png = out_dir / f"dct_ac_r{r}.png"
        _save(fig, png)
        csv_path = png.with_suffix(".csv")
        _write_csv(csv_path, ["condition", "u", "v", "real", "fake", "fake_minus_real"], ac_rows)
        written += [png, csv_path]
    return written
