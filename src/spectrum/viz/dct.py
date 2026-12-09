import csv
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl

from spectrum.config import Condition
from spectrum.features.store import load_features

BLOCK_STATS, RADIAL = slice(0, 378), slice(378, 442)
# Reference palette (dataviz skill): categorical slots 1-2, sequential blue, diverging blue/red.
REAL, FAKE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_BLUE = ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0e3d7e"]
DIVERGING = ["#1757ac", "#84b9f3", "#efefef", "#f4a3a3", "#ec4647"]


def radial_profile(features: np.ndarray, labels: np.ndarray) -> dict[str, np.ndarray]:
    radial = features[:, RADIAL].astype(np.float64)
    real, fake = radial[labels == 0], radial[labels == 1]
    return {
        "real_mean": real.mean(axis=0),
        "real_sd": real.std(axis=0),
        "fake_mean": fake.mean(axis=0),
        "fake_sd": fake.std(axis=0),
        "diff": fake.mean(axis=0) - real.mean(axis=0),
    }


def ac_grid(
    features: np.ndarray, labels: np.ndarray, level: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    means = features[:, level * 126 : level * 126 + 63].astype(np.float64)
    grids = []
    for y in (0, 1):
        g = np.full(64, np.nan)
        g[1:] = means[labels == y].mean(axis=0)
        grids.append(g.reshape(8, 8))
    return grids[0], grids[1]


def _style(ax) -> None:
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


def dct_figures(
    features_dir: Path,
    images_dir: Path,
    manifest: pl.DataFrame,
    conditions: Sequence[Condition],
    out_dir: Path,
    split: str = "train",
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    seq = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE).with_extremes(bad="#f5f5f5")
    div = LinearSegmentedColormap.from_list("div_blue_red", DIVERGING).with_extremes(bad="#f5f5f5")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = (manifest["split"] == split).to_numpy()
    labels = manifest["label"].to_numpy()[rows]
    written: list[Path] = []

    for r in sorted({c.resolution for c in conditions}):
        conds = [c for c in conditions if c.resolution == r]
        data = {
            c.id: np.asarray(load_features(features_dir, "dct", c, manifest, images_dir))[rows]
            for c in conds
        }
        n = len(conds)

        fig, axes = plt.subplots(
            2, n, figsize=(3.2 * n, 4.6), sharex=True, squeeze=False,
            gridspec_kw={"height_ratios": [3, 1.2]},
        )  # fmt: skip
        radial_rows: list[list[object]] = []
        bins = np.arange(64)
        for j, c in enumerate(conds):
            p = radial_profile(data[c.id], labels)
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
                _style(ax)
            for k in range(64):
                radial_rows.append(
                    [
                        c.id,
                        k,
                        *(
                            round(float(p[x][k]), 6)
                            for x in ("real_mean", "real_sd", "fake_mean", "fake_sd", "diff")
                        ),
                    ]
                )
        axes[0, 0].set_ylabel("mean log(|DCT| + 1)", fontsize=8, color=MUTED)
        axes[1, 0].set_ylabel("fake \u2212 real", fontsize=8, color=MUTED)
        axes[0, 0].legend(frameon=False, fontsize=8, loc="upper right")
        fig.suptitle(
            f"Radial DCT spectrum, {r}\u00d7{r} faces ({split} split, mean \u00b1 1 SD)",
            fontsize=10,
            color=TEXT,
        )
        fig.tight_layout()
        png = out_dir / f"dct_radial_r{r}.png"
        fig.savefig(png, dpi=150, facecolor="white")
        plt.close(fig)
        csv_path = png.with_suffix(".csv")
        _write_csv(
            csv_path,
            ["condition", "bin", "real_mean", "real_sd", "fake_mean", "fake_sd", "fake_minus_real"],
            radial_rows,
        )
        written += [png, csv_path]

        grids = {c.id: ac_grid(data[c.id], labels, level=0) for c in conds}
        lo = min(np.nanmin(g) for pair in grids.values() for g in pair)
        hi = max(np.nanmax(g) for pair in grids.values() for g in pair)
        lim = max(float(np.nanmax(np.abs(f - rl))) for rl, f in grids.values()) or 1.0
        fig, axes = plt.subplots(3, n, figsize=(2.6 * n, 7.4), squeeze=False)
        ac_rows: list[list[object]] = []
        for j, c in enumerate(conds):
            real, fake = grids[c.id]
            panels = (
                (real, seq, None, "Real"),
                (fake, seq, None, "Fake"),
                (fake - real, div, TwoSlopeNorm(0, -lim, lim), "Fake \u2212 real"),
            )
            for i, (g, cmap, norm, name) in enumerate(panels):
                ax = axes[i, j]
                kw = {"norm": norm} if norm else {"vmin": lo, "vmax": hi}
                im = ax.imshow(g, cmap=cmap, **kw)
                ax.set_xticks(range(8))
                ax.set_yticks(range(8))
                ax.tick_params(labelsize=7, colors=MUTED, length=0)
                ax.set_title(f"{c.id} · {name}" if i == 0 else name, fontsize=8, color=TEXT)
                if j == n - 1:
                    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(
                        labelsize=7, colors=MUTED
                    )
            for u in range(8):
                for v in range(8):
                    if (u, v) != (0, 0):
                        ac_rows.append(
                            [
                                c.id,
                                u,
                                v,
                                round(float(real[u, v]), 6),
                                round(float(fake[u, v]), 6),
                                round(float(fake[u, v] - real[u, v]), 6),
                            ]
                        )
        fig.suptitle(
            f"Mean log(|AC| + 1) per 8\u00d78 coefficient, {r}\u00d7{r} faces "
            f"({split} split; u = row, v = column; DC blank)",
            fontsize=9,
            color=TEXT,
        )
        fig.tight_layout()
        png = out_dir / f"dct_ac_r{r}.png"
        fig.savefig(png, dpi=150, facecolor="white")
        plt.close(fig)
        csv_path = png.with_suffix(".csv")
        _write_csv(csv_path, ["condition", "u", "v", "real", "fake", "fake_minus_real"], ac_rows)
        written += [png, csv_path]
    return written
