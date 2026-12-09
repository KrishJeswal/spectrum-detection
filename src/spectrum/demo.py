import csv
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from spectrum.config import Condition
from spectrum.features.dct import DEFAULT_PARAMS, dct_features
from spectrum.imageops import degrade, to_square_source
from spectrum.viz.dct import FAKE, MINUS, MUTED, REAL, SEQ_BLUE, TEXT, TIMES, style_axes

SOURCE_SIZE = 256
RESOLUTIONS = (32, 64, 128)
QUALITIES = ("none", "90", "75", "50")


def load_references(figures_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    refs: dict[str, dict[str, Any]] = {}
    for r in RESOLUTIONS:
        radial, ac = figures_dir / f"dct_radial_r{r}.csv", figures_dir / f"dct_ac_r{r}.csv"
        if not radial.exists() or not ac.exists():
            raise FileNotFoundError(f"{radial} / {ac} missing; run `spectrum report dct` first")
        with radial.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ref = refs.setdefault(
                    row["condition"],
                    {k: np.zeros(64) for k in ("real_mean", "real_sd", "fake_mean", "fake_sd")},
                )
                for k in ("real_mean", "real_sd", "fake_mean", "fake_sd"):
                    ref[k][int(row["bin"])] = float(row[k])
        with ac.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ref = refs[row["condition"]]
                for k in ("real", "fake"):
                    grid = ref.setdefault(f"ac_{k}", np.full((8, 8), np.nan))
                    grid[int(row["u"]), int(row["v"])] = float(row[k])
    return refs


def analyse(
    image: Image.Image, cond: Condition, refs: dict[str, dict[str, np.ndarray]]
) -> dict[str, Any]:
    square = to_square_source(image, SOURCE_SIZE)
    if square.width < cond.resolution:
        raise ValueError(
            f"the face crop is {square.width}px; {cond.id} needs at least "
            f"{cond.resolution}px (no upsampling)"
        )
    degraded = degrade(square, cond)
    feats = dct_features(degraded)
    width = DEFAULT_PARAMS.block * DEFAULT_PARAMS.block - 1
    ac = np.full(DEFAULT_PARAMS.block**2, np.nan)
    ac[1:] = feats[:width]
    return {
        "condition": cond.id,
        "degraded": degraded,
        "features": feats,
        "radial": feats[DEFAULT_PARAMS.dim - DEFAULT_PARAMS.radial_bins :],
        "ac": ac.reshape(DEFAULT_PARAMS.block, DEFAULT_PARAMS.block),
        "reference": refs[cond.id],
        "matched_source": square.width == SOURCE_SIZE,
    }


def radial_figure(result: dict[str, Any]):
    from matplotlib.figure import Figure

    ref, bins = result["reference"], np.arange(64)
    fig = Figure(figsize=(7.2, 4.4))
    top, bottom = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [3, 1.2]})
    for key, color, name in (
        ("real", REAL, "Real (train mean)"),
        ("fake", FAKE, "Fake (train mean)"),
    ):
        m, s = ref[f"{key}_mean"], ref[f"{key}_sd"]
        top.fill_between(bins, m - s, m + s, color=color, alpha=0.12, linewidth=0)
        top.plot(bins, m, color=color, linewidth=2, label=name)
    top.plot(bins, result["radial"], color=TEXT, linewidth=2, label="This image")
    bottom.axhline(0, color=MUTED, linewidth=0.8)
    bottom.plot(
        bins,
        result["radial"] - ref["real_mean"],
        color=REAL,
        linewidth=1.5,
        label=f"image {MINUS} real",
    )
    bottom.plot(
        bins,
        result["radial"] - ref["fake_mean"],
        color=FAKE,
        linewidth=1.5,
        label=f"image {MINUS} fake",
    )
    top.set_ylabel("log(|DCT| + 1)", fontsize=8, color=MUTED)
    bottom.set_ylabel("difference", fontsize=8, color=MUTED)
    bottom.set_xlabel("radial bin (low → high frequency)", fontsize=8, color=MUTED)
    top.legend(frameon=False, fontsize=8)
    bottom.legend(frameon=False, fontsize=7, ncols=2)
    for ax in (top, bottom):
        style_axes(ax)
    top.set_title(
        f"Radial DCT spectrum · {result['condition']} (bands: train ± 1 SD)", fontsize=9, color=TEXT
    )
    fig.tight_layout()
    return fig


def ac_figure(result: dict[str, Any]):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure

    seq = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE).with_extremes(bad="#f5f5f5")
    ref = result["reference"]
    grids = (result["ac"], ref["ac_real"], ref["ac_fake"])
    lo = min(float(np.nanmin(g)) for g in grids)
    hi = max(float(np.nanmax(g)) for g in grids)
    fig = Figure(figsize=(7.6, 2.9))
    axes = fig.subplots(1, 3)
    images = []
    for ax, g, name in zip(
        axes, grids, ("This image", "Real (train mean)", "Fake (train mean)"), strict=True
    ):
        images.append(ax.imshow(g, cmap=seq, vmin=lo, vmax=hi))
        ax.set_title(name, fontsize=8, color=TEXT)
        ax.set_xticks(range(8))
        ax.set_yticks(range(8))
        ax.tick_params(labelsize=7, colors=MUTED, length=0)
    cb = fig.colorbar(images[-1], ax=list(axes), fraction=0.025, pad=0.02)
    cb.ax.tick_params(labelsize=7, colors=MUTED)
    fig.suptitle(
        f"Mean log(|AC| + 1) per 8{TIMES}8 coefficient (full-resolution scale; DC blank)",
        fontsize=9,
        color=TEXT,
    )
    return fig


NOTE = (
    "**Fake score: not available yet.** The classifiers are trained and evaluated in phase 04 "
    "(validation-tuned heads, 3 seeds, bootstrap CIs). This preview shows only what the DCT branch "
    "sees: the degraded face and its frequency profile against the real/fake training averages. "
    "A visual difference here is not a detection."
)


def build_app(figures_dir: Path):
    import gradio as gr

    refs = load_references(figures_dir)

    def run(image: Image.Image | None, resolution: str, quality: str):
        if image is None:
            raise gr.Error("Upload a face crop first.")
        cond = Condition(int(resolution), None if quality == "none" else int(quality))
        try:
            result = analyse(image, cond, refs)
        except ValueError as e:
            raise gr.Error(str(e)) from None
        shown = Image.fromarray(result["degraded"]).resize((256, 256), Image.Resampling.NEAREST)
        source = (
            "matched to the 256 px training sources"
            if result["matched_source"]
            else (
                "smaller than 256 px, degraded directly (not matched to the training source size)"
            )
        )
        side = result["degraded"].shape[0]
        info = f"{cond.id}: {side}{TIMES}{side} px, {source}."
        return shown, radial_figure(result), ac_figure(result), info

    with gr.Blocks(title="Spectrum-Detection · DCT preview") as app:
        gr.Markdown(
            "# Low-resolution deepfake detection · DCT branch preview\n"
            "Upload a face crop, choose a resolution and JPEG quality, and see how the image "
            "looks to the multi-scale DCT features."
        )
        with gr.Row():
            with gr.Column():
                image = gr.Image(
                    type="pil",
                    label="Face crop (centre-cropped to a square)",
                    sources=["upload", "clipboard"],
                )
                resolution = gr.Radio(
                    [str(r) for r in RESOLUTIONS], value="64", label="Resolution (px)"
                )
                quality = gr.Radio(list(QUALITIES), value="75", label="JPEG quality")
                button = gr.Button("Analyse", variant="primary")
                gr.Markdown(NOTE)
            with gr.Column():
                degraded = gr.Image(label="Degraded face (nearest-neighbour upscaled for display)")
                info = gr.Markdown()
        radial = gr.Plot(label="Radial DCT spectrum")
        ac = gr.Plot(label=f"8{TIMES}8 AC coefficient map")
        button.click(run, [image, resolution, quality], [degraded, radial, ac, info])
    return app
