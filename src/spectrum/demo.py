import csv
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from spectrum.config import Condition
from spectrum.features.dct import DEFAULT_PARAMS, dct_features
from spectrum.imageops import degrade, to_square_source
from spectrum.scorer import load_scorer, predict_proba
from spectrum.viz.dct import FAKE, REAL, SEQ_BLUE, TIMES

SOURCE_SIZE = 256
RESOLUTIONS = (32, 64, 128)
QUALITIES = ("none", "90", "75", "50")
# Mid-grey inks read on both light and dark page backgrounds (figures are transparent).
INK, SUBTLE, RULE = "#6b7280", "#9ca3af", "#9ca3af"


def load_references(figures_dir: Path) -> dict[str, dict[str, np.ndarray]]:
    refs: dict[str, dict[str, Any]] = {}
    keys = ("real_mean", "real_sd", "fake_mean", "fake_sd")
    for r in RESOLUTIONS:
        radial, ac = figures_dir / f"dct_radial_r{r}.csv", figures_dir / f"dct_ac_r{r}.csv"
        if not radial.exists() or not ac.exists():
            raise FileNotFoundError(f"{radial} / {ac} missing; run `spectrum report dct` first")
        with radial.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ref = refs.setdefault(row["condition"], {k: np.zeros(64) for k in keys})
                for k in keys:
                    ref[k][int(row["bin"])] = float(row[k])
        with ac.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ref = refs[row["condition"]]
                for k in ("real", "fake"):
                    grid = ref.setdefault(f"ac_{k}", np.full((8, 8), np.nan))
                    grid[int(row["u"]), int(row["v"])] = float(row[k])
    return refs


def analyse(
    image: Image.Image,
    cond: Condition,
    refs: dict[str, dict[str, np.ndarray]],
    scorer: dict[str, Any] | None = None,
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
    result: dict[str, Any] = {
        "condition": cond.id,
        "degraded": degraded,
        "features": feats,
        "radial": feats[DEFAULT_PARAMS.dim - DEFAULT_PARAMS.radial_bins :],
        "ac": ac.reshape(DEFAULT_PARAMS.block, DEFAULT_PARAMS.block),
        "reference": refs[cond.id],
        "matched_source": square.width == SOURCE_SIZE,
        "score": None,
    }
    entry = (scorer or {}).get("conditions", {}).get(cond.id)
    if entry is not None:
        score = predict_proba(entry, feats)
        result.update(
            score=score,
            verdict="fake" if score >= entry["threshold"] else "real",
            threshold=entry["threshold"],
            test_auc=entry["test_auc"],
            xtest_auc=entry.get("xtest_auc"),
        )
    return result


def score_card(result: dict[str, Any]) -> str:
    cond = escape(result["condition"])
    if result["score"] is None:
        return (
            '<div class="sd-card"><div class="sd-label">Fake probability</div>'
            '<div class="sd-empty">No score: the DCT scorer file is missing '
            "(run <code>spectrum demo train-dct</code>).</div></div>"
        )
    pct = round(result["score"] * 100)
    fake = result["verdict"] == "fake"
    color = FAKE if fake else REAL
    xtest = result.get("xtest_auc")
    meta = f"DCT-only logistic regression · {cond} · test AUC {result['test_auc']:.2f}"
    if xtest is not None:
        meta += f" · cross-dataset AUC {xtest:.2f}"
    return f"""
<div class="sd-card">
  <div class="sd-label">Fake probability</div>
  <div class="sd-row">
    <span class="sd-big">{pct}%</span>
    <span class="sd-pill" style="color:{color};border-color:{color}">
      Leans {"fake" if fake else "real"}</span>
  </div>
  <div class="sd-meter">
    <div class="sd-fill" style="width:{pct}%;background:{color}"></div>
    <div class="sd-thr" style="left:{result["threshold"] * 100:.1f}%"
      title="decision threshold (chosen on validation)"></div>
  </div>
  <div class="sd-scale"><span>Real</span><span>Fake</span></div>
  <div class="sd-meta">{meta}</div>
  <div class="sd-note">Preliminary: one seed, no confidence intervals, DCT features only.
  The full evaluation (ViT, fusion, 3 seeds, bootstrap CIs) comes later.</div>
</div>"""


EMPTY_CARD = (
    '<div class="sd-card"><div class="sd-label">Fake probability</div>'
    '<div class="sd-empty">Upload a face, choose a condition and press Analyse.</div></div>'
)


def _axes_style(ax) -> None:
    ax.set_facecolor("none")
    ax.tick_params(colors=INK, labelsize=8, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(RULE)
        ax.spines[side].set_alpha(0.5)
    ax.grid(color=RULE, alpha=0.25, linewidth=0.6)
    ax.set_axisbelow(True)


def radial_figure(result: dict[str, Any]):
    from matplotlib.figure import Figure

    ref, bins = result["reference"], np.arange(64)
    fig = Figure(figsize=(7.4, 3.3))
    fig.patch.set_alpha(0)
    ax = fig.add_subplot()
    for key, color, name in (
        ("real", REAL, "Real (training mean ± 1 SD)"),
        ("fake", FAKE, "Fake (training mean ± 1 SD)"),
    ):
        m, s = ref[f"{key}_mean"], ref[f"{key}_sd"]
        ax.fill_between(bins, m - s, m + s, color=color, alpha=0.10, linewidth=0)
        ax.plot(bins, m, color=color, linewidth=1.8, label=name)
    ax.plot(bins, result["radial"], color=INK, linewidth=2.2, label="This image")
    ax.set_xlabel("frequency (radial bin, low → high)", fontsize=8, color=INK)
    ax.set_ylabel("log(|DCT| + 1)", fontsize=8, color=INK)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper right")
    _axes_style(ax)
    fig.tight_layout()
    return fig


def ac_figure(result: dict[str, Any]):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure

    seq = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE).with_extremes(bad=(0, 0, 0, 0))
    ref = result["reference"]
    grids = (result["ac"], ref["ac_real"], ref["ac_fake"])
    lo = min(float(np.nanmin(g)) for g in grids)
    hi = max(float(np.nanmax(g)) for g in grids)
    fig = Figure(figsize=(7.4, 2.7))
    fig.patch.set_alpha(0)
    axes = fig.subplots(1, 3)
    images = []
    for ax, g, name in zip(
        axes, grids, ("This image", "Real (training mean)", "Fake (training mean)"), strict=True
    ):
        images.append(ax.imshow(g, cmap=seq, vmin=lo, vmax=hi))
        ax.set_title(name, fontsize=9, color=INK, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    cb = fig.colorbar(images[-1], ax=list(axes), fraction=0.025, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, colors=INK, length=0)
    cb.set_label("log(|AC| + 1)", fontsize=7, color=INK)
    return fig


CSS = """
.gradio-container { max-width: 1080px !important; margin: 0 auto !important; }
footer { display: none !important; }
#sd-score, #sd-score > div { padding: 0 !important; margin: 0 !important; }
#sd-header h1 { font-size: 1.55rem; font-weight: 650; margin: 0.2rem 0 0.15rem;
  letter-spacing: -0.01em; }
#sd-header p { margin: 0; color: var(--body-text-color-subdued); font-size: 0.95rem; }
.sd-card { border: 1px solid var(--border-color-primary); border-radius: 16px;
  padding: 22px 24px; background: var(--block-background-fill); }
.sd-label { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em;
  color: var(--body-text-color-subdued); }
.sd-row { display: flex; align-items: center; gap: 14px; margin: 6px 0 14px; }
.sd-big { font-size: 3.2rem; font-weight: 700; line-height: 1;
  font-variant-numeric: tabular-nums; }
.sd-pill { border: 1.5px solid; border-radius: 999px; padding: 3px 12px;
  font-size: 0.85rem; font-weight: 600; }
.sd-meter { position: relative; height: 8px; border-radius: 999px;
  background: var(--border-color-primary); }
.sd-fill { height: 100%; border-radius: 999px; }
.sd-thr { position: absolute; top: -4px; width: 2px; height: 16px;
  background: var(--body-text-color); opacity: 0.6; }
.sd-scale { display: flex; justify-content: space-between; font-size: 0.75rem;
  color: var(--body-text-color-subdued); margin-top: 6px; }
.sd-meta { margin-top: 14px; font-size: 0.85rem; }
.sd-note { margin-top: 6px; font-size: 0.78rem; color: var(--body-text-color-subdued); }
.sd-empty { margin-top: 10px; color: var(--body-text-color-subdued); }
"""

HOW = """
**What happens to your image**

1. Centre-cropped to a square and reduced to 256 px (the training source size).
2. Degraded exactly like the training data: box-downsampled to the chosen resolution, then
   JPEG-compressed at the chosen quality.
3. Described by 442 DCT features: 8x8 block-DCT statistics at three scales plus a 64-bin radial
   spectrum of the whole face.
4. Scored by a logistic regression trained on 20,000 faces for this exact condition.

The spectrum and coefficient views compare your image with the average real and fake training
face. A curve inside both bands is normal: no single image separates the classes by eye.
"""


def _theme():
    from gradio.themes import Base

    return Base(primary_hue="slate", neutral_hue="slate", radius_size="lg").set(
        button_primary_background_fill="#14213D",
        button_primary_background_fill_hover="#26355c",
        button_primary_text_color="#ffffff",
        button_primary_background_fill_dark="#e2e8f0",
        button_primary_background_fill_hover_dark="#cbd5e1",
        button_primary_text_color_dark="#14213D",
    )


def launch(app, **kwargs: Any) -> None:
    # Gradio 6 takes theme and css at launch time, not in the Blocks constructor.
    app.launch(theme=_theme(), css=CSS, **kwargs)


def build_app(figures_dir: Path, scorer_path: Path | None = None):
    import gradio as gr

    refs = load_references(figures_dir)
    scorer = load_scorer(scorer_path or figures_dir.parent / "demo" / "dct_scorer.json")

    def run(image: Image.Image | None, resolution: str, quality: str):
        if image is None:
            raise gr.Error("Upload a face first.")
        cond = Condition(int(resolution), None if quality == "none" else int(quality))
        try:
            result = analyse(image, cond, refs, scorer)
        except ValueError as e:
            raise gr.Error(str(e)) from None
        shown = Image.fromarray(result["degraded"]).resize((256, 256), Image.Resampling.NEAREST)
        return score_card(result), shown, radial_figure(result), ac_figure(result)

    with gr.Blocks(title="Spectrum · deepfake check") as app:
        gr.HTML(
            '<div id="sd-header"><h1>Low-resolution deepfake check</h1>'
            "<p>How a face looks to multi-scale DCT frequency features after downsampling and "
            "JPEG compression.</p></div>"
        )
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=300):
                image = gr.Image(
                    type="pil", label="Face", sources=["upload", "clipboard"], height=300
                )
                resolution = gr.Radio(
                    [str(r) for r in RESOLUTIONS], value="64", label="Resolution (px)"
                )
                quality = gr.Radio(list(QUALITIES), value="75", label="JPEG quality")
                button = gr.Button("Analyse", variant="primary", size="lg")
            with gr.Column(scale=6, min_width=320):
                card = gr.HTML(EMPTY_CARD, padding=False, elem_id="sd-score")
                degraded = gr.Image(label="What the model sees", height=230, interactive=False)
        with gr.Tabs():
            with gr.Tab("Spectrum"):
                radial = gr.Plot(show_label=False)
            with gr.Tab(f"8{TIMES}8 coefficients"):
                ac = gr.Plot(show_label=False)
            with gr.Tab("How it works"):
                gr.Markdown(HOW)
        button.click(run, [image, resolution, quality], [card, degraded, radial, ac])
    return app
