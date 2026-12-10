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
from spectrum.viz.style import TIMES

SOURCE_SIZE = 256
RESOLUTIONS = (32, 64, 128)
QUALITIES = ("none", "90", "75", "50")
# Neutral palette on a forced black page; series differ by shade and line style.
BG, PANEL, LINE, MUTED, TEXT, WHITE = (
    "#000000",
    "#0d0d0d",
    "#262626",
    "#8a8a8a",
    "#e5e5e5",
    "#fafafa",
)
REAL_INK, FAKE_INK = "#8a8a8a", "#cfcfcf"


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
    verdict = "Leans fake" if result["verdict"] == "fake" else "Leans real"
    xtest = result.get("xtest_auc")
    meta = f"DCT-only logistic regression \u00b7 {cond} \u00b7 test AUC {result['test_auc']:.2f}"
    if xtest is not None:
        meta += f" \u00b7 cross-dataset AUC {xtest:.2f}"
    return f"""
<div class="sd-card">
  <div class="sd-label">Fake probability</div>
  <div class="sd-row"><span class="sd-big">{pct}%</span><span class="sd-pill">{verdict}</span></div>
  <div class="sd-meter">
    <div class="sd-fill" style="width:{pct}%"></div>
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
    '<div class="sd-empty">Choose an image and press Analyse.</div></div>'
)


def _condition(resolution: str, quality: str) -> Condition:
    return Condition(int(resolution), None if quality == "none" else int(quality))


def preview_image(image: Image.Image | None, resolution: str, quality: str) -> Image.Image | None:
    if image is None:
        return None
    cond = _condition(resolution, quality)
    square = to_square_source(image, SOURCE_SIZE)
    if square.width < cond.resolution:
        return None
    small = degrade(square, cond)
    return Image.fromarray(small).resize((256, 256), Image.Resampling.NEAREST)


def _axes_style(ax) -> None:
    ax.set_facecolor("none")
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(LINE)
    ax.grid(color=LINE, linewidth=0.6)
    ax.set_axisbelow(True)


def radial_figure(result: dict[str, Any]):
    from matplotlib.figure import Figure

    ref, bins = result["reference"], np.arange(64)
    fig = Figure(figsize=(7.2, 3.4))
    fig.patch.set_alpha(0)
    ax = fig.add_subplot()
    series = (
        ("real", REAL_INK, "-", "Real, training mean"),
        ("fake", FAKE_INK, "--", "Fake, training mean"),
    )
    for key, color, style, name in series:
        m, s = ref[f"{key}_mean"], ref[f"{key}_sd"]
        ax.fill_between(bins, m - s, m + s, color=color, alpha=0.07, linewidth=0)
        ax.plot(bins, m, color=color, linestyle=style, linewidth=1.4, label=name)
    ax.plot(bins, result["radial"], color=WHITE, linewidth=2.2, label="This image")
    ax.set_xlabel("frequency (radial bin, low \u2192 high)", fontsize=8, color=MUTED)
    ax.set_ylabel("log(|DCT| + 1)", fontsize=8, color=MUTED)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper right")
    ax.set_title("Radial DCT spectrum", fontsize=10, color=TEXT, loc="left", pad=12)
    _axes_style(ax)
    fig.tight_layout()
    return fig


def ac_figure(result: dict[str, Any]):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure

    greys = LinearSegmentedColormap.from_list("neutral", ["#1f1f1f", "#fafafa"]).with_extremes(
        bad=(0, 0, 0, 0)
    )
    ref = result["reference"]
    grids = (result["ac"], ref["ac_real"], ref["ac_fake"])
    lo = min(float(np.nanmin(g)) for g in grids)
    hi = max(float(np.nanmax(g)) for g in grids)
    fig = Figure(figsize=(7.2, 2.7))
    fig.patch.set_alpha(0)
    axes = fig.subplots(1, 3)
    images = []
    names = ("This image", "Real, training mean", "Fake, training mean")
    for ax, g, name in zip(axes, grids, names, strict=True):
        images.append(ax.imshow(g, cmap=greys, vmin=lo, vmax=hi))
        ax.set_title(name, fontsize=9, color=TEXT, pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    cb = fig.colorbar(images[-1], ax=list(axes), fraction=0.025, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7, colors=MUTED, length=0)
    cb.set_label("log(|AC| + 1)", fontsize=7, color=MUTED)
    fig.suptitle("8x8 DCT coefficients", fontsize=10, color=TEXT, x=0.02, ha="left")
    return fig


CSS = """
.gradio-container { max-width: 880px !important; margin: 0 auto !important;
  padding-top: 0 !important; padding-bottom: 72px !important; }
#sd-hero { min-height: 100vh; justify-content: center; gap: 28px !important; }
footer { display: none !important; }
#sd-main { gap: 28px !important; }
#sd-header { text-align: center; }
#sd-header { padding: 2vh 0 1vh; }
#sd-header h1 { font-size: 2.3rem; font-weight: 600; letter-spacing: -0.02em; margin: 0 0 10px; }
#sd-header p { margin: 0; color: var(--body-text-color-subdued); font-size: 1.05rem; }
#sd-settings label span { font-size: 1rem; }
#sd-settings .wrap label { padding: 9px 14px !important; }
#sd-settings .wrap { flex-wrap: nowrap !important; }
.sd-section { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.12em;
  color: var(--body-text-color-subdued); margin: 0 0 -16px 2px; }
#sd-score, #sd-score > div { padding: 0 !important; margin: 0 !important; }
.sd-card { border: 1px solid var(--border-color-primary); border-radius: 14px; padding: 26px 28px;
  background: var(--block-background-fill); }
.sd-label { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.12em;
  color: var(--body-text-color-subdued); }
.sd-row { display: flex; align-items: center; gap: 16px; margin: 8px 0 18px; }
.sd-big { font-size: 3.4rem; font-weight: 650; line-height: 1; font-variant-numeric: tabular-nums; }
.sd-pill { border: 1px solid var(--border-color-primary); border-radius: 999px; padding: 4px 14px;
  font-size: 0.85rem; color: var(--body-text-color); }
.sd-meter { position: relative; height: 6px; border-radius: 999px; background: #262626; }
.sd-fill { height: 100%; border-radius: 999px; background: #e5e5e5; }
.sd-thr { position: absolute; top: -5px; width: 2px; height: 16px; background: #737373; }
.sd-scale { display: flex; justify-content: space-between; font-size: 0.75rem;
  color: var(--body-text-color-subdued); margin-top: 8px; }
.sd-meta { margin-top: 18px; font-size: 0.85rem; }
.sd-note { margin-top: 6px; font-size: 0.78rem; color: var(--body-text-color-subdued); }
.sd-empty { margin-top: 10px; color: var(--body-text-color-subdued); }
"""


def _theme():
    from gradio.themes import Base

    neutral = {
        "body_background_fill": BG,
        "body_text_color": TEXT,
        "body_text_color_subdued": MUTED,
        "background_fill_primary": BG,
        "background_fill_secondary": PANEL,
        "block_background_fill": PANEL,
        "block_border_color": LINE,
        "block_label_background_fill": PANEL,
        "block_label_text_color": MUTED,
        "block_title_text_color": MUTED,
        "border_color_primary": LINE,
        "input_background_fill": PANEL,
        "input_border_color": LINE,
        "checkbox_background_color": BG,
        "checkbox_border_color": "#525252",
        "checkbox_background_color_selected": WHITE,
        "checkbox_border_color_selected": WHITE,
        "checkbox_label_background_fill": PANEL,
        "checkbox_label_background_fill_selected": "#1f1f1f",
        "checkbox_label_border_color": LINE,
        "checkbox_label_border_color_selected": "#525252",
        "checkbox_label_text_color": TEXT,
        "checkbox_label_text_color_selected": WHITE,
        "button_primary_background_fill": WHITE,
        "button_primary_background_fill_hover": "#d4d4d4",
        "button_primary_text_color": BG,
        "button_primary_border_color": WHITE,
        "color_accent_soft": "#1f1f1f",
        "panel_background_fill": PANEL,
        "panel_border_color": LINE,
    }
    # Same values for light and dark mode, so the page is black regardless of the OS setting.
    return Base(primary_hue="neutral", neutral_hue="neutral", radius_size="lg").set(
        **neutral, **{f"{k}_dark": v for k, v in neutral.items()}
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
            raise gr.Error("Choose an image first.")
        try:
            result = analyse(image, _condition(resolution, quality), refs, scorer)
        except ValueError as e:
            raise gr.Error(str(e)) from None
        return score_card(result), radial_figure(result), ac_figure(result)

    with gr.Blocks(title="Spectrum \u00b7 deepfake check") as app, gr.Column(elem_id="sd-main"):
        with gr.Column(elem_id="sd-hero"):
            gr.HTML(
                '<div id="sd-header"><h1>Low-resolution deepfake check</h1>'
                "<p>How a face looks to multi-scale DCT frequency features after downsampling "
                "and JPEG compression.</p></div>"
            )
            image = gr.Image(
                type="pil", label="Face", sources=["upload", "clipboard"], height="56vh"
            )
            with gr.Row(elem_id="sd-settings"):
                resolution = gr.Radio(
                    [str(r) for r in RESOLUTIONS], value="64", label="Resolution (px)"
                )
                quality = gr.Radio(list(QUALITIES), value="75", label="JPEG quality")
        degraded = gr.Image(label="What the model sees", height=280, interactive=False)
        button = gr.Button("Analyse", variant="primary", size="lg")
        card = gr.HTML(EMPTY_CARD, padding=False, elem_id="sd-score")
        radial = gr.Plot(label="Radial DCT spectrum", show_label=False)
        ac = gr.Plot(label=f"8{TIMES}8 DCT coefficients", show_label=False)
        for trigger in (image.change, resolution.change, quality.change):
            trigger(preview_image, [image, resolution, quality], degraded)
        button.click(run, [image, resolution, quality], [card, radial, ac])
    return app
