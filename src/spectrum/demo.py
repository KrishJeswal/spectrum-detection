import csv
import threading
from html import escape
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from spectrum.config import Condition
from spectrum.features.dct import DEFAULT_PARAMS, dct_features
from spectrum.imageops import degrade, to_square_source
from spectrum.landing import DEMO_ANCHOR, DEMO_PATH, landing_html
from spectrum.scorer import FUSION_FEATURES, load_scorer, predict_proba
from spectrum.viz.style import TIMES

SOURCE_SIZE = 256
CARD_HEIGHT = "calc(56 * var(--sd-vh))"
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


def prepare_upload(image: Image.Image) -> Image.Image:
    """Undo EXIF rotation (phone photos) and flatten transparency onto white, so the pipeline's
    RGB conversion doesn't turn transparent pixels black."""
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        rgba = image.convert("RGBA")
        flat = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        image = Image.alpha_composite(flat, rgba)
    return image.convert("RGB")


class ClipEmbedder:
    """CLIP ViT-B/16 pre-logits embedding of a degraded face, exactly as `features vit` computes
    it (to_vit_input, then the model's own normalisation). Loads the weights on first use."""

    def __init__(self, device: str = "cpu", pretrained: bool = True) -> None:
        self.device, self.pretrained = device, pretrained
        self._model: Any = None
        self._lock = threading.Lock()

    def warm(self) -> None:
        """Load the weights now (the Space calls this in a background thread at startup, so the
        first visitor doesn't wait for the download)."""
        from spectrum.features.vit import load_model

        with self._lock:
            if self._model is None:
                self._model = load_model("clip", self.device, pretrained=self.pretrained)

    def __call__(self, degraded: np.ndarray) -> np.ndarray:
        from spectrum.features.vit import embed
        from spectrum.imageops import to_vit_input

        self.warm()
        model, mean, std, _ = self._model
        return embed(model, to_vit_input(degraded)[None], mean, std, self.device)[0]


def analyse(
    image: Image.Image,
    cond: Condition,
    refs: dict[str, dict[str, np.ndarray]],
    scorer: dict[str, Any] | None = None,
    embedder: Any = None,
) -> dict[str, Any]:
    """The demo's prediction: degrade the face to `cond`, compute its DCT features (and CLIP
    features for the fusion scorer), and score it with that condition's classifier."""
    square = to_square_source(prepare_upload(image), SOURCE_SIZE)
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
        x = feats
        if scorer is not None and scorer.get("features") == FUSION_FEATURES:
            if embedder is None:
                raise ValueError("the dct+clip scorer needs CLIP features; pass an embedder")
            x = np.concatenate([feats, np.asarray(embedder(degraded), dtype=np.float64)])
        score = predict_proba(entry, x)
        result.update(
            model=(scorer or {}).get("model"),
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
            '<div class="sd-empty">No score: the classifier file is missing '
            "(run <code>spectrum demo export</code>).</div></div>"
        )
    pct = round(result["score"] * 100)
    verdict = "Leans fake" if result["verdict"] == "fake" else "Leans real"
    xtest = result.get("xtest_auc")
    fusion = result.get("model") == "dct+clip-logistic-regression"
    name = "DCT + CLIP logistic regression" if fusion else "DCT-only logistic regression"
    meta = f"{name} \u00b7 {cond} \u00b7 test AUC {result['test_auc']:.2f}"
    if xtest is not None:
        meta += f" \u00b7 cross-dataset AUC {xtest:.2f}"
    note = (
        "Trained and tested on one face-swap dataset (test AUC above). On a different dataset "
        "most real faces were scored fake, so a score on your own photo means little."
        if fusion
        else "Preliminary: one seed, no confidence intervals, DCT features only."
    )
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
  <div class="sd-note">{note}</div>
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
    square = to_square_source(prepare_upload(image), SOURCE_SIZE)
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
    fig = Figure(figsize=(8.4, 3.8))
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
    fig = Figure(figsize=(8.4, 3.0))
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


FAVICON = Path(__file__).with_name("favicon.png")

# Hugging Face shows the app in an iframe that grows to fit its content, so anything sized in vh
# grows with it without end. Embedded pages use a fixed height unit instead.
HEAD = """<script>
if (window.self !== window.top) document.documentElement.classList.add("sd-embedded");
</script>"""

CSS = """
:root { --sd-vh: 1vh; }
:root.sd-embedded { --sd-vh: 7.2px; }
.gradio-container { max-width: none !important; margin: 0 !important; padding: 0 !important; }
footer { display: none !important; }
/* The pages link to each other themselves; gr.Navbar(visible=False) doesn't hide Gradio's page
   navbar in 6.32, so it is hidden here. */
.nav-holder { display: none !important; }
html { scroll-behavior: smooth; }
@media (prefers-reduced-motion: reduce) { html { scroll-behavior: auto; } }
#sd-main { gap: 0 !important; }
#sd-landing, #sd-landing > div { padding: 0 !important; margin: 0 !important; }
.sd-sec { min-height: calc(100 * var(--sd-vh)); box-sizing: border-box; max-width: 1040px;
  margin: 0 auto; padding: calc(12 * var(--sd-vh)) 24px; display: flex; flex-direction: column;
  justify-content: center; }
.sd-sec + .sd-sec { border-top: 1px solid #1a1a1a; }
.sd-landing h1 { font-size: clamp(2.6rem, 7vw, 5.2rem); font-weight: 600; line-height: 1;
  letter-spacing: -0.045em; margin: 0 0 22px; color: #fafafa; }
.sd-landing h2 { font-size: clamp(1.9rem, 4vw, 2.9rem); font-weight: 600; line-height: 1.08;
  letter-spacing: -0.03em; margin: 0 0 40px; color: #fafafa; }
.sd-landing h3 { font-size: 1.05rem; font-weight: 600; margin: 0 0 6px; color: #fafafa; }
.sd-landing p { margin: 0; color: #a3a3a3; font-size: 1.02rem; line-height: 1.6; max-width: 62ch; }
.sd-landing .sd-lede { font-size: clamp(1.05rem, 1.8vw, 1.3rem); color: #d4d4d4; max-width: 34ch; }
.sd-eyebrow, .sd-tag, .sd-step-n, .sd-cap, .sd-small, .sd-mosaic figcaption {
  font-family: var(--font-mono); }
.sd-landing .sd-eyebrow { font-size: 0.75rem; letter-spacing: 0.14em; text-transform: uppercase;
  color: #8a8a8a; margin-bottom: 18px; }
.sd-hero-sec { display: grid; grid-template-columns: 1.15fr 1fr; align-items: center;
  gap: clamp(32px, 6vw, 88px); }
.sd-mosaic { margin: 0; }
.sd-mosaic img { width: 100%; max-width: 440px; aspect-ratio: 1; image-rendering: pixelated;
  display: block; border-radius: 4px; }
.sd-mosaic figcaption { margin-top: 14px; font-size: 0.75rem; line-height: 1.5; color: #8a8a8a;
  max-width: 440px; }
.sd-link { display: inline-block; margin-top: 36px; color: #e5e5e5 !important;
  text-decoration: none; border-bottom: 1px solid #525252; padding-bottom: 3px; }
.sd-link:hover { border-color: #fafafa; }
.sd-cols { display: grid; grid-template-columns: 1fr 1fr; gap: clamp(24px, 5vw, 72px); }
.sd-cols > div { border-top: 1px solid #262626; padding-top: 22px; }
.sd-landing .sd-tag { color: #fafafa; font-size: 0.85rem; margin-bottom: 12px; }
.sd-tag span { color: #8a8a8a; margin-left: 10px; }
.sd-landing .sd-foot { margin-top: 48px; color: #d4d4d4; max-width: none; }
.sd-steps { list-style: none; margin: 0; padding: 0; display: grid;
  grid-template-columns: repeat(4, 1fr); gap: 28px; }
.sd-steps li { display: flex; flex-direction: column; gap: 14px; margin: 0; padding: 0; }
.sd-step-n { font-size: 0.8rem; color: #8a8a8a; border: 1px solid #333; border-radius: 999px;
  width: 30px; height: 30px; display: inline-flex; align-items: center; justify-content: center; }
.sd-landing .sd-steps p { font-size: 0.95rem; }
.sd-results { display: flex; justify-content: center; gap: clamp(32px, 8vw, 120px);
  flex-wrap: wrap; margin-top: 64px; padding: 32px 28px; border: 1px solid #262626;
  border-radius: 14px; background: #0d0d0d; text-align: center; }
.sd-results > div { display: flex; flex-direction: column; align-items: center; gap: 8px; }
.sd-num { font-size: 2.1rem; font-weight: 600; letter-spacing: -0.02em; color: #fafafa;
  font-variant-numeric: tabular-nums; }
.sd-cap { font-size: 0.75rem; color: #8a8a8a; max-width: 30ch; }
.sd-cta-sec { align-items: flex-start; }
.sd-button { margin-top: 36px; display: inline-block; background: #fafafa; color: #000 !important;
  text-decoration: none; font-weight: 600; padding: 14px 26px; border-radius: 999px; }
.sd-button:hover { background: #d4d4d4; }
.sd-landing .sd-small { margin-top: 18px; font-size: 0.75rem; color: #8a8a8a; }
.sd-link:focus-visible, .sd-button:focus-visible { outline: 2px solid #fafafa;
  outline-offset: 4px; }
#sd-demo { max-width: 1120px; margin: 0 auto; padding: 0 24px 80px;
  min-height: calc(100 * var(--sd-vh)); box-sizing: border-box; gap: 28px !important; }
#sd-top { display: flex; justify-content: space-between; align-items: center;
  padding: 22px 0; margin-bottom: calc(4 * var(--sd-vh)); border-bottom: 1px solid #262626;
  font-family: var(--font-mono); font-size: 0.8rem; }
#sd-top a { color: #e5e5e5 !important; text-decoration: none; }
#sd-top a:hover { color: #fafafa !important; text-decoration: underline; }
#sd-top a:focus-visible { outline: 2px solid #fafafa; outline-offset: 4px; }
#sd-top span { color: #8a8a8a; letter-spacing: 0.14em; text-transform: uppercase; }
#sd-demo .html-container { padding: 0 !important; }
#sd-header h2 { font-size: 2rem; font-weight: 600; letter-spacing: -0.03em; margin: 0 0 10px; }
#sd-header p { margin: 0; color: var(--body-text-color-subdued); font-size: 1rem; }
#sd-pair { gap: 16px !important; }
#sd-pair > * { flex: 1 1 260px !important; }
#sd-settings label span { font-size: 1rem; }
#sd-settings .wrap label { padding: 9px 14px !important; }
#sd-settings .wrap { flex-wrap: nowrap !important; }
@media (max-width: 760px) {
  .sd-hero-sec, .sd-cols { grid-template-columns: 1fr; }
  .sd-steps { grid-template-columns: 1fr 1fr; }
  .sd-sec { padding: calc(10 * var(--sd-vh)) 16px; }
  #sd-demo { padding: 0 16px 56px; }
  #sd-settings .wrap { flex-wrap: wrap !important; }
}
.sd-section { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.12em;
  color: var(--body-text-color-subdued); margin: 0 0 -16px 2px; }
#sd-score, #sd-score > div { padding: 0 !important; margin: 0 !important; }
.sd-card { border: 1px solid var(--border-color-primary); border-radius: 14px; padding: 32px 36px;
  background: var(--block-background-fill); }
.sd-label { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.12em;
  color: var(--body-text-color-subdued); }
.sd-row { display: flex; align-items: center; gap: 16px; margin: 8px 0 18px; }
.sd-big { font-size: 3.4rem; font-weight: 650; line-height: 1; font-variant-numeric: tabular-nums; }
.sd-pill { border: 1px solid var(--border-color-primary); border-radius: 999px; padding: 4px 14px;
  font-size: 0.85rem; color: var(--body-text-color); }
.sd-meter { position: relative; height: 6px; border-radius: 999px; background: #262626; }
.sd-fill { height: 100%; border-radius: 999px; background: #e5e5e5; }
.sd-thr { position: absolute; top: -5px; width: 2px; height: 16px; background: #8a8a8a; }
.sd-scale { display: flex; justify-content: space-between; font-size: 0.75rem;
  color: var(--body-text-color-subdued); margin-top: 8px; }
.sd-meta { margin-top: 18px; font-size: 0.85rem; }
.sd-note { margin-top: 6px; font-size: 0.78rem; color: var(--body-text-color-subdued); }
.sd-empty { margin-top: 10px; color: var(--body-text-color-subdued); }
"""


def _theme():
    from gradio.themes import Base, GoogleFont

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
    return Base(
        primary_hue="neutral",
        neutral_hue="neutral",
        radius_size="lg",
        font=[GoogleFont("Geist"), "ui-sans-serif", "system-ui", "sans-serif"],
        font_mono=[GoogleFont("Geist Mono"), "ui-monospace", "monospace"],
    ).set(**neutral, **{f"{k}_dark": v for k, v in neutral.items()})


def launch(app, **kwargs: Any) -> None:
    # Gradio 6 takes theme and css at launch time, not in the Blocks constructor.
    # Spaces turn SSR on by default, and its client-side router breaks the landing page's links to
    # the demo: the URL changes but the page doesn't.
    app.launch(theme=_theme(), css=CSS, head=HEAD, ssr_mode=False, favicon_path=FAVICON, **kwargs)


def default_scorer_path(figures_dir: Path) -> Path:
    demo = figures_dir.parent / "demo"
    fusion = demo / "fusion_scorer.json"
    return fusion if fusion.exists() else demo / "dct_scorer.json"


def build_app(figures_dir: Path, scorer_path: Path | None = None, embedder: Any = None):
    import gradio as gr

    refs = load_references(figures_dir)
    scorer = load_scorer(scorer_path or default_scorer_path(figures_dir))
    embedder = embedder or ClipEmbedder()

    def run(image: Image.Image | None, resolution: str, quality: str):
        if image is None:
            raise gr.Error("Choose an image first.")
        try:
            result = analyse(image, _condition(resolution, quality), refs, scorer, embedder)
        except ValueError as e:
            raise gr.Error(str(e)) from None
        except OSError as e:
            raise gr.Error(f"Couldn't load the CLIP weights: {e}") from None
        return score_card(result), radial_figure(result), ac_figure(result)

    entries = list((scorer or {}).get("conditions", {}).values())
    ranges = [
        (min(e[k] for e in entries), max(e[k] for e in entries)) if entries else None
        for k in ("test_auc", "xtest_auc")
    ]
    with gr.Blocks(title="Spectrum Detection") as app:
        gr.HTML(landing_html(*ranges), padding=False, elem_id="sd-landing")
    with app.route("Demo", f"/{DEMO_PATH}"), gr.Column(elem_id="sd-main"):
        with gr.Column(elem_id=DEMO_ANCHOR):
            gr.HTML(
                '<nav id="sd-top"><a href="./" aria-label="Back to the Spectrum Detection '
                'home page">&larr; Spectrum Detection</a><span>Demo</span></nav>'
                '<div id="sd-header"><h2>Check a face</h2>'
                "<p>Upload a photo cropped to one face; a non-square upload is cropped to its "
                "centre square. <em>What the model sees</em> is exactly what the classifier for "
                "the chosen resolution and JPEG quality receives.</p></div>",
                padding=False,
            )
            with gr.Row(elem_id="sd-pair", equal_height=True):
                image = gr.Image(
                    type="pil",
                    # None keeps the alpha channel so prepare_upload can flatten it onto white;
                    # Gradio's default "RGB" would turn transparent pixels black first.
                    image_mode=None,
                    label="Face",
                    sources=["upload", "clipboard"],
                    height=CARD_HEIGHT,
                    min_width=260,
                )
                degraded = gr.Image(
                    label="What the model sees",
                    height=CARD_HEIGHT,
                    interactive=False,
                    min_width=260,
                )
            with gr.Row(elem_id="sd-settings"):
                resolution = gr.Radio(
                    [str(r) for r in RESOLUTIONS], value="64", label="Resolution (px)"
                )
                quality = gr.Radio(list(QUALITIES), value="75", label="JPEG quality")
            button = gr.Button("Analyse", variant="primary", size="lg")
            card = gr.HTML(EMPTY_CARD, padding=False, elem_id="sd-score")
            radial = gr.Plot(label="Radial DCT spectrum", show_label=False)
            ac = gr.Plot(label=f"8{TIMES}8 DCT coefficients", show_label=False)
        for trigger in (image.change, resolution.change, quality.change):
            trigger(preview_image, [image, resolution, quality], degraded)
        button.click(run, [image, resolution, quality], [card, radial, ac])
    return app
