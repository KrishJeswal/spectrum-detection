import base64
import io
from html import escape

import numpy as np
from PIL import Image

from spectrum.viz.style import TIMES

DEMO_ANCHOR = "sd-demo"
# Relative, so the link also works under a path prefix (e.g. behind a proxy).
DEMO_PATH = "demo"
BLOCK = 8


def dct_basis_mosaic(gap: int = 1) -> np.ndarray:
    """The 64 basis patterns of the 8x8 DCT-II (row u, column v), each scaled to 0..255 and
    separated by `gap` black pixels."""
    n = np.arange(BLOCK)
    cos = np.cos((2 * n[None, :] + 1) * n[:, None] * np.pi / (2 * BLOCK))
    size = BLOCK * BLOCK + (BLOCK + 1) * gap
    out = np.zeros((size, size), dtype=np.uint8)
    for u in range(BLOCK):
        for v in range(BLOCK):
            basis = np.outer(cos[u], cos[v])
            span = basis.max() - basis.min()
            tile = np.full_like(basis, 0.5) if span == 0 else (basis - basis.min()) / span
            # Map onto the page's neutral greys (#1f1f1f .. #fafafa) so the DC tile isn't white.
            grey = np.round(31 + tile * (250 - 31)).astype(np.uint8)
            y, x = gap + u * (BLOCK + gap), gap + v * (BLOCK + gap)
            out[y : y + BLOCK, x : x + BLOCK] = grey
    return out


def _png_data_uri(pixels: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


STEPS = (
    (
        "Crop",
        "Your upload is cropped to its centre square and, if larger, resized to 256 px, "
        "the size of the training faces.",
    ),
    (
        "Degrade",
        "It is downsampled to 32, 64 or 128 px and saved as JPEG at the quality you pick, "
        "with the same code that built the dataset.",
    ),
    ("Describe", "DCT and CLIP features are computed from the degraded face."),
    (
        "Score",
        "The classifier trained for that resolution and quality gives the probability "
        "that the face is fake.",
    ),
)


def landing_html(
    test_auc: tuple[float, float] | None = None, xtest_auc: tuple[float, float] | None = None
) -> str:
    """The four full-viewport landing sections. AUC ranges come from the exported classifiers so
    the page never states a number the models don't have."""
    mosaic = _png_data_uri(dct_basis_mosaic())
    steps = "".join(
        f'<li><span class="sd-step-n">{i}</span><div><h3>{escape(name)}</h3>'
        f"<p>{escape(text)}</p></div></li>"
        for i, (name, text) in enumerate(STEPS, start=1)
    )
    results = ""
    if test_auc is not None and xtest_auc is not None:
        results = (
            '<div class="sd-results">'
            f'<div><span class="sd-num">{test_auc[0]:.2f}&ndash;{test_auc[1]:.2f}</span>'
            '<span class="sd-cap">AUC on held-out faces from the training dataset</span></div>'
            f'<div><span class="sd-num">{xtest_auc[0]:.2f}&ndash;{xtest_auc[1]:.2f}</span>'
            '<span class="sd-cap">AUC on a different dataset (FFHQ / StyleGAN)</span></div>'
            "</div>"
        )
    return f"""
<div class="sd-landing">
  <section class="sd-sec sd-hero-sec" aria-labelledby="sd-title">
    <div class="sd-hero-text">
      <h1 id="sd-title">Spectrum Detection</h1>
      <p class="sd-lede">Low-resolution deepfake face detection using multi-scale DCT and
      Vision Transformers</p>
      <a class="sd-link" href="{DEMO_PATH}">Go to the demo</a>
    </div>
    <figure class="sd-mosaic">
      <img src="{mosaic}" alt="The 64 basis patterns of the 8 by 8 discrete cosine transform,
        from flat in the top-left corner to a fine checkerboard in the bottom-right">
      <figcaption>The 64 patterns of the 8{TIMES}8 DCT. Every block of an image is a weighted
      sum of them.</figcaption>
    </figure>
  </section>

  <section class="sd-sec" aria-labelledby="sd-two">
    <p class="sd-eyebrow">DCT + ViT</p>
    <h2 id="sd-two">Two ways of looking at a face</h2>
    <div class="sd-cols">
      <div>
        <p class="sd-tag">Multi-scale DCT <span>442 features</span></p>
        <p>Splits the face into 8{TIMES}8 blocks at several scales and measures how much
        energy sits at each frequency. Generators leave traces there; downsampling and
        compression erase many of them.</p>
      </div>
      <div>
        <p class="sd-tag">Vision Transformer <span>768 features</span></p>
        <p>A frozen CLIP ViT-B/16 turns the whole face into one embedding. It responds to
        shape, texture and lighting rather than to individual frequencies.</p>
      </div>
    </div>
    <p class="sd-foot">The detector joins both, 1,210 features, and fits one logistic
    regression for each resolution and JPEG quality. CLIP does almost all of the work: adding
    the DCT features changes test AUC by at most about 0.003.</p>
  </section>

  <section class="sd-sec" aria-labelledby="sd-how">
    <p class="sd-eyebrow">How it works</p>
    <h2 id="sd-how">From upload to score</h2>
    <ol class="sd-steps">{steps}</ol>
    {results}
  </section>

  <section class="sd-sec sd-cta-sec" aria-labelledby="sd-try">
    <h2 id="sd-try">Try it on a face</h2>
    <p class="sd-lede">Upload a face crop, pick a resolution and JPEG quality, and see what
    the detector still finds.</p>
    <a class="sd-button" href="{DEMO_PATH}">Open the demo</a>
    <p class="sd-small">Runs on CPU. The first analysis loads the CLIP weights and takes
    longer.</p>
  </section>
</div>"""
