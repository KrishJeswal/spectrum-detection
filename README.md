# Spectrum-Detection

**[Live demo on Hugging Face Spaces](https://huggingface.co/spaces/Krishj210/spectrum-detection)** · [Project summary](SUMMARY.md) · [Full report](REPORT.md)

Low-resolution deepfake face detection with **multi-scale DCT frequency features** and **frozen Vision Transformer features**, evaluated across controlled resolution × JPEG-quality degradations.

Faces shared online are downsampled and recompressed, which destroys many of the pixel-level traces detectors rely on. This project asks whether cheap, interpretable DCT statistics still carry real-vs-fake signal at 32–128 px, and whether they add anything to frozen CLIP / ImageNet ViT features. The value is the evaluation: one shared pipeline, leakage-safe splits, an ablation over feature sets × classifier heads × 12 conditions, a cross-dataset test, and honest uncertainty (cluster-bootstrap CIs over 3 seeds).

> **Status (2026-12-10):** complete. The results and their analysis are in [`REPORT.md`](REPORT.md), and the [live demo](https://huggingface.co/spaces/Krishj210/spectrum-detection) scores faces with the evaluated DCT + CLIP model.

## Results in brief

Full numbers, figures, controls and caveats: [`REPORT.md`](REPORT.md) section 6 (its tables are recomputed from `results/` by `spectrum report check`).

- **In distribution, frozen CLIP is a strong detector:** held-out test AUC 0.851–0.979 across the 12 conditions, ahead of ImageNet ViT (0.824–0.916) and the DCT features alone (0.727–0.798).
- **Resolution matters more than JPEG quality:** at 128 px CLIP stays at 0.961–0.979 down to q50; at 32 px it falls to 0.851–0.860 at q50.
- **DCT adds little to CLIP:** with logistic regression, fusing them gains 0.0009–0.0032 AUC on test and 0.0038–0.0128 on the cross-dataset test where the pre-registered rule detects a gain; with an MLP head there is no detectable gain, and three cells across both heads are slightly worse. 1,000 bootstrap resamples are too few for any claim to pass a two-sided family-wise correction.
- **Cross-dataset generalisation is poor:** on FFHQ/StyleGAN every model falls to 0.514–0.699 AUC, and at the threshold chosen on validation most real FFHQ faces are classified as fake. The models learned the training dataset's characteristics, framing included.
- **Controls:** the shuffled-label control averages ≈ 0.5 in every condition but failed its pre-registered per-fit bound once (one fit of 120 at 0.6042); the evidence points to chance, not leakage.

## Pipeline

```
data/raw (Kaggle) ─► data build ─► manifest.parquet ─► data degrade ─► images/{cond}.npy
                     md5 dedup · pHash groups ·         BOX down to r, JPEG q
                     group split · balanced subsample   (one shared implementation)
                                                              │
                            ┌─────────────────────────────────┴───────────────┐
                            ▼                                                 ▼
                  features vit --model clip|imagenet                  features dct
                  frozen ViT-B/16, 768-d pre-logits CLS               442-d multi-scale DCT
                            └──────────────► features validate ◄───────────────┘
                                                    ▼
                eval run · eval controls · eval deltas ─► report plots / check ─► demo
```

**Conditions:** resolution r ∈ {32, 64, 128} × JPEG quality q ∈ {none, 90, 75, 50} = 12, e.g. `r64_q75`. Resize first (Pillow BOX, exact block means from the 256 px sources), then JPEG (libjpeg-turbo 3.2.0, 4:2:0 baseline), then decode. `none` means no *additional* compression; the sources are already JPEG.

## Data

| Role | Dataset | Used |
|---|---|---|
| Primary (train/val/test) | Kaggle [Deepfake and Real Images](https://www.kaggle.com/datasets/manjilkarki/deepfake-and-real-images) (OpenForensics face swaps, 256×256 JPEG) | official **Train** folder only |
| Cross-dataset test | Kaggle [140k Real and Fake Faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces) (FFHQ vs StyleGAN) | official **test** folder only |

The official Val/Test of the primary set contain perturbed copies of the same photos, with corruption shares that differ by class, so they aren't used. Splits come from official Train: exact duplicates are removed (md5), near-duplicates are grouped (64-bit pHash, Hamming ≤ 4, union-find), whole groups are assigned to train/val/test, and each split is sampled to exactly 50/50: **20k / 5k / 10k**, plus a balanced **10k xtest** from the 140k test folder. All randomness is a SHA-256 rank, so the manifest is byte-identical on every platform and numpy version. Labels: 0 = real, 1 = fake, always from folder names.

Datasets are downloaded by the pipeline and never committed; check each dataset's licence before redistributing anything derived from it.

## Features

**DCT branch (442-d, CPU)**: computed on the *native* degraded r×r face:
1. Luminance Y = 0.299 R + 0.587 G + 0.114 B (BT.601).
2. Pyramid (r, r/2, r/4) by exact 2×2 block means.
3. Per scale: non-overlapping 8×8 blocks → `scipy.fft.dctn(type=2, norm="ortho")` → the 63 AC coefficients (row-major, DC dropped) → log(|AC| + 1) → mean and std per coefficient across blocks = 126 per scale, 378 total.
4. Radial spectrum: full 2D DCT of the r×r luminance, log(|c| + 1), 64 radial bins from the DC corner (fractions of the diagonal Nyquist radius), empty bins interpolated = 64.
5. Order: [scale r | r/2 | r/4] × [63 means | 63 stds], then 64 radial bins. No scaler inside the extractor.

At r = 32 the r/4 scale is a single 8×8 block, so its 63 stds are 0 (a documented limitation).

**Vision branch (768-d, MPS/CPU)**: frozen timm models, `forward_head(pre_logits=True)`:
- CLIP ViT-B/16 (`vit_base_patch16_clip_224.openai`): the 768-d CLS *before* CLIP's 512-d projection.
- ImageNet ViT-B/16 (`vit_base_patch16_224.augreg_in21k_ft_in1k`): baseline.

The r×r face is bicubic-upsampled to 224 by the same shared function for real and fake, with no centre crop, then normalised per model. MPS and CPU features agree to ≤ 2.3e-4.

**Feature contract.** Every branch writes `data/features/{branch}/{cond}.npy` (float32, N × d, manifest row order) plus a sidecar that binds it to the manifest (id hash) and to the exact image array it came from (`source_array_sha256`). `spectrum features validate <branch>` is the gate: it checks shape, dtype, finiteness and both bindings.

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is pinned.

```bash
uv sync                    # core + dev tools
uv sync --group demo       # adds Gradio for the demo
```

A Kaggle API token in `~/.kaggle/kaggle.json` (or the `KAGGLE_*` env vars) is needed for the download.

## Commands

```bash
uv run spectrum data download            # both datasets → data/raw (skips complete copies)
uv run spectrum data build               # manifest.parquet + balance report (~20 s)
uv run spectrum data degrade             # 12 condition arrays, ~11 GB (~1 min)
uv run spectrum features dct             # 442-d DCT features, all conditions (~3 min CPU)
uv run spectrum features vit --model clip       # 768-d CLIP features (~2 h on an M-series GPU)
uv run spectrum features vit --model imagenet
uv run spectrum features validate dct    # likewise clip / imagenet
uv run spectrum eval run                 # 576 metric rows + run folder → results/ (~1 h; cached reruns ~2 min)
uv run spectrum eval controls            # label-shuffle control + lap_mean shortcut baseline
uv run spectrum eval deltas              # paired ΔAUC of dct+clip over each single branch
uv run spectrum report plots             # every report figure (+ CSVs) and the claims table → results/figures/
uv run spectrum report check             # verify REPORT.md section 6-7 numbers against results/
uv run spectrum report dct               # only the real-vs-fake DCT figures
uv run spectrum demo export              # the demo's classifiers → results/demo/fusion_scorer.json
uv run --group demo spectrum demo run    # landing page on http://127.0.0.1:7860, demo at /demo
uv run spectrum demo space                # self-contained Hugging Face Space → dist/space/
```

Every stage is resumable: complete, valid outputs are skipped. Writes are atomic. An output built from a different manifest or different source pixels is refused until rerun with `--force`. All settings live in `configs/default.yaml`, or pass `-c path.yaml`.

## Demo

Try it at **[huggingface.co/spaces/Krishj210/spectrum-detection](https://huggingface.co/spaces/Krishj210/spectrum-detection)**. It runs on the free ZeroGPU tier, so it may take a moment to wake and has a daily quota per visitor.

To run it locally, `uv run --group demo spectrum demo run` (or `python demo/app.py`) serves a landing page at `/` and the demo on its own page at `/demo`. Upload a photo cropped to one face and choose a resolution and JPEG quality. You get:
- the face exactly as the classifier for that setting receives it;
- a **fake probability** from that condition's **DCT + CLIP logistic regression**, the evaluated model (test AUC 0.86–0.97, cross-dataset 0.56–0.67);
- the face's radial DCT spectrum and 8×8 AC map against the real/fake training averages.

Read the score with the report's caveat: on a different dataset most real faces were scored fake, so a high score on your own photo means little. The classifiers are plain JSON (`results/demo/fusion_scorer.json`, rebuilt with `uv run spectrum demo export`, ~1 min). The first analysis downloads the CLIP ViT-B/16 weights; the local demo runs on CPU and doesn't need the datasets.

`uv run spectrum demo space` assembles the self-contained Hugging Face Space in `dist/space/`.

## Repository layout

```
configs/default.yaml        all pipeline settings
src/spectrum/
  cli.py                    `spectrum` command (data / features / eval / report / demo)
  config.py                 strict YAML → frozen dataclasses
  imageops.py               the only resize/JPEG code (degrade, to_vit_input, to_square_source)
  parallel.py  fsutil.py    fail-fast process pool; atomic, LF, fsync'd text writes
  data/                     download, dedup (md5 + pHash), split, ingest/build, balance, manifest, degrade
  features/                 store (contract + validation), extract (shared resumable loop),
                            vit.py + registry.py, dct/ (block.py, radial.py, extract.py)
  eval/                     metrics (weighted AUC/EER/acc), bootstrap (cluster CIs, paired ΔAUC),
                            heads (LR/MLP), run (cached scoring + run folder), controls, deltas
  viz/                      style.py (palette), dct.py (DCT figures), results.py (result figures,
                            claims table)
  report_check.py           traces REPORT.md numbers to results/
  scorer.py                 demo classifiers (DCT preview scorer, dct+clip export)
  demo.py  landing.py       Gradio demo and its landing page
  space.py                  assembles the Hugging Face Space
demo/app.py                 demo entry point
results/                    metrics / deltas / controls parquet, runs/ (config, commit, per-fit log),
                            figures/ (committed figures and their CSVs)
tests/unit, tests/integration
data/                       (gitignored) raw/, processed/, features/
```

## Testing

```bash
uv run ruff check . && uv run ruff format --check .
uv run pyright
uv run pytest -m "not slow"     # fast suite (what CI runs on ubuntu + windows)
uv run pytest -m slow           # real model weights, MPS/CPU parity, real data checks
```

CI (GitHub Actions) runs lint, type check and the fast suite on ubuntu and windows. Pixel output is byte-identical across macOS arm64, Linux x86 and Windows; golden digests pin it.

## Roadmap

| Phase | Goal | Status |
|---|---|---|
| 01 | Foundation, tooling, CI, shared image ops | done |
| 02 | Data pipeline: manifest + 12 condition arrays | done |
| 03 | Feature store + CLIP/ImageNet ViT features | done |
| 05 | DCT branch integration | done |
| 04 | Evaluation: 4 feature sets × {LR, MLP} × 12 conditions, 3 seeds, bootstrap CIs, paired ΔAUC | done |
| 06 | Report | done ([`REPORT.md`](REPORT.md)) |
| 07 | Demo + Hugging Face Spaces deploy | done ([live](https://huggingface.co/spaces/Krishj210/spectrum-detection)) |
