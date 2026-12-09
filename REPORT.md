# Low-Resolution Deepfake Face Detection with Multi-Scale DCT and Frozen ViT Features

**Working draft, 2026-12-09.** Everything in sections 1–5 is implemented and measured. Detection results (section 6) need the phase 04 evaluation, which hasn't run yet, so they are marked *pending*. Section 6.1 reports a preliminary DCT-only scorer built for the demo; it is not the evaluation protocol, and no claim about detection performance is made in this draft.

## 1. Question

Manipulated faces shared online are downsampled and recompressed. Both operations remove the high-frequency traces many detectors rely on. We ask:

1. How much real-vs-fake signal survives at 32, 64 and 128 px under JPEG quality none / 90 / 75 / 50?
2. Do interpretable multi-scale DCT statistics (442-d) carry that signal, and do they add anything to frozen CLIP ViT-B/16 features (768-d) when fused?
3. How far does performance drop on a different generator and dataset (face swaps → StyleGAN)?

Success is defined by the evaluation, not by a single headline number: a full grid of 4 feature sets × 2 heads × 12 conditions with 95 % CIs over 3 seeds, where fusion is claimed to help only if the paired ΔAUC CI excludes 0.

## 2. Data

### 2.1 Sources
- **Primary:** Kaggle "Deepfake and Real Images" (OpenForensics-derived face swaps; 190,335 images, all 256×256 RGB baseline JPEG, 4:2:0, a single quantisation-table set at about q75 for both classes; licence listed as unknown).
- **Cross-dataset test (xtest):** Kaggle "140k Real and Fake Faces" (FFHQ real vs StyleGAN fake; 256×256 JPEG at about q95; licence "other"). Used for testing only.

### 2.2 Audit (spike S1, before any design was fixed)
- **No format shortcut:** dimensions, JPEG tables and EXIF are identical across classes. A metadata-only logistic regression reached AUC 0.560 ± 0.043, all of it from bytes per pixel (fakes 1.24 vs reals 1.18 bpp).
- **Duplicates:** 17,135 byte-identical pairs, almost all real (the real class appears padded by duplication), 5,334 of them spanning the official splits.
- **Perturbed copies:** official Val/Test contain noisy, pixelated and colour-shifted copies of the same photos, and in Val the heavy-noise share differs by class (1.9 % real vs 7.8 % fake). Using those splits would hand a classifier a label-correlated corruption shortcut, so **all splits are built from the official Train folder only**.

### 2.3 Splits
| Step | Result |
|---|---|
| Official Train | 140,002 images |
| md5 dedup (first copy kept; copies with conflicting labels dropped) | 128,585 (58,589 real / 69,996 fake) |
| pHash grouping (64-bit, Hamming ≤ 4, union-find) | 120,841 groups; largest 11; 2,318 contain both labels |
| Group split (whole groups to pools in 20:5:10), then exact 50/50 per split | train 20,000 · val 5,000 · test 10,000 |
| xtest: md5-deduplicated 140k test folder, balanced | 10,000 (of 20,000) |

All random choices are SHA-256 ranks of (seed, md5), so the manifest is byte-identical across machines and library versions (manifest SHA-256 `aef9e70e…ae726`). Checks on the built manifest:
- no md5 is shared between splits, and no group spans splits;
- re-clustering all 45,000 pHashes at ≤ 4 finds **0** near-duplicate clusters crossing any split, xtest against primary included;
- no md5 is shared between the two datasets.

### 2.4 Noise balance and shortcut cues
The noise statistic is the mean |4-neighbour Laplacian| of the 256 px grayscale source (`lap_mean`). The table gives medians, with the median gap = |real − fake| / min:

| split | real | fake | gap | noisy (>20) R / F |
|---|---|---|---|---|
| train | 6.43 | 6.84 | 6.4 % | 1.3 % / 2.2 % |
| val | 6.43 | 6.86 | 6.7 % | 1.3 % / 2.5 % |
| test | 6.49 | 6.97 | 7.3 % | 1.4 % / 2.5 % |
| xtest | 17.22 | 15.92 | 8.2 % | 30.2 % / 21.6 % |

Single-statistic AUCs (no training; 0.5 = no signal):

| split | lap_mean | source bytes |
|---|---|---|
| train | 0.524 | 0.517 |
| val | 0.520 | 0.513 |
| test | 0.527 | 0.518 |
| xtest | 0.433 | 0.455 |

**Implications:**
- On the primary set, fakes are slightly sharper and slightly larger files. These are weak cues (≤ 0.027 from chance), and any classifier has to beat them, not just beat chance.
- On xtest the cues are stronger and **inverted**: real FFHQ images are noisier and larger than StyleGAN fakes. A model that learned "sharper = fake" is pushed below 0.5 on xtest by this alone, so cross-dataset drops must be read with that in mind.

## 3. Degradation conditions
12 conditions: r ∈ {32, 64, 128} × q ∈ {none, 90, 75, 50}.
1. **Resize:** each 256 px source is BOX-downsampled to r. The result is an exact block mean, because r divides 256.
2. **Compress:** if q is set, JPEG-encode at q (libjpeg-turbo 3.2.0, 4:2:0 baseline, IJG tables) and decode.

There is one implementation for real and fake, and it is byte-identical on macOS arm64, Linux x86 and Windows (golden digests in CI). `none` means no *additional* compression, because the sources are already JPEG at about q75.

## 4. Features

### 4.1 Multi-scale DCT (442-d)
The features are computed on the native degraded r×r face (the ViT sees the same face upsampled; on that upsample, most of the 224/128-scale spectrum would describe the bicubic kernel rather than the face).
- **Luminance:** BT.601.
- **Pyramid:** (r, r/2, r/4) by exact 2×2 block means.
- **Block statistics:** 8×8 orthonormal type-II DCT blocks. For each of the 63 AC coefficients, the mean and std of log(|AC| + 1) across blocks give 126 values per scale, 378 in total.
- **Radial spectrum:** the 64-bin radial spectrum of log(|DCT| + 1) of the whole face, binned from the DC corner.

ε = 1 replaced the prototype's 1e-8. On real arrays up to 15 % of AC coefficients are exactly zero under JPEG (r128_q50), and with ε = 1e-8 they become −18.4, which makes the statistics count zeros rather than describe magnitudes. The extractor was ported from the original DCT prototype and matches it to ≤ 4.7e-7. A full extraction takes 193 s of CPU for all 12 conditions.

### 4.2 Frozen ViT (768-d each)
- **CLIP ViT-B/16 (OpenAI weights):** the 768-d CLS token after the final norm, before CLIP's 512-d projection.
- **ImageNet ViT-B/16 (augreg, in21k → in1k):** the 768-d CLS token, as a generic-features baseline.

Each degraded face is bicubic-upsampled to 224 (no crop) by the same shared function for both classes, then normalised per model. Apple-GPU (MPS) and CPU features agree within 3.5e-5 (CLIP) and 2.3e-4 (ImageNet). Throughput is about 70 images/s on an M5 Air, about 2.2 h per model for 12 × 45,000 images. *Extraction status: in progress.*

### 4.3 Integrity
Every feature file is bound to the manifest (an image-id hash) and to the exact image array it was computed from (that array's SHA-256). `spectrum features validate` refuses stale, mismatched, non-finite or malformed files.

## 5. DCT analysis (train split, descriptive)
Figures: `results/figures/dct_radial_r{32,64,128}.png` and `dct_ac_r{32,64,128}.png`. Each has a CSV of the plotted values.

![Radial DCT spectrum at 64 px](results/figures/dct_radial_r64.png)

![8×8 AC coefficient maps at 128 px](results/figures/dct_ac_r128.png)

Observations:
- **The real/fake gap is small.** Mean radial spectra differ by about 0.05 log units, far inside ±1 SD of either class. In the whole-face spectrum, fakes carry slightly less mid-frequency energy.
- **JPEG compression is visible.** Lower quality pushes the high-frequency AC positions toward zero, the expected effect of quantisation.
- **The fake − real pattern depends on quality.** At native quality, fakes have slightly more high-frequency block energy. At q50 the differences move to the low-frequency rows. This argues for evaluating each condition separately (matched condition), as planned.
- **Single features are weak.** The strongest single DCT feature reaches |AUC − 0.5| = 0.08–0.09 on test and 0.08–0.12 on xtest. Any real signal has to come from combinations of features, which is what the phase 04 classifiers test.

None of these observations is a detection claim.

## 6. Evaluation protocol and results (*pending phase 04*)

**Protocol (fixed in advance):**
- **Matched condition:** for each condition, train on train(c), select hyperparameters and the decision threshold on val(c), and report test(c) and xtest(c). The threshold chosen on val is reused unchanged on xtest.
- **Feature sets:** dct (442), imagenet (768), clip (768), dct + clip (concatenated after per-block standardisation). Scalers are fitted on train only.
- **Heads:**
  - logistic regression, C ∈ {0.01, 0.1, 1, 10};
  - a one-hidden-layer MLP with 128 or 512 hidden units, α ∈ {1e-4, 1e-2}, and early stopping.
- **Metrics:** AUC, EER and accuracy, each with a 95 % CI from 1,000 cluster-bootstrap resamples over the pHash `group_id`. 3 seeds.
- **Baselines and controls:**
  - chance;
  - the lap_mean / file-size cues (section 2.4);
  - ImageNet ViT;
  - a label-shuffle control, whose AUC CI must cover 0.5.
- **Claims rule:** "A beats B" only if the paired-bootstrap ΔAUC CI excludes 0.

### 6.1 Preliminary DCT-only scorer (demo, not the protocol)
The demo needed a score before phase 04, so a reduced version of the protocol was run for the DCT features only:
- one logistic regression per condition, with standardisation fitted on train;
- C ∈ {0.01, 0.1, 1, 10} chosen by val AUC;
- the decision threshold chosen by val Youden J;
- one seed, no bootstrap CIs, no MLP.

Test is the held-out primary test split; xtest is the cross-dataset set.

| | none | q90 | q75 | q50 |
|---|---|---|---|---|
| r32 test / xtest | 0.743 / 0.571 | 0.742 / 0.576 | 0.738 / 0.574 | 0.727 / 0.569 |
| r64 test / xtest | 0.763 / 0.558 | 0.759 / 0.554 | 0.758 / 0.554 | 0.755 / 0.551 |
| r128 test / xtest | 0.784 / 0.529 | 0.779 / 0.539 | 0.771 / 0.535 | 0.764 / 0.526 |

**Read with care.** These figures are well above the single-statistic cues (≈ 0.52), rise with resolution and fall slightly with compression. Cross-dataset they are close to chance, and part of that is the inverted cues on xtest (section 2.4). C = 0.01, the smallest value in the grid, was chosen in 10 of 12 conditions, so the full evaluation should extend the grid lower. None of this is a claim until phase 04 repeats it with 3 seeds and CIs, alongside the ViT and fusion features.

**Results:** *pending.* The planned outputs:
- `results/metrics.parquet`: 576 rows = 12 conditions × 4 feature sets × 2 heads × 3 seeds × 2 eval sets;
- `results/deltas.parquet`;
- AUC vs resolution plots per JPEG quality, condition heatmaps, the cross-dataset drop, and a ΔAUC forest plot.

## 7. Limitations
- **Image-disjoint, not identity-disjoint.** The data has no identity labels. pHash grouping catches near-duplicates, but different crops of the same person can still span splits.
- **The sources are already JPEG (about q75).** "none" means no extra compression, and the cross-dataset source is about q95, which is part of the shift.
- **r = 32 DCT:** the r/4 scale is one 8×8 block, so its 63 std features are constant 0.
- **The ViT sees upsampled faces.** At 32 px most of the 224 input is the bicubic kernel. It's shared by both classes, but it limits what the ViT can see.
- **Weak cues exist on primary** (sharpness, file size), and **inverted cues exist on xtest** (section 2.4).
- **Licences:** the primary dataset's licence is unknown and the 140k set's is "other". No data is redistributed.
- **Fixed backbones:** no fine-tuning, video, or adversarial robustness. All of these are out of scope.

## 8. Reproduction
The full command sequence is in the [README](README.md#commands): download → build → degrade → features dct / vit → validate → report dct. Every stage is deterministic and resumable. With the same inputs and package versions, the manifest and all image arrays are byte-identical.
