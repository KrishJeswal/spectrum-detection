# Low-Resolution Deepfake Face Detection with Multi-Scale DCT and Frozen ViT Features

**Report, 2026-12-10.** Sections 1–5 describe the data, conditions and features; section 6 reports the full evaluation (12 conditions × 4 feature sets × 2 heads × 3 seeds, test and cross-dataset). Every number in section 6 is read from `results/`; `spectrum report check` recomputes the tables (section 8).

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

Each degraded face is bicubic-upsampled to 224 (no crop) by the same shared function for both classes, then normalised per model. Apple-GPU (MPS) and CPU features agree within 3.5e-5 (CLIP) and 2.3e-4 (ImageNet). Throughput is about 70 images/s on an M5 Air, about 2.2 h per model for 12 × 45,000 images. Extraction is complete for all 12 conditions.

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

## 6. Evaluation

### 6.1 Protocol (as run)
- **Matched condition:** for each condition, train on train(c), select hyperparameters and the decision threshold on val(c), and report test(c) and xtest(c). The threshold chosen on val is reused unchanged on xtest. Test and xtest never influence any choice.
- **Feature sets:** dct (442), imagenet (768), clip (768), dct + clip (1210, concatenated). Every column is standardised with train statistics only.
- **Heads:**
  - logistic regression (lbfgs), C ∈ {1e-4, 1e-3, 1e-2, 0.1, 1, 10};
  - a one-hidden-layer MLP with 128 or 512 hidden units, α ∈ {1e-4, 1e-2, 1}, early stopping on an internal 10 % of train, at most 200 epochs.
  The grids were widened before the run because the preliminary scorer (6.7) chose the bottom of the original C grid.
- **Selection:** the grid point with the highest val AUC; threshold = Youden J on val.
- **Metrics:** AUC, EER and accuracy, each with a 95 % CI from 1,000 cluster-bootstrap resamples over the pHash `group_id`. The same resamples are used for every model within an (eval set, seed), so differences between models are paired. Accuracy, TPR (fakes called fake) and TNR (reals called real) use the val threshold.
- **Seeds:** 3. The MLP's initialisation and early-stopping split depend on the seed; logistic regression is deterministic, so its three "seeds" are one fit evaluated on three bootstrap draws.
- **Claims rule (fixed in advance):** "fusion beats B" only if the paired ΔAUC CI excludes 0 for every seed, and "fusion is worse" only if every CI lies below 0.

Figures (each with a CSV of the plotted values in `results/figures/`): `auc_vs_resolution.png`, `auc_heatmap.png`, `cross_dataset_drop.png`, `delta_forest.png`; the claims table is `results/figures/claims.csv`.

### 6.2 Detection performance

![AUC vs resolution per JPEG quality](results/figures/auc_vs_resolution.png)

**Test AUC** (held-out primary test, 10,000 images; mean of 3 seeds; LR / MLP):

| condition | dct | imagenet | clip | dct+clip |
|---|---|---|---|---|
| r32_qnone | 0.743 / 0.742 | 0.863 / 0.864 | 0.923 / 0.927 | 0.925 / 0.930 |
| r32_q90 | 0.742 / 0.746 | 0.860 / 0.858 | 0.906 / 0.907 | 0.908 / 0.909 |
| r32_q75 | 0.738 / 0.731 | 0.845 / 0.844 | 0.881 / 0.878 | 0.884 / 0.878 |
| r32_q50 | 0.727 / 0.727 | 0.828 / 0.824 | 0.860 / 0.851 | 0.860 / 0.852 |
| r64_qnone | 0.763 / 0.768 | 0.885 / 0.889 | 0.957 / 0.965 | 0.958 / 0.964 |
| r64_q90 | 0.759 / 0.762 | 0.891 / 0.895 | 0.949 / 0.959 | 0.950 / 0.956 |
| r64_q75 | 0.758 / 0.758 | 0.894 / 0.897 | 0.939 / 0.950 | 0.940 / 0.949 |
| r64_q50 | 0.755 / 0.754 | 0.883 / 0.886 | 0.931 / 0.938 | 0.932 / 0.938 |
| r128_qnone | 0.784 / 0.798 | 0.904 / 0.913 | 0.972 / 0.979 | 0.973 / 0.979 |
| r128_q90 | 0.779 / 0.789 | 0.906 / 0.913 | 0.969 / 0.977 | 0.971 / 0.976 |
| r128_q75 | 0.771 / 0.777 | 0.906 / 0.915 | 0.965 / 0.973 | 0.966 / 0.970 |
| r128_q50 | 0.764 / 0.770 | 0.910 / 0.916 | 0.961 / 0.969 | 0.962 / 0.968 |

- **CLIP is the strongest single branch** in every condition (0.851–0.979), ahead of ImageNet ViT (0.824–0.916) and DCT (0.727–0.798).
- **Resolution matters more than compression.** CLIP rises from 0.851–0.927 at 32 px to 0.961–0.979 at 128 px. Compression hurts mainly at low resolution: at 32 px CLIP falls from 0.923 / 0.927 (no extra compression) to 0.860 / 0.851 (q50), at 128 px only from 0.972 / 0.979 to 0.961 / 0.969.
- **The DCT branch carries real signal** (0.727–0.798, far above the 0.527 shortcut baseline in 6.5) but much less than either ViT.
- **The MLP adds little over logistic regression.** On test the two heads differ by at most 0.013 in every cell (largest gap: DCT at r128_qnone, 0.784 vs 0.798). On xtest the gaps reach about 0.03 in both directions (CLIP at r128_q90: 0.630 vs 0.664).

![AUC per condition](results/figures/auc_heatmap.png)

### 6.3 Does DCT add anything to CLIP?
The best single branch, chosen per condition and head by mean val AUC, is CLIP in all 24 condition × head cells, so the question reduces to dct + clip vs clip.

![Paired ΔAUC of fusion over the best single branch](results/figures/delta_forest.png)

Under the pre-registered rule (48 claims = 12 conditions × 2 heads × 2 eval sets):

| head | eval set | fusion better | no claim | fusion worse |
|---|---|---|---|---|
| LR | test | 8 | 4 | 0 |
| LR | xtest | 7 | 4 | 1 |
| MLP | test | 0 | 11 | 1 |
| MLP | xtest | 0 | 11 | 1 |

- **The gains are small.** Where logistic regression claims "fusion better", the mean ΔAUC is 0.0009–0.0032 on test (detectable on 10,000 images, practically irrelevant) and 0.0038–0.0128 on xtest (around 0.01 at its largest, on a base AUC near 0.6).
- **Three cells point the other way:** logistic regression at r32_qnone on xtest (−0.0054), and the MLP at r128_q75 on test (−0.0021) and r64_qnone on xtest (−0.0237).
- **The LR claims are single-fit claims.** Logistic regression is deterministic, so "all three seeds agree" checks bootstrap noise, not training variability.
- **The MLP shows why seeds matter.** On xtest, single MLP seeds often have tight CIs on *opposite* sides of 0 (r32_qnone: ΔAUC −0.024, +0.029 and −0.030 for the three seeds, each with a CI excluding 0). Per-seed bootstrap CIs understate MLP uncertainty; requiring every seed to agree is what keeps that variance out of the claims, and no MLP "fusion better" claim survives it.
- **Multiplicity.** The rule was applied at 95 % per claim with no correction across the 48 claims. With a Holm correction:
  - **Two-sided (the direction-free form of the pre-registered rule; no multiplicity correction was pre-registered): no claim can survive.** With 1,000 bootstrap resamples the smallest attainable two-sided p-value is 2/1001 ≈ 0.002, above Holm's first threshold 0.05/48 ≈ 0.00104. This null result follows from the number of resamples, not from the data.
  - **One-sided (post hoc, not pre-registered): 7 of the 15 LR "fusion better" claims survive** (test: r128_qnone, r128_q90; xtest: r32_q75, r32_q50, r64_q75, r128_q90, r128_q50). All seven sit exactly at the resolution floor (every resample favoured fusion, p = 1/1001), so this count is also limited by the bootstrap: with fewer than 960 resamples none could survive. None of the three "fusion worse" cells survives (`holm_worse` in `claims.csv`).

**Answer:** with a linear head, DCT statistics add a small amount to CLIP in most conditions (up to 0.0032 AUC on test, up to 0.0128 on xtest), with one cell worse. With the MLP there is no detectable gain, and two cells are worse. Fusion is not worth its cost here.

### 6.4 Cross-dataset (FFHQ / StyleGAN)

![Cross-dataset drop](results/figures/cross_dataset_drop.png)

**xtest AUC** (10,000 images from a different dataset and generator; mean of 3 seeds; LR / MLP):

| condition | dct | imagenet | clip | dct+clip |
|---|---|---|---|---|
| r32_qnone | 0.571 / 0.578 | 0.609 / 0.587 | 0.628 / 0.602 | 0.623 / 0.593 |
| r32_q90 | 0.576 / 0.584 | 0.527 / 0.552 | 0.570 / 0.557 | 0.574 / 0.565 |
| r32_q75 | 0.574 / 0.587 | 0.514 / 0.531 | 0.554 / 0.561 | 0.565 / 0.560 |
| r32_q50 | 0.569 / 0.581 | 0.558 / 0.540 | 0.571 / 0.563 | 0.584 / 0.551 |
| r64_qnone | 0.558 / 0.555 | 0.587 / 0.592 | 0.651 / 0.665 | 0.654 / 0.641 |
| r64_q90 | 0.554 / 0.554 | 0.559 / 0.576 | 0.612 / 0.636 | 0.616 / 0.626 |
| r64_q75 | 0.554 / 0.554 | 0.542 / 0.558 | 0.610 / 0.621 | 0.617 / 0.630 |
| r64_q50 | 0.551 / 0.553 | 0.558 / 0.563 | 0.609 / 0.601 | 0.610 / 0.600 |
| r128_qnone | 0.529 / 0.535 | 0.590 / 0.606 | 0.669 / 0.696 | 0.671 / 0.699 |
| r128_q90 | 0.539 / 0.532 | 0.592 / 0.583 | 0.630 / 0.664 | 0.643 / 0.655 |
| r128_q75 | 0.535 / 0.541 | 0.573 / 0.569 | 0.626 / 0.639 | 0.632 / 0.643 |
| r128_q50 | 0.526 / 0.526 | 0.547 / 0.561 | 0.614 / 0.623 | 0.619 / 0.640 |

- **Every model drops sharply:** CLIP to 0.554–0.696, dct + clip to 0.551–0.699, ImageNet to 0.514–0.609, DCT to 0.526–0.587.
- **Resolution still helps CLIP** on xtest (LR 0.628 → 0.669 at no extra compression from 32 to 128 px), not ImageNet (LR 0.609 → 0.590), and it **hurts DCT** (0.571 → 0.529): DCT's higher-frequency cues are specific to the primary dataset.
- **At 32 px with extra JPEG compression, DCT alone is the best xtest branch** in 5 of the 6 head × quality cells (e.g. r32_q75 MLP: DCT 0.587 vs CLIP 0.561). The margins are small and every value is near 0.58, so this is a weak cross-dataset signal rather than a usable detector.

**The errors are one-sided.** Per-class rates at the val threshold (mean of 3 seeds; min–max over the 12 conditions):

| feature set | head | test TPR (fakes) | test TNR (reals) | xtest TPR (fakes) | xtest TNR (reals) |
|---|---|---|---|---|---|
| dct | lr | 0.569–0.708 | 0.644–0.777 | 0.753–0.978 | 0.030–0.327 |
| dct | mlp | 0.585–0.703 | 0.666–0.764 | 0.752–0.982 | 0.024–0.344 |
| imagenet | lr | 0.708–0.864 | 0.764–0.851 | 0.838–0.989 | 0.047–0.272 |
| imagenet | mlp | 0.705–0.840 | 0.781–0.841 | 0.813–0.976 | 0.049–0.307 |
| clip | lr | 0.694–0.918 | 0.836–0.917 | 0.841–0.950 | 0.112–0.369 |
| clip | mlp | 0.708–0.931 | 0.814–0.940 | 0.775–0.931 | 0.110–0.468 |
| dct+clip | lr | 0.726–0.929 | 0.827–0.917 | 0.853–0.947 | 0.126–0.358 |
| dct+clip | mlp | 0.752–0.933 | 0.782–0.918 | 0.793–0.921 | 0.114–0.403 |

On test both classes are recognised at similar rates. On xtest every model calls most fakes "fake" (TPR 0.752–0.989) and most reals "fake" too: the seed-mean TNR is at most 0.468 in any condition. The val threshold does not transfer across datasets for any feature set, DCT included.

**Error analysis (exploratory: a visual inspection, not stored in `results/`).** The 48 most confident failures of dct + clip MLP (seed 0, r64_q75; 12 false positives and 12 false negatives on each eval set, all scored ≈ 0 or ≈ 1) were inspected visually:
- **test, reals called fake:** tight, blurred or partly cropped web-photo faces, some grayscale or off-centre.
- **test, fakes called real:** scenes with several people and small or off-centre faces, consistent with face swaps where the swapped face is a small part of the image. Their `lap_mean` spans the same range as correct cases, so this is not the sharpness shortcut.
- **xtest, reals called fake:** centred, aligned, well-lit portraits, the FFHQ style. The model appears to treat a clean, aligned portrait as a fake cue learned from the primary set, a framing or domain shortcut rather than a generator artefact.
- **xtest, fakes called real:** varied; 12 images are too few for a demographic claim.

So the xtest number measures domain shift (framing, alignment, compression, the inverted noise cue of section 2.4) as much as generalisation to an unseen generator.

### 6.5 Controls and baselines
- **Shortcut baseline (no model):** `lap_mean` alone scores test AUC 0.527 [0.515, 0.538] and xtest 0.433 [0.422, 0.444] (inverted, section 2.4). Every learned model is far above it on test.
- **Label-shuffle control** (dct + clip LR, train and val labels permuted, 10 permutations per condition, scored on real test labels). Pre-registered pass rule: the Bonferroni t-interval of the mean (level 1 − 0.05/12) covers 0.5 **and** every fit lies in [0.40, 0.60].

| condition | mean AUC | Bonferroni interval | min–max of 10 fits | pass |
|---|---|---|---|---|
| r32_qnone | 0.5013 | [0.4727, 0.5300] | 0.4651–0.5434 | yes |
| r32_q90 | 0.4988 | [0.4686, 0.5291] | 0.4515–0.5440 | yes |
| r32_q75 | 0.5007 | [0.4743, 0.5271] | 0.4656–0.5446 | yes |
| r32_q50 | 0.5061 | [0.4855, 0.5266] | 0.4763–0.5344 | yes |
| r64_qnone | 0.5022 | [0.4800, 0.5243] | 0.4765–0.5371 | yes |
| r64_q90 | 0.4987 | [0.4606, 0.5369] | 0.4209–0.5423 | yes |
| r64_q75 | 0.5047 | [0.4758, 0.5336] | 0.4683–0.5471 | yes |
| r64_q50 | 0.5064 | [0.4566, 0.5562] | 0.4242–0.5906 | yes |
| r128_qnone | 0.5011 | [0.4639, 0.5382] | 0.4352–0.5481 | yes |
| r128_q90 | 0.5037 | [0.4650, 0.5423] | 0.4335–0.5563 | yes |
| r128_q75 | 0.5045 | [0.4628, 0.5462] | 0.4492–0.5716 | yes |
| r128_q50 | 0.5109 | [0.4555, 0.5662] | 0.4339–0.6042 | **no** |

**The control fails its pre-registered rule at r128_q50**, on one fit of 120 (0.6042 > 0.60). The failure is recorded as such. The evidence says chance, not a leak:
- the mean is unbiased in every condition, and every interval covers 0.5;
- 60 further permutations at r128_q50 (exploratory: not part of the rule and not stored in `results/`) gave a mean of 0.492 with 1 fit in 60 above 0.60, and a mean shuffled-val AUC of 0.504; a leak would shift both;
- the spread of shuffled fits tends to be larger at 64–128 px than at 32 px, so the r128_q50 condition is among the likeliest to produce one extreme fit by chance.

The per-fit bound itself was the weak part of the design. Applied 120 times without correction, it has about a 40 % chance of at least one false alarm on a clean pipeline (normal approximation using each condition's observed shuffle SD, 0.017–0.046).

### 6.6 Answers
1. **How much signal survives?** A lot, in distribution: at 32 px and q50 CLIP still reaches test AUC 0.860 / 0.851 (LR / MLP), and at 128 px 0.961–0.979 across all JPEG levels.
2. **Do DCT statistics help?** On their own they carry real but modest signal (0.727–0.798). Fused with CLIP they add up to 0.0032 AUC on test and 0.0128 on xtest with a linear head, and nothing detectable with the MLP. A family-wise two-sided test can't confirm any of it at 1,000 resamples; one-sided (post hoc), 7 of the 15 linear claims hold.
3. **How far does performance drop cross-dataset?** To 0.514–0.699 AUC, with most real FFHQ faces classified as fake at the val threshold. The models learned the primary dataset's characteristics, framing included, more than generator-agnostic artefacts.

### 6.7 Preliminary DCT-only scorer (superseded demo model)
Built before the evaluation for an early demo preview; one seed, no CIs, the original C grid {0.01, 0.1, 1, 10}. Its numbers match the full evaluation's DCT logistic-regression column to three decimals. The demo now scores with the dct + clip logistic regression of section 6.2, exported unchanged per condition (`results/demo/fusion_scorer.json`); this scorer is only its fallback when that file is missing.

| | none | q90 | q75 | q50 |
|---|---|---|---|---|
| r32 test / xtest | 0.743 / 0.571 | 0.742 / 0.576 | 0.738 / 0.574 | 0.727 / 0.569 |
| r64 test / xtest | 0.763 / 0.558 | 0.759 / 0.554 | 0.758 / 0.554 | 0.755 / 0.551 |
| r128 test / xtest | 0.784 / 0.529 | 0.779 / 0.539 | 0.771 / 0.535 | 0.764 / 0.526 |

## 7. Limitations
- **Image-disjoint, not identity-disjoint.** The data has no identity labels. pHash grouping catches near-duplicates, but different crops of the same person can still span splits.
- **The sources are already JPEG (about q75).** "none" means no extra compression, and the cross-dataset source is about q95, which is part of the shift.
- **r = 32 DCT:** the r/4 scale is one 8×8 block, so its 63 std features are constant 0.
- **The ViT sees upsampled faces.** At 32 px most of the 224 input is the bicubic kernel. It's shared by both classes, but it limits what the ViT can see.
- **Weak cues exist on primary** (sharpness, file size), and **inverted cues exist on xtest** (section 2.4).
- **The official Val/Test splits are unused** (audit S1, section 2.2): they contain perturbed copies of training photos with a class-dependent noise rate, and 17,135 byte-identical pairs exist in the dataset. All three splits come from the official Train folder, so results are not comparable with numbers reported on the official splits.
- **Licences:** the primary dataset's licence is unknown and the 140k set's is "other". No data is redistributed.
- **Cross-dataset shift is confounded.** xtest differs from the primary set in generator, framing/alignment, compression (about q95 vs q75) and noise (section 2.4); the drop can't be attributed to the generator alone.
- **Thresholds don't transfer.** The val threshold misclassifies most FFHQ reals; any deployment would need per-domain calibration.
- **Multiplicity and bootstrap resolution.** The fusion claims use a per-claim 95 % rule over 48 claims; with 1,000 resamples no two-sided claim can survive a family-wise correction (section 6.3).
- **Logistic-regression claims are single-fit claims**; on xtest, MLP seed-to-seed variance exceeds the per-seed bootstrap CI.
- **The label-shuffle control failed its pre-registered per-fit bound once** (section 6.5); recorded as failed, explained by evidence, not re-specified.
- **Hyperparameter grid edge:** the DCT MLP chose the largest α (1) in 33 of 36 fits. DCT MLP and DCT LR AUCs are close in every condition (section 6.2), so a larger α is unlikely to change any conclusion; the grid was not extended.
- **Fixed backbones:** no fine-tuning, video, or adversarial robustness. All of these are out of scope.

## 8. Reproduction
The full command sequence is in the [README](README.md#commands): download → build → degrade → features dct / vit → validate → eval run → eval controls → eval deltas → report plots. Every stage is deterministic and resumable. With the same inputs and package versions, the manifest and all image arrays are byte-identical, and the evaluation reproduces bit-identical metrics (re-fitted from scratch once, phase 04). `results/runs/` records the config, commit and per-fit log of each run; every fit records the commit that produced it.

`spectrum report plots` regenerates every figure and `results/figures/claims.csv`. `spectrum report check` checks sections 6–7 against `results/`. Every table in section 6 (AUC, class rates, claims counts, label shuffle, preliminary scorer) and the `lap_mean` line are recomputed exactly. Every other decimal with two or more places only has to equal *some* value in the result files at the precision shown (a few protocol constants and the labelled exploratory figures are exempt). That prose test is weak: at three decimals most plausible values exist somewhere in the results, so it catches typos in rare values but not a wrong number in a sentence. Integers, percentages and ranges in prose are not checked; they were verified by hand.
