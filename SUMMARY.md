# Spectrum-Detection: project summary

Detecting deepfake faces at low resolution (32–128 px) with multi-scale DCT frequency features and frozen Vision Transformer features.

**[Live demo](https://huggingface.co/spaces/Krishj210/spectrum-detection)** · [README](README.md) (setup and commands) · [Report](REPORT.md) (full results and limitations)

## The question

Faces shared online are downsampled and recompressed, which destroys many of the pixel-level traces detectors rely on. The project asks three things:

1. How much real-vs-fake signal survives at 32, 64 and 128 px under JPEG compression?
2. Do cheap, interpretable DCT statistics add anything to frozen CLIP features?
3. How far does performance drop on a different dataset and generator?

## The answers

1. **A lot survives, within the training dataset.** CLIP reaches a test AUC of 0.961–0.979 at 128 px and still 0.851–0.860 at 32 px with JPEG quality 50.
2. **DCT adds very little.** It carries some signal alone (0.727–0.798), but fusing it with CLIP gains at most 0.0032 AUC on test and 0.0128 on the cross-dataset test with logistic regression, and nothing detectable with an MLP.
3. **Performance collapses on another dataset.** Every model falls to 0.514–0.699 AUC, and most real faces there are called fake. This is not a general-purpose deepfake detector.

## How it works

| Stage | What happens |
|---|---|
| **Data** | 35,000 OpenForensics face images, balanced 50/50: 20k train, 5k validation, 10k test. Another 10k FFHQ / StyleGAN images are used only for the cross-dataset test. |
| **Leakage control** | Exact duplicates are removed (md5), near-duplicates are grouped (pHash), and whole groups go to a single split. The official validation and test folders were rejected because they contain perturbed copies of the same photos. |
| **Degradation** | 12 conditions: {32, 64, 128} px × JPEG {none, 90, 75, 50}, with the same code for real and fake. |
| **DCT features (442)** | Mean and std of 63 log-magnitude AC coefficients from 8×8 blocks at three scales, plus a 64-bin radial spectrum. |
| **ViT features (768 each)** | Frozen CLIP ViT-B/16, with ImageNet ViT-B/16 as a baseline. No fine-tuning. |
| **Classifiers** | Logistic regression (LR) and a one-hidden-layer MLP, tuned on validation only, one per condition. |
| **Evaluation** | 4 feature sets × 2 classifiers × 12 conditions × 3 seeds, with 95 % cluster-bootstrap confidence intervals and paired comparisons. |

## Results

### Detection on held-out faces

Test AUC on 10,000 images, mean of 3 seeds, LR / MLP. The table shows the mildest and harshest JPEG setting at each resolution; all 12 conditions are in the [report](REPORT.md#62-detection-performance).

| Condition | DCT | ImageNet ViT | CLIP | DCT + CLIP |
|---|---|---|---|---|
| 32 px, no extra JPEG | 0.743 / 0.742 | 0.863 / 0.864 | 0.923 / 0.927 | 0.925 / 0.930 |
| 32 px, JPEG 50 | 0.727 / 0.727 | 0.828 / 0.824 | 0.860 / 0.851 | 0.860 / 0.852 |
| 64 px, no extra JPEG | 0.763 / 0.768 | 0.885 / 0.889 | 0.957 / 0.965 | 0.958 / 0.964 |
| 64 px, JPEG 50 | 0.755 / 0.754 | 0.883 / 0.886 | 0.931 / 0.938 | 0.932 / 0.938 |
| 128 px, no extra JPEG | 0.784 / 0.798 | 0.904 / 0.913 | 0.972 / 0.979 | 0.973 / 0.979 |
| 128 px, JPEG 50 | 0.764 / 0.770 | 0.910 / 0.916 | 0.961 / 0.969 | 0.962 / 0.968 |

Resolution matters more than compression: JPEG 50 costs CLIP about 0.01 AUC at 128 px, but 0.06–0.08 at 32 px.

In the figures, `test` is the held-out test set and `xtest` is the cross-dataset test.

![AUC against resolution for each JPEG quality](results/figures/auc_vs_resolution.png)

![AUC for every condition, feature set and classifier](results/figures/auc_heatmap.png)

### Does DCT help CLIP?

A gain counts only if the 95 % confidence interval of the paired AUC difference is above 0 for all three seeds. This rule was fixed before the run.

| Classifier | Test set | Fusion better | No claim | Fusion worse |
|---|---|---|---|---|
| LR | test | 8 | 4 | 0 |
| LR | cross-dataset | 7 | 4 | 1 |
| MLP | test | 0 | 11 | 1 |
| MLP | cross-dataset | 0 | 11 | 1 |

The LR gains are too small to matter in practice. None can pass a two-sided correction for the 48 comparisons, because 1,000 bootstrap resamples can't produce a small enough p-value.

![Paired AUC difference between DCT + CLIP and CLIP alone](results/figures/delta_forest.png)

### Cross-dataset test

| | DCT | ImageNet ViT | CLIP | DCT + CLIP |
|---|---|---|---|---|
| Test AUC range | 0.727–0.798 | 0.824–0.916 | 0.851–0.979 | 0.852–0.979 |
| Cross-dataset AUC range | 0.526–0.587 | 0.514–0.609 | 0.554–0.696 | 0.551–0.699 |

With the threshold chosen on validation, no model correctly recognises more than 46.8 % of the real FFHQ faces in any condition (mean of 3 seeds). A visual check of the most confident errors suggests that the models treat clean, centred portraits as fake, so they learned the training dataset's framing as well as manipulation traces.

![Drop in AUC from the test set to the cross-dataset test](results/figures/cross_dataset_drop.png)

### What the DCT sees

Average real and fake spectra almost overlap. They differ by about 0.05 log units, far less than the variation within either class, which is why DCT alone is a weak detector.

![Radial DCT spectrum of real and fake faces at 64 px](results/figures/dct_radial_r64.png)

![Average 8×8 DCT coefficients of real and fake faces at 128 px](results/figures/dct_ac_r128.png)

### Sanity checks

- **Shortcut baseline:** image sharpness alone scores 0.527 on test, so the models learned far more than that.
- **Shuffled labels:** AUC averages about 0.5 in all 12 conditions, as it should. One fit of 120 reached 0.6042, just over the limit of 0.60 set in advance, so the check is recorded as failed for that condition. The follow-up evidence points to chance rather than leakage.

## Demo

The [live demo](https://huggingface.co/spaces/Krishj210/spectrum-detection) takes a cropped face, a resolution and a JPEG quality. It shows the degraded face, the fake probability from the DCT + CLIP logistic regression for that setting, and the face's DCT spectrum against the real and fake averages. Given the cross-dataset results, a score on your own photo means little.

## Limitations

- Splits share no images or detected near-duplicates, but the same person may appear in more than one, because the data has no identity labels.
- The source images are already JPEG, so "no extra JPEG" doesn't mean uncompressed.
- The cross-dataset test changes the generator, framing, compression and noise all at once, so the drop can't be pinned on the generator alone.
- The ViT backbones are frozen. Fine-tuning, video and adversarial attacks are out of scope.

The natural next step is generalisation: align faces the same way in every dataset, then test on a third one.

## Engineering

- **Stack:** Python 3.12, uv, PyTorch, timm, scikit-learn, SciPy, Polars, Gradio.
- **Reproducibility:** every stage is deterministic and resumable, and each feature file is tied to the exact images it came from.
- **Checks:** ruff, pyright and pytest run on Ubuntu and Windows in CI. `spectrum report check` recomputes the report's results tables from `results/`.
