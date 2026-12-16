# Experimental Validation, Leakage Audit, and Hypothesis Verdicts

Date: 2026-12-16

## 1. Benchmark Execution Summary

- **Dataset (`data/manifest.csv`):** 600 balanced base photographs (300 authentic camera photos: 150 MS-COCO via `Defactify_Image_Dataset` + 150 Google DOCCI via `ComplexDataLab/OpenFake`; 300 AI-generated images: 75 SD 2.1 + 75 SDXL as `legacy_diffusion`, and 50 FLUX.2-klein-9B + 50 Midjourney v7 + 50 GPT-Image-1.5 as `modern_2025_2026`).
- **Splits:** Deterministic image-level 60/40 stratified split (`360` train images, `240` held-out test images). Across four controlled degradation tiers (`D0`–`D3`), the held-out evaluation covers **960 test instances** (`720` degraded instances in `D1`–`D3`), supplemented by an **840-instance JPEG quality sweep** (`120` held-out images across `Q95, Q85, Q75, Q65, Q55, Q45, Q40`).
- **Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU (CUDA 12.6, FP16 inference) + CPU for Layer 1 metadata and Layer 2 signal forensics.

## 2. Methodological Audit: Elimination of Spatial Resolution Leakage

During initial benchmark inspection, including raw image dimensions (`width`, `height`) in the meta-ensemble allowed the tree-based classifier (`ensemble_gbdt`) to exploit dataset resolution shortcuts (authentic MS-COCO photos cluster near `640x480` whereas synthetic diffusion/flow-matching outputs cluster near `1024x1024` or `1024x1536`), artificially inflating ROC-AUC to `0.9996`.

**Corrective action applied and locked by unit test:**
- Removed `width` and `height` permanently from `COMPRESSION_CUE_COLUMNS` in `src/ai_image_detector/ensemble/meta_ensemble.py`.
- Retained strictly scale-invariant compression and spectral cues (`bits_per_pixel`, `block_boundary_ratio`, `fft_high_freq_ratio`, `ela_mean`, `laplacian_var`) alongside the four Layer 3 neural probabilities and their cross-model dispersion statistics.
- Evaluated both calibrated meta-ensembles (`ensemble_logreg`, `ensemble_gbdt`) via 5-fold image-level `GroupKFold` out-of-fold cross-validation so no source photograph appears in both training and validation folds across `D0`–`D3`.
- Added an automated regression test in `tests/test_forensics_and_eval.py` asserting that `width` and `height` cannot re-enter `ENSEMBLE_FEATURE_COLUMNS`.

## 3. Core Empirical Results (Held-Out Test Set, Leak-Free)

### Layer 1 Provenance Audit (`results/raw_metadata_summary.csv`)
- **600/600 (100.0%)** public web-sourced benchmark images arrived with EXIF and C2PA manifests already stripped (`stripped_or_absent`), confirming that metadata inspection alone cannot authenticate circulating web media, although it remains useful as a fast (`14.9 ms` median) first-pass check on native camera or generator uploads.

### Degradation Robustness (`results/summary_by_tier.csv`, `n = 240` per tier; `n = 720` for `D1–D3`)

| Model | D0 Macro-F1 (95% CI) | D1 Macro-F1 | D2 Macro-F1 | D3 Macro-F1 | D1–D3 Macro-F1 (95% CI) | D1–D3 ROC-AUC | D1–D3 FPR | D1–D3 TPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `forensic_rf` (Layer 2) | 0.748 (0.694–0.800) | 0.754 | 0.762 | 0.808 | 0.775 (0.745–0.801) | 0.849 | 21.7% | 76.7% |
| `swin_legacy` (2024-01) | 0.516 (0.453–0.582) | 0.522 | 0.553 | 0.528 | 0.535 (0.503–0.572) | 0.669 | 6.4% | 24.4% |
| `swin_sdxl` (2024-09) | 0.523 (0.462–0.583) | 0.551 | 0.577 | 0.585 | 0.571 (0.536–0.606) | 0.731 | 61.9% | 80.0% |
| `siglip_2025` (2025-12) | 0.651 (0.585–0.712) | 0.661 | 0.695 | 0.650 | 0.670 (0.633–0.702) | 0.786 | 16.4% | 51.9% |
| `swinv2_2026` (2026-08) | 0.770 (0.713–0.825) | 0.760 | 0.683 | 0.676 | 0.707 (0.673–0.742) | 0.878 | 0.8% | 46.4% |
| `neural_mean` (Avg 4) | 0.736 (0.686–0.787) | 0.745 | 0.714 | 0.684 | 0.715 (0.683–0.751) | 0.858 | 9.2% | 54.2% |
| `ensemble_logreg` (Cal.) | 0.837 (0.784–0.883) | 0.837 | 0.804 | 0.820 | 0.820 (0.793–0.845) | 0.903 | 11.4% | 75.6% |
| **`ensemble_gbdt` (Cal.)** | **0.858 (0.815–0.896)** | **0.854** | **0.867** | **0.875** | **0.865 (0.840–0.890)** | **0.938** | **12.2%** | **85.3%** |

## 4. Hypothesis Verdicts (`results/hypothesis_verdicts.json`)

- **H1 (`partly confirmed`):** The top-performing standalone neural detector (`swinv2_2026`) suffered clear social media degradation: Macro-F1 fell by **8.67 pp** on `D2` and **9.38 pp** on two-hop `D3` (TPR dropping from 57.5% to 40.8%), and dropped **10.89 pp** across the JPEG quality sweep (`Q95` 0.811 to `Q40` 0.703, crossing the 10 pp drop threshold at `Q40`). However, weaker or miscalibrated legacy detectors (`swin_legacy`, `swin_sdxl`) already exhibited low baseline Macro-F1 at `D0` (`0.516–0.523`), so the unweighted average drop across all four standalone detectors on `D1–D3` (`-0.62 pp`) did not exceed 10 pp.
- **H2 (`partly confirmed` — decisive Macro-F1 and ROC-AUC gain, nuanced FPR trade-off):** On degraded tiers `D1–D3` (`n = 720`), the leak-free calibrated `ensemble_gbdt` outperformed the best standalone neural detector (`swinv2_2026`) by **+15.79 pp in Macro-F1** (`0.865` vs `0.707`; McNemar exact test `140 vs 41`, `p < 0.000001`; paired Wilcoxon signed-rank test on per-sample Brier error `W = 122876`, `p = 0.216`) and **+6.08 pp in ROC-AUC** (`0.938` vs `0.878`). Both calibrated ensembles sharply reduced FPR compared to `swin_sdxl` (61.9%), `forensic_rf` (21.7%), and `siglip_2025` (16.4%), while `swinv2_2026` maintained a lower raw FPR (`0.8%`) solely at the expense of severe false-negative collapse (`46.4%` TPR).
- **H3 (`partly confirmed`):** Generator-specialized `swin_sdxl` experienced severe cross-era collapse on 2025–2026 generators (`legacy_diffusion` Macro-F1 `0.577` / ROC-AUC `0.920` vs `modern_2025_2026` Macro-F1 `0.436` / ROC-AUC `0.517`, a **14.17 pp** Macro-F1 drop). Conversely, newer detectors (`siglip_2025`, `swinv2_2026`) generalized evenly or better on 2025–2026 outputs (`+18.77 pp` and `+7.73 pp` higher Macro-F1 on modern generators than on legacy Defactify SD 2.1/SDXL slices), highlighting that cross-generator shift is bidirectional and depends on training-corpus alignment.

## 5. Runtime Latency Profile (`results/latency_profile.csv`)

- Single-image median latency across the full pipeline on RTX 4050 Laptop GPU + CPU:
  - Layer 1 metadata (`14.9 ms`) + Layer 2 forensics (`456.7 ms`) + Layer 3 four neural models (`386.7 + 433.4 + 105.4 + 399.7 ms`) = **`1.80 s` total median latency** (well within the `<= 5.0 s` interactive target).
