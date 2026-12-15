# Experimental Protocol and Baseline Configuration

Date: 2026-12-15

## 1. Benchmark Design

- **Target base sample size:** 600 to 1,000 balanced source images (50% real camera photographs, 50% AI-generated images).
- **Generator stratification:** Equal synthetic slices across at least 3 distinct generator families spanning legacy diffusion baselines (e.g., SD 1.5 / SDXL) and modern photorealistic architectures (e.g., FLUX.1, Midjourney v6, or SD3).
- **Source provenance:** Every external dataset row will record `image_id`, `label`, `generator_family`, `dataset_name`, `source_url`, `license`, and `date_captured` (YYYY-MM-DD).

## 2. Degradation Tiers (`D0` to `D3`)

- `D0` (Clean normalized baseline): Converted to 8-bit RGB, EXIF/metadata stripped, saved as lossless PNG to equalize container representation across real and synthetic groups.
- `D1` (Single-hop Instagram-like feed): Longest edge capped at 1080 px (aspect ratio preserved, Lanczos resampling), EXIF stripped, encoded as JPEG quality 80 with 4:2:0 chroma subsampling (`subsampling=2`).
- `D2` (Heavy compression + crop): 5% symmetrical center crop (retaining 95% width and 95% height), longest edge capped at 1080 px, EXIF stripped, encoded as WebP quality 60 (or JPEG quality 60 if WebP support is unavailable).
- `D3` (Two-hop social media reshare): Decoded `D1` image re-encoded a second time as JPEG quality 65 with 4:2:0 chroma subsampling.
- **Quality sweep (switch-point test):** Stratified validation subset evaluated at JPEG qualities `[95, 85, 75, 65, 55, 45, 40]` to identify the quality point where detector Macro-F1 crosses below 0.70.

## 3. Evaluation Metrics and Statistical Validation

- **Primary metrics:** Accuracy, Macro-F1, ROC-AUC, and False Positive Rate (FPR) on authentic photographs.
- **Uncertainty bounds:** 95% non-parametric bootstrap confidence intervals (1,000 resamples, fixed random seed `42`).
- **Paired hypothesis testing:** McNemar's test on binary predictions and Wilcoxon signed-rank test on per-sample error/probability margins (significance threshold `alpha = 0.05`).
- **Data split discipline:** Strict image-level stratified split (all degraded variants `D0`–`D3` of a source image remain in the same fold/split to prevent train-test leakage).
- **Engineering profiling:** Single-image wall-clock latency (median and p95 in milliseconds) and peak memory footprint per layer.
