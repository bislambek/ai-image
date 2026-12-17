---
title: AI Photograph Verifier
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# AI-Generated vs. Real Photograph Detection Under Social Media Image Degradation

Master's thesis research repository (**47483 Computer Systems**, Riga Nordic University).
Author: **Islombek Bekmurodov** (Group `4740z`).
**Live Web Demo (Streamlit Community Cloud):** https://ai-image-t8myrsmgdbcopkvsryownd.streamlit.app/

## Research Overview

Modern photorealistic image generators (including diffusion and flow-matching architectures) produce synthetic photographs that are difficult to distinguish visually from camera captures. When images are shared through social media platforms such as Instagram, automated transcoding pipelines strip provenance metadata (EXIF and C2PA manifests), resize images, and apply lossy JPEG or WebP recompression.

This project evaluates the robustness of open-source AI image detection methods across controlled social media degradation tiers and implements a calibrated multi-layer verification pipeline combining:

1. **Layer 1 (Metadata and Provenance):** EXIF camera metadata parsing, PNG generation chunk inspection, and C2PA Content Credentials verification (`c2pa-python` with raw JUMBF/XMP fallback).
2. **Layer 2 (Classical Signal Forensics):** 14 interpretable features (2D FFT radial spectrum, Error Level Analysis residuals, Laplacian noise variance, inter-channel noise correlation, and 8x8 JPEG block-boundary ratio) plus ELA/FFT diagnostic visuals.
3. **Layer 3 (Pretrained Neural Detectors):** Comparative GPU inference across four open-weight Hugging Face models spanning 2024–2026 (`umm-maybe/AI-image-detector`, `Organika/sdxl-detector`, `Ateeqq/ai-vs-human-image-detector`, `haywoodsloan/ai-image-detector-deploy`).
4. **Calibrated Meta-Ensemble:** Degradation-aware Logistic Regression and Gradient Boosted classifiers trained strictly on scale-invariant features (`width` and `height` explicitly excluded to prevent resolution leakage) with image-level `GroupKFold` sigmoid calibration.

## Controlled Degradation Protocol

All benchmark images (600 base photographs: 300 real MS-COCO/DOCCI + 150 legacy SD 2.1/SDXL + 150 modern 2025–2026 FLUX.2-klein-9B/Midjourney v7/GPT-Image-1.5) undergo identical RGB format normalization before evaluation.

| Tier | Description | Resolution Rule | Encoding & Transforms | Metadata |
| :--- | :--- | :--- | :--- | :--- |
| `D0` | Format-normalized baseline | Original (RGB normalized) | Lossless PNG baseline | Stripped before pixel inference |
| `D1` | Single-hop social media feed | Longest edge <= 1080 px | JPEG quality 80, 4:2:0 subsampling | Stripped |
| `D2` | Heavy compression + crop | 5% center crop, longest edge <= 1080 px | WebP quality 60 (JPEG Q60 fallback) | Stripped |
| `D3` | Two-hop reshare loop | Output of `D1`, re-encoded | Second JPEG pass at quality 65 | Stripped |

## Key Executed Findings (`D1–D3` Degraded Test Split, `n = 720`, Leak-Free)

| Model | Macro-F1 (95% CI) | ROC-AUC | FPR (Real) | TPR (AI) |
| :--- | :---: | :---: | :---: | :---: |
| `forensic_rf` (Layer 2) | 0.775 (0.745–0.801) | 0.849 | 21.7% | 76.7% |
| `swin_legacy` (2024-01) | 0.535 (0.503–0.572) | 0.669 | 6.4% | 24.4% |
| `swin_sdxl` (2024-09) | 0.571 (0.536–0.606) | 0.731 | 61.9% | 80.0% |
| `siglip_2025` (2025-12) | 0.670 (0.633–0.702) | 0.786 | 16.4% | 51.9% |
| `swinv2_2026` (2026-08) | 0.707 (0.673–0.742) | 0.878 | 0.8% | 46.4% |
| `neural_mean` (Unweighted Avg) | 0.715 (0.683–0.751) | 0.858 | 9.2% | 54.2% |
| `ensemble_logreg` (Calibrated) | 0.820 (0.793–0.845) | 0.903 | 11.4% | 75.6% |
| **`ensemble_gbdt` (Calibrated)** | **0.865 (0.840–0.890)** | **0.938** | **12.2%** | **85.3%** |

Full tables, paired statistical tests (McNemar and Wilcoxon), JPEG quality switch-points (`Q95` to `Q40`), and figures are stored in `results/` and summarized in `notes/validation.md`.

## Repository Structure

```text
ai-image/
├── app/                        # Local interactive Streamlit verification prototype
├── data/manifest.csv           # 600-image benchmark manifest with source URLs & licenses
├── notes/                      # Scope, decisions, experiment setup, validation, citations
├── results/                    # Executed CSV/JSON metrics, calibrated bundle, PNG figures
├── scripts/                    # End-to-end benchmark runner and leak-free refit script
├── src/ai_image_detector/
│   ├── data/                   # Format normalization, degradation tiers, dataset builder
│   ├── detectors/              # Layer 1 metadata, Layer 2 forensics, Layer 3 neural suite
│   ├── ensemble/               # Calibrated degradation-aware meta-ensemble
│   └── eval/                   # Bootstrap CIs, McNemar/Wilcoxon tests, switch-points
├── tests/                      # Automated unit and regression tests (20 tests)
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Quick Start & Reproducibility

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Run automated unit and leakage-guard tests
pytest tests -v

# Reproduce full 600-image benchmark (D0-D3 + JPEG Q95-Q40 sweep)
python scripts/run_benchmark.py --batch-size 32

# Launch local interactive verification prototype
streamlit run app/streamlit_app.py
```

## Public Web Deployment (Streamlit Community Cloud & Docker)

- **Live Hosted Prototype (\$0):** https://ai-image-t8myrsmgdbcopkvsryownd.streamlit.app/
- On CPU-only cloud hosts (such as Streamlit Community Cloud, Python 3.12), `app/streamlit_app.py` automatically switches to **low-memory sequential inference mode** (loading, scoring, and releasing each neural model one at a time) together with the CPU-only PyTorch wheel pinned in `requirements.txt`, keeping peak RAM near 1.2–1.5 GB.
- For custom containerized deployments, a CPU-optimized `Dockerfile`, `.dockerignore`, and `requirements-space.txt` (port `7860`) are also included.

## Development Milestones

- [x] Repository scaffold, scope documentation, and experimental protocol
- [x] Leakage-free format normalizer, 4-tier social media degradation simulator, and Layer 1 metadata/C2PA parser with unit tests
- [x] Stratified 600-image public dataset manifest (`Defactify` + `OpenFake`) and Layer 2 classical forensic feature extractor
- [x] Layer 3 open-weight neural detector suite (4 Hugging Face models) and calibrated scale-invariant meta-ensemble
- [x] Controlled GPU benchmark execution, bootstrap confidence intervals, McNemar/Wilcoxon tests, resolution-leakage audit, publication charts, and local Streamlit prototype
