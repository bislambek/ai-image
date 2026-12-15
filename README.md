# AI-Generated vs. Real Photograph Detection Under Social Media Image Degradation

Master's thesis research repository (**47483 Computer Systems**, Riga Nordic University).
Author: **Islombek Bekmurodov** (Group `4740z`).

## Research Overview

Modern photorealistic image generators (including flow-matching and diffusion architectures) produce synthetic photographs that are difficult to distinguish visually from camera captures. When images are shared through social media platforms such as Instagram, automated transcoding pipelines strip provenance metadata (EXIF and C2PA manifests), resize images, and apply lossy JPEG or WebP recompression.

This project investigates the robustness of open-source AI image detection methods across controlled social media degradation tiers and implements a calibrated multi-layer verification pipeline combining:

1. **Layer 1 (Metadata and Provenance):** EXIF camera metadata parsing, PNG generation chunk inspection, and C2PA Content Credentials checks.
2. **Layer 2 (Classical Signal Forensics):** 2D FFT high-frequency spectral features, Error Level Analysis (ELA) residuals, and noise variance statistics.
3. **Layer 3 (Pretrained Neural Detectors):** Comparative inference across multiple open-weight Vision Transformer and CLIP-based classifiers.
4. **Ensemble Layer:** A calibrated, degradation-aware meta-classifier designed to stabilize Macro-F1 and limit false-positive flags on authentic compressed photographs.

## Controlled Degradation Protocol

All benchmark images undergo identical format normalization prior to evaluation so file-format artifacts (such as real camera JPEG vs. synthetic PNG) do not bias detectors.

| Tier | Description | Resolution Rule | Encoding & Transforms | Metadata |
| :--- | :--- | :--- | :--- | :--- |
| `D0` | Format-normalized baseline | Original (RGB normalized) | Lossless PNG baseline | Stripped before pixel inference |
| `D1` | Single-hop social media feed | Longest edge <= 1080 px | JPEG quality 80, 4:2:0 subsampling | Stripped |
| `D2` | Heavy compression + crop | 5% center crop, longest edge <= 1080 px | WebP quality 60 (JPEG Q60 fallback) | Stripped |
| `D3` | Two-hop reshare loop | Output of `D1`, re-encoded | Second JPEG pass at quality 65 | Stripped |

An additional JPEG quality sweep (`Q95` down to `Q40`) is included to measure compression switch-points where detector reliability drops sharply.

## Repository Structure

```text
ai-image/
├── notes/                      # Scope boundaries, design decisions, experiment protocol
├── src/ai_image_detector/
│   ├── data/                   # Format normalization and degradation simulator
│   ├── detectors/              # Metadata, forensic, and neural detection layers
│   ├── ensemble/               # Calibrated meta-classifier (upcoming)
│   └── eval/                   # Metrics, bootstrap CIs, significance tests (upcoming)
├── tests/                      # Automated unit and regression tests
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Quick Start

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Run the automated test suite (works with either `unittest` or `pytest`):

```bash
python -m unittest discover -s tests -v
```

## Development Milestones

- [x] Repository scaffold, scope documentation, and experimental protocol
- [x] Leakage-free format normalizer, 4-tier social media degradation simulator, and Layer 1 metadata/C2PA parser with unit tests
- [ ] Public multi-generator dataset acquisition manifest and classical forensic feature extractor (Layer 2)
- [ ] Pretrained open-weight neural detector wrappers (Layer 3) and calibrated ensemble
- [ ] Controlled benchmark execution, bootstrap confidence intervals, McNemar/Wilcoxon tests, and local Streamlit verification prototype
