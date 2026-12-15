# Scope Boundaries and Assumptions

Date: 2026-12-15

## In-Scope

1. Still RGB photographs only (real camera photographs vs. AI-generated photographs).
2. Public, reproducible multi-generator research datasets covering both legacy diffusion models (e.g., SD 1.5 / SDXL) and contemporary photorealistic generators (e.g., FLUX / Midjourney v6 / SD3).
3. Controlled format normalization prior to pixel-based detection to eliminate PNG-vs-JPEG file-format leakage.
4. Four-tier social media degradation simulation (`D0` normalized baseline, `D1` single-hop Instagram-style 1080 px JPEG Q80, `D2` 5% crop + WebP/JPEG Q60, `D3` two-hop reshare JPEG Q65) plus a JPEG quality sweep (`Q95` to `Q40`).
5. Three-layer open-source detection architecture:
   - Layer 1: EXIF, PNG chunk, and C2PA metadata inspection.
   - Layer 2: Classical signal forensics (2D FFT radial energy, ELA residual statistics, Laplacian noise variance).
   - Layer 3: Pretrained open-weight neural classifiers (inference only).
6. Calibrated meta-ensemble classifier trained strictly on held-out out-of-fold splits with compression indicators.
7. Statistical evaluation with 95% bootstrap confidence intervals, paired significance tests (McNemar / Wilcoxon), False Positive Rate analysis, and inference latency measurements.
8. Lightweight local interactive verification interface (Streamlit) for single and batch inspection.

## Explicit Out-of-Scope Exclusions

1. Training large deep vision models (ViT, CLIP, ConvNeXt) from scratch.
2. Video or audio deepfake detection.
3. Automated scraping of live Instagram or other social media user profiles (excluded due to platform Terms of Service, GDPR privacy rules, and link non-reproducibility).
4. Human-rater perception panels or crowdsourced surveys (deferred to future work).
5. Paid commercial detection APIs in the core evaluation pipeline (project operates at $0 monetary cost for full reproducibility).
6. Multi-user authentication, cloud billing, or production database infrastructure.

## Core Assumptions

- Controlled transcoding profiles (`D1` through `D3`) approximate the dominant lossy transformations applied by mainstream image-sharing platforms (metadata stripping, longest-edge capping at 1080 px, chroma subsampling, and lossy quantization).
- Metadata provenance checks (Layer 1) are executed on original incoming files before social media stripping; pixel-based detectors (Layers 2 and 3) operate strictly on normalized or degraded image tensors without file-extension hints.
