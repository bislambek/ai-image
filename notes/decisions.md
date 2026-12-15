# Architecture and Design Decisions Log

| Date | Decision | Rationale |
| :--- | :--- | :--- |
| 2026-12-15 | Enforce identical RGB format normalization (`D0`) before pixel-based detection | Prevents classifiers from exploiting file-format shortcuts (real camera JPEG vs. synthetic lossless PNG) rather than genuine generation artifacts. |
| 2026-12-15 | Model social media pipelines via deterministic 4-tier transcoding (`D0`–`D3`) + JPEG quality sweep | Guarantees 100% repeatability across runs while avoiding Terms of Service and GDPR issues associated with scraping live social media accounts. |
| 2026-12-15 | Implement dual-path C2PA inspection (`c2pa-python` primary + raw JUMBF/XMP marker fallback) | Supports cryptographic manifest inspection when `c2pa-python` is installed while keeping Layer 1 functional and testable in minimal Python environments. |
| 2026-12-15 | Use zero-cost open-source stack (`Pillow`, `SciPy`, `scikit-learn`, Hugging Face `transformers`, `Streamlit`) | Keeps the entire benchmark and interactive verification tool reproducible at $0 cost on standard student hardware or free Colab GPUs. |
| 2026-12-15 | Defer deep neural detector training from scratch in favor of calibrated meta-ensemble over pretrained models | Matches Master's Systems Analysis scope: quantifies real-world degradation of existing tools and tests whether lightweight cross-layer fusion improves reliability and false-positive control. |
