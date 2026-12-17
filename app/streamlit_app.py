"""Interactive Streamlit verification prototype for AI-generated image detection.

Automatically adapts memory strategy to hardware:
  - CUDA GPU available: caches all four neural detectors in VRAM (~1-2 s/image).
  - CPU-only environment (e.g., Streamlit Community Cloud): loads each detector
    sequentially and releases memory immediately after scoring to keep peak RAM
    near ~1.2-1.5 GB (~10-15 s/image after initial cache warm-up).

Run locally:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import gc
import sys
import time
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ai_image_detector.data.degradation import apply_degradation, normalize_image  # noqa: E402
from ai_image_detector.detectors.forensics import (  # noqa: E402
    extract_forensic_features,
    generate_forensic_visuals,
)
from ai_image_detector.detectors.metadata import inspect_image_bytes  # noqa: E402
from ai_image_detector.detectors.neural import DEFAULT_MODELS, NeuralDetector  # noqa: E402
from ai_image_detector.ensemble.meta_ensemble import load_ensemble_bundle  # noqa: E402

BUNDLE_PATH = REPO_ROOT / "results" / "models" / "ensemble_bundle.joblib"


@st.cache_resource(show_spinner="Loading pretrained open-weight neural detectors onto GPU...")
def _load_gpu_detectors() -> dict[str, NeuralDetector]:
    return {spec.key: NeuralDetector(spec, device="cuda") for spec in DEFAULT_MODELS}


@st.cache_resource
def _load_bundle():
    if BUNDLE_PATH.exists():
        return load_ensemble_bundle(BUNDLE_PATH)
    return None


def _run_layer3_inference(
    working_img: Image.Image,
) -> tuple[dict[str, float], dict[str, float], str]:
    """Run all 4 neural detectors using GPU cache or low-memory sequential CPU mode."""
    neural_scores: dict[str, float] = {}
    neural_lats: dict[str, float] = {}

    if torch.cuda.is_available():
        detectors = _load_gpu_detectors()
        for spec in DEFAULT_MODELS:
            p_ai, ms = detectors[spec.key].predict_single(working_img)
            neural_scores[f"p_{spec.key}"] = p_ai
            neural_lats[spec.key] = ms
        return neural_scores, neural_lats, "CUDA GPU (cached)"

    # Low-memory sequential CPU mode for cloud free tiers (1 model in RAM at a time).
    progress = st.progress(0, text="Running Layer 3 detectors sequentially (low-memory CPU mode)...")
    total = len(DEFAULT_MODELS)
    for idx, spec in enumerate(DEFAULT_MODELS, start=1):
        progress.progress(
            (idx - 1) / total,
            text=f"Running detector {idx}/{total}: {spec.key} ({spec.release_era})...",
        )
        detector = NeuralDetector(spec, device="cpu")
        p_ai, ms = detector.predict_single(working_img)
        neural_scores[f"p_{spec.key}"] = p_ai
        neural_lats[spec.key] = ms
        detector.unload()
        gc.collect()
    progress.empty()
    return neural_scores, neural_lats, "CPU (low-memory sequential)"


def main() -> None:
    st.set_page_config(
        page_title="AI vs. Real Photograph Verifier",
        layout="wide",
    )
    st.title("Multi-Layer AI Photograph Verification Prototype")
    st.caption(
        "Evaluates provenance metadata (Layer 1), classical frequency/compression forensics "
        "(Layer 2), and four open-weight neural detectors (Layer 3) combined in a calibrated ensemble."
    )

    with st.sidebar:
        st.header("Verification Controls")
        simulate_tier = st.selectbox(
            "Optional Social Media Simulation",
            options=[
                "None (Original Upload)",
                "D0 (Normalized)",
                "D1 (Instagram Q80)",
                "D2 (Crop + WebP Q60)",
                "D3 (2-Hop Q65)",
            ],
            index=0,
        )
        ensemble_choice = st.radio(
            "Ensemble Head",
            options=[
                "Calibrated Meta-Ensemble (GBDT)",
                "Calibrated Meta-Ensemble (LogReg)",
                "Neural Mean",
            ],
            index=0,
        )

    uploaded = st.file_uploader(
        "Upload a JPEG, PNG, or WebP photograph",
        type=["jpg", "jpeg", "png", "webp"],
    )
    if uploaded is None:
        st.info(
            "Upload an image above to inspect Layer 1 metadata, Layer 2 ELA/FFT maps, "
            "Layer 3 neural probabilities, and the calibrated ensemble verdict."
        )
        return

    raw_bytes = uploaded.read()
    t_start = time.perf_counter()

    # Layer 1 on original upload before any optional degradation simulation.
    meta_report = inspect_image_bytes(raw_bytes)
    with Image.open(BytesIO(raw_bytes)) as orig_img:
        orig_img.load()
        working_img = normalize_image(orig_img)
        working_bytes = raw_bytes
        if simulate_tier.startswith("D"):
            tier_code = simulate_tier.split(" ")[0]
            deg = apply_degradation(orig_img, tier_code)
            working_img = deg.image
            working_bytes = deg.encoded_bytes
            meta_report = inspect_image_bytes(working_bytes)

    width, height = working_img.size
    bpp = (len(working_bytes) * 8.0) / float(max(1, width * height))

    # Layer 2 forensics and visual maps.
    forensic_feats = extract_forensic_features(working_img)
    visuals = generate_forensic_visuals(working_img)

    # Layer 3 pretrained neural suite.
    neural_scores, neural_lats, runtime_mode = _run_layer3_inference(working_img)

    row_dict = {
        "bits_per_pixel": bpp,
        **forensic_feats,
        **neural_scores,
    }
    row_df = pd.DataFrame([row_dict])

    bundle = _load_bundle()
    if bundle is not None:
        ens_probs = bundle.predict_all(row_df)
        if ensemble_choice.endswith("(GBDT)"):
            final_prob = float(ens_probs["ensemble_gbdt"][0])
        elif ensemble_choice.endswith("(LogReg)"):
            final_prob = float(ens_probs["ensemble_logreg"][0])
        else:
            final_prob = float(ens_probs["neural_mean"][0])
        forensic_prob = float(ens_probs["forensic_rf"][0])
    else:
        final_prob = float(sum(neural_scores.values()) / len(neural_scores))
        forensic_prob = None

    total_ms = (time.perf_counter() - t_start) * 1000.0

    # Top verdict panel.
    col_img, col_verdict = st.columns([1.0, 1.4])
    with col_img:
        st.image(
            working_img,
            caption=f"Analyzed Image ({width}x{height} px, {bpp:.2f} bpp)",
            use_container_width=True,
        )

    with col_verdict:
        verdict = "Likely AI-Generated" if final_prob >= 0.50 else "Likely Real Photograph"
        if 0.40 <= final_prob <= 0.60:
            verdict = "Uncertain / Borderline (Manual Review Recommended)"
        st.subheader(f"Verdict: {verdict}")
        st.metric(
            "Calibrated AI Probability",
            f"{final_prob * 100.0:.1f}%",
            help="Probability of synthetic generation (0% = real, 100% = AI).",
        )
        st.caption(f"Total multi-layer analysis time: {total_ms / 1000.0:.2f} s ({runtime_mode})")

        if meta_report.provenance_status == "stripped_or_absent":
            st.warning(
                "Metadata Warning: EXIF and C2PA credentials are absent (typical after Instagram or messaging-app re-encoding). "
                "Verdict relies on pixel forensics and neural ensemble scores."
            )
        elif meta_report.provenance_status == "verified_ai_marker":
            st.error(
                f"Layer 1 Provenance Alert: Explicit AI generation marker detected ({', '.join(meta_report.ai_metadata_markers) or 'C2PA AI assertion'})."
            )
        elif meta_report.provenance_status == "camera_exif_present":
            st.success(
                f"Layer 1 Provenance: Camera EXIF detected ({meta_report.camera_make or ''} {meta_report.camera_model or ''})."
            )

        if forensic_feats["block_boundary_ratio"] > 1.08 or bpp < 1.2:
            st.info(
                f"Compression Indicator: Elevated JPEG/recompression signature detected "
                f"(8x8 blockiness = {forensic_feats['block_boundary_ratio']:.3f}, bpp = {bpp:.2f})."
            )

    st.divider()
    st.subheader("Per-Layer Diagnostic Breakdown")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Layer 1: Metadata & C2PA**")
        st.json(meta_report.to_dict())

    with c2:
        st.markdown("**Layer 2: ELA Residual Map & 2D FFT**")
        st.image(
            visuals.ela_heatmap,
            caption="Error Level Analysis (Q90 Residual)",
            use_container_width=True,
        )
        st.image(
            visuals.fft_spectrum,
            caption="2D FFT Log-Magnitude Spectrum",
            use_container_width=True,
        )

    with c3:
        st.markdown("**Layer 3: Individual Detector Scores**")
        rows = [
            {
                "Detector": spec.key,
                "Era": spec.release_era,
                "P(AI) %": round(neural_scores[f"p_{spec.key}"] * 100.0, 1),
                "Latency (ms)": round(neural_lats[spec.key], 1),
            }
            for spec in DEFAULT_MODELS
        ]
        if forensic_prob is not None:
            rows.insert(
                0,
                {
                    "Detector": "layer2_forensic_rf",
                    "Era": "classical",
                    "P(AI) %": round(forensic_prob * 100.0, 1),
                    "Latency (ms)": 0.0,
                },
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
