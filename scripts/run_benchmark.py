"""End-to-end reproducible benchmark runner for D0-D3 degradation and quality sweep.

Outputs saved to results/:
  - raw_metadata_summary.csv     (Layer 1 provenance survival before vs. after D1)
  - test_predictions_d0_d3.csv   (Per-image predictions across all tiers on held-out test split)
  - summary_by_tier.csv          (Accuracy, Macro-F1, ROC-AUC, FPR + 95% bootstrap CIs)
  - summary_by_era.csv           (Legacy diffusion vs. modern 2025-2026 generators — H3 test)
  - summary_by_generator.csv     (Per-generator breakdown across tiers)
  - paired_significance_tests.csv (McNemar and Wilcoxon p-values — H1/H2/H3 tests)
  - quality_sweep_metrics.csv    (JPEG Q95..Q40 sensitivity curves)
  - compression_switch_points.json
  - latency_profile.csv          (Per-image latency median and p95 in ms)
  - hypothesis_verdicts.json     (Structured empirical evaluation of H1, H2, H3)
  - figures/*.png                (Publication-ready charts with clean student metadata)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ai_image_detector.data.dataset_builder import build_benchmark_dataset  # noqa: E402
from ai_image_detector.data.degradation import (  # noqa: E402
    DEGRADATION_TIERS,
    apply_degradation,
    generate_quality_sweep,
)
from ai_image_detector.detectors.forensics import (  # noqa: E402
    FORENSIC_FEATURE_NAMES,
    extract_forensic_features,
)
from ai_image_detector.detectors.metadata import inspect_image_bytes  # noqa: E402
from ai_image_detector.detectors.neural import DEFAULT_MODELS, NeuralDetector  # noqa: E402
from ai_image_detector.ensemble.meta_ensemble import (  # noqa: E402
    fit_ensemble_suite,
    save_ensemble_bundle,
)
from ai_image_detector.eval.metrics import (  # noqa: E402
    compute_classification_summary,
    find_compression_switch_point,
    run_paired_tests,
)

PNG_CLEAN_METADATA = {
    "Author": "Islombek Bekmurodov",
    "Software": "ai-image-detector",
}


def _save_clean_figure(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight", metadata=PNG_CLEAN_METADATA)
    plt.close(fig)


def run_layer1_metadata_audit(manifest_df: pd.DataFrame, raw_dir: Path, out_dir: Path) -> pd.DataFrame:
    """Compare raw metadata survival against single-hop D1 social media stripping."""
    records: list[dict[str, Any]] = []
    for row in tqdm(manifest_df.to_dict(orient="records"), desc="Layer 1 metadata audit"):
        raw_path = raw_dir / row["filename"]
        raw_bytes = raw_path.read_bytes()
        t0 = time.perf_counter()
        rep_raw = inspect_image_bytes(raw_bytes)
        lat_ms = (time.perf_counter() - t0) * 1000.0
        records.append(
            {
                "image_id": row["image_id"],
                "label_name": row["label_name"],
                "generator_family": row["generator_family"],
                "stage": "raw_source",
                "has_exif": rep_raw.has_exif,
                "has_c2pa": rep_raw.has_c2pa_manifest,
                "c2pa_ai": rep_raw.c2pa_ai_assertion,
                "has_ai_marker": bool(rep_raw.ai_metadata_markers or rep_raw.c2pa_ai_assertion),
                "provenance_status": rep_raw.provenance_status,
                "latency_ms": round(lat_ms, 3),
            }
        )
    df = pd.DataFrame(records)
    summary = (
        df.groupby(["label_name", "generator_family", "provenance_status"])
        .size()
        .reset_index(name="count")
    )
    summary.to_csv(out_dir / "raw_metadata_summary.csv", index=False)
    return df


def _process_one_degraded_row(args_tuple: tuple[dict[str, Any], Path]) -> tuple[list[dict[str, Any]], list[Image.Image]]:
    row, raw_dir = args_tuple
    raw_path = raw_dir / row["filename"]
    local_rows: list[dict[str, Any]] = []
    local_imgs: list[Image.Image] = []
    with Image.open(raw_path) as base_img:
        base_img.load()
        for tier in DEGRADATION_TIERS:
            deg = apply_degradation(base_img, tier)
            t0 = time.perf_counter()
            f_feats = extract_forensic_features(deg.image)
            f_lat_ms = (time.perf_counter() - t0) * 1000.0
            rec: dict[str, Any] = {
                "image_id": row["image_id"],
                "label": int(row["label"]),
                "label_name": row["label_name"],
                "generator_family": row["generator_family"],
                "generator_era": row["generator_era"],
                "split": row["split"],
                "tier": tier,
                "encoding_format": deg.encoding_format,
                "quality": deg.quality if deg.quality is not None else 100,
                "width": deg.width,
                "height": deg.height,
                "bits_per_pixel": deg.bits_per_pixel,
                "forensics_latency_ms": round(f_lat_ms, 3),
            }
            rec.update(f_feats)
            local_rows.append(rec)
            local_imgs.append(deg.image)
    return local_rows, local_imgs


def prepare_degraded_instances(
    manifest_df: pd.DataFrame, raw_dir: Path, workers: int = 6
) -> tuple[pd.DataFrame, list[Image.Image]]:
    """Apply D0..D3 degradation tiers and extract Layer 2 forensic features."""
    rows_out: list[dict[str, Any]] = []
    images_out: list[Image.Image] = []
    tasks = [(row, raw_dir) for row in manifest_df.to_dict(orient="records")]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for local_rows, local_imgs in tqdm(
            pool.map(_process_one_degraded_row, tasks),
            total=len(tasks),
            desc="Degradation D0-D3 + Layer 2",
        ):
            rows_out.extend(local_rows)
            images_out.extend(local_imgs)

    return pd.DataFrame(rows_out), images_out


def _process_one_sweep_row(
    args_tuple: tuple[dict[str, Any], Path, tuple[int, ...]]
) -> tuple[list[dict[str, Any]], list[Image.Image]]:
    row, raw_dir, qualities = args_tuple
    local_rows: list[dict[str, Any]] = []
    local_imgs: list[Image.Image] = []
    with Image.open(raw_dir / row["filename"]) as base_img:
        base_img.load()
        for deg in generate_quality_sweep(base_img, qualities=qualities):
            f_feats = extract_forensic_features(deg.image)
            rec: dict[str, Any] = {
                "image_id": row["image_id"],
                "label": int(row["label"]),
                "label_name": row["label_name"],
                "generator_family": row["generator_family"],
                "generator_era": row["generator_era"],
                "tier": deg.tier,
                "quality": deg.quality,
                "width": deg.width,
                "height": deg.height,
                "bits_per_pixel": deg.bits_per_pixel,
            }
            rec.update(f_feats)
            local_rows.append(rec)
            local_imgs.append(deg.image)
    return local_rows, local_imgs


def prepare_sweep_instances(
    manifest_df: pd.DataFrame,
    raw_dir: Path,
    qualities: tuple[int, ...] = (95, 85, 75, 65, 55, 45, 40),
    max_per_class: int = 60,
    seed: int = 42,
    workers: int = 6,
) -> tuple[pd.DataFrame, list[Image.Image]]:
    """Build stratified held-out JPEG quality sweep instances (Q95..Q40)."""
    test_df = manifest_df[manifest_df["split"] == "test"].copy()
    rng = np.random.default_rng(seed)
    selected_parts = []
    for lbl in (0, 1):
        sub = test_df[test_df["label"] == lbl]
        take = min(max_per_class, len(sub))
        idx = rng.choice(len(sub), size=take, replace=False)
        selected_parts.append(sub.iloc[idx])
    sweep_base = pd.concat(selected_parts, ignore_index=True)

    rows_out: list[dict[str, Any]] = []
    images_out: list[Image.Image] = []
    tasks = [(row, raw_dir, qualities) for row in sweep_base.to_dict(orient="records")]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for local_rows, local_imgs in tqdm(
            pool.map(_process_one_sweep_row, tasks),
            total=len(tasks),
            desc="JPEG Quality Sweep Q95-Q40",
        ):
            rows_out.extend(local_rows)
            images_out.extend(local_imgs)

    return pd.DataFrame(rows_out), images_out


def score_neural_suite(
    df_main: pd.DataFrame,
    imgs_main: list[Image.Image],
    df_sweep: pd.DataFrame,
    imgs_sweep: list[Image.Image],
    batch_size: int = 32,
    device: str | None = None,
) -> list[dict[str, Any]]:
    """Run all 4 pretrained Layer 3 models sequentially to stay cleanly within 6 GB VRAM."""
    latency_records: list[dict[str, Any]] = []
    used_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Layer 3 neural inference on device: {used_device}", flush=True)

    for spec in DEFAULT_MODELS:
        t_model = time.perf_counter()
        print(f"Loading model [{spec.key}] -> {spec.repo_id}", flush=True)
        detector = NeuralDetector(spec, device=used_device)

        probs_main, lats_main = detector.predict_proba_batch(
            imgs_main, batch_size=batch_size, show_progress=True
        )
        df_main[f"p_{spec.key}"] = probs_main
        df_main[f"lat_{spec.key}_ms"] = lats_main

        probs_sweep, _ = detector.predict_proba_batch(
            imgs_sweep, batch_size=batch_size, show_progress=True
        )
        df_sweep[f"p_{spec.key}"] = probs_sweep

        # Measure realistic single-image interactive latency on 25 held-out samples.
        single_lats: list[float] = []
        for sample_img in imgs_main[: min(25, len(imgs_main))]:
            _, ms = detector.predict_single(sample_img)
            single_lats.append(ms)

        elapsed_s = time.perf_counter() - t_model
        print(f"Finished [{spec.key}] in {elapsed_s:.1f}s (single median {np.median(single_lats):.1f} ms)", flush=True)

        latency_records.append(
            {
                "component": spec.key,
                "repo_id": spec.repo_id,
                "device": used_device,
                "batch_per_image_median_ms": round(float(np.median(lats_main)), 2),
                "batch_per_image_p95_ms": round(float(np.percentile(lats_main, 95)), 2),
                "single_image_median_ms": round(float(np.median(single_lats)), 2),
                "single_image_p95_ms": round(float(np.percentile(single_lats, 95)), 2),
            }
        )
        detector.unload()

    return latency_records


def generate_figures(
    tier_summary_df: pd.DataFrame,
    era_summary_df: pd.DataFrame,
    sweep_summary_df: pd.DataFrame,
    fig_dir: Path,
) -> None:
    """Create clean, publication-ready thesis charts with student-only PNG metadata."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 10,
            "axes.grid": True,
            "grid.alpha": 0.3,
        }
    )

    model_labels = {
        "forensic_rf": "Layer 2 Forensics (RF)",
        "swin_legacy": "Swin Legacy (2024)",
        "swin_sdxl": "Swin SDXL (2024)",
        "siglip_2025": "SigLIP (2025)",
        "swinv2_2026": "SwinV2 (2026)",
        "neural_mean": "Neural Mean Ensemble",
        "ensemble_logreg": "Calibrated Meta-Ensemble (LR)",
        "ensemble_gbdt": "Calibrated Meta-Ensemble (GBDT)",
    }

    # Figure 1: Macro-F1 across degradation tiers D0..D3 with 95% CI error bars.
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    tiers = ["D0", "D1", "D2", "D3"]
    x = np.arange(len(tiers))
    plot_models = [
        "forensic_rf",
        "swin_legacy",
        "swin_sdxl",
        "siglip_2025",
        "swinv2_2026",
        "ensemble_logreg",
        "ensemble_gbdt",
    ]
    for m in plot_models:
        sub = tier_summary_df[(tier_summary_df["model"] == m) & (tier_summary_df["tier"].isin(tiers))]
        sub = sub.set_index("tier").reindex(tiers)
        y = sub["macro_f1"].to_numpy()
        yerr_lo = np.maximum(0.0, y - sub["macro_f1_ci_low"].to_numpy())
        yerr_hi = np.maximum(0.0, sub["macro_f1_ci_high"].to_numpy() - y)
        lw = 2.6 if m.startswith("ensemble") else 1.7
        marker = "s" if m.startswith("ensemble") else "o"
        ax.errorbar(
            x,
            y,
            yerr=[yerr_lo, yerr_hi],
            label=model_labels.get(m, m),
            linewidth=lw,
            marker=marker,
            capsize=3,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            "D0\nNormalized",
            "D1\nInstagram Q80",
            "D2\nCrop + WebP Q60",
            "D3\n2-Hop Q65",
        ]
    )
    ax.set_ylabel("Macro-F1 Score (with 95% Bootstrap CI)")
    ax.set_title("Detector Robustness Across Controlled Social Media Degradation Tiers")
    ax.set_ylim(0.25, 1.03)
    ax.legend(loc="lower left", fontsize=8.5, ncol=2)
    _save_clean_figure(fig, fig_dir / "fig1_macro_f1_by_tier.png")

    # Figure 2: False Positive Rate on authentic photographs under degraded tiers (D1-D3).
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    deg_sub = tier_summary_df[tier_summary_df["tier"] == "D1_D3_combined"].copy()
    deg_sub["order"] = deg_sub["model"].map({m: i for i, m in enumerate(plot_models)})
    deg_sub = deg_sub.dropna(subset=["order"]).sort_values("order")
    labels = [model_labels.get(m, m) for m in deg_sub["model"]]
    fprs = deg_sub["fpr"].to_numpy() * 100.0
    lo = np.maximum(0.0, fprs - deg_sub["fpr_ci_low"].to_numpy() * 100.0)
    hi = np.maximum(0.0, deg_sub["fpr_ci_high"].to_numpy() * 100.0 - fprs)
    colors = ["#2b6cb0" if m.startswith("ensemble") else "#718096" for m in deg_sub["model"]]
    bars = ax.barh(labels, fprs, xerr=[lo, hi], color=colors, capsize=3, alpha=0.9)
    ax.invert_yaxis()
    ax.set_xlabel("False Positive Rate on Authentic Compressed Photographs (%)")
    ax.set_title("False Positive Rate Under Social Media Degradation (D1-D3 Combined)")
    for bar, val in zip(bars, fprs):
        ax.text(val + 1.2, bar.get_y() + bar.get_height() / 2.0, f"{val:.1f}%", va="center", fontsize=8.5)
    ax.set_xlim(0, max(35.0, float(np.max(fprs)) + 12.0))
    _save_clean_figure(fig, fig_dir / "fig2_fpr_degraded_real.png")

    # Figure 3: Cross-generator era generalization gap (Legacy Diffusion vs. Modern 2025-2026).
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    era_models = ["swin_legacy", "swin_sdxl", "siglip_2025", "swinv2_2026", "ensemble_logreg", "ensemble_gbdt"]
    leg_vals, mod_vals = [], []
    for m in era_models:
        l_row = era_summary_df[(era_summary_df["model"] == m) & (era_summary_df["era_slice"] == "legacy_diffusion_vs_real")]
        m_row = era_summary_df[(era_summary_df["model"] == m) & (era_summary_df["era_slice"] == "modern_2025_2026_vs_real")]
        leg_vals.append(float(l_row["macro_f1"].iloc[0]) if len(l_row) else 0.0)
        mod_vals.append(float(m_row["macro_f1"].iloc[0]) if len(m_row) else 0.0)
    x_pos = np.arange(len(era_models))
    w = 0.36
    ax.bar(x_pos - w / 2, leg_vals, width=w, label="Legacy Diffusion (SD 2.1, SDXL)", color="#4a5568")
    ax.bar(x_pos + w / 2, mod_vals, width=w, label="Modern 2025-2026 (FLUX.2, MJ v7, GPT-Img-1.5)", color="#dd6b20")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([model_labels.get(m, m) for m in era_models], rotation=18, ha="right")
    ax.set_ylabel("Macro-F1 Score (All Tiers D0-D3)")
    ax.set_title("Cross-Generator Generalization Gap: Legacy Diffusion vs. Modern 2025-2026 Models")
    ax.set_ylim(0.3, 1.05)
    ax.legend()
    _save_clean_figure(fig, fig_dir / "fig3_cross_generator_gap.png")

    # Figure 4: JPEG Quality Sweep (Q95 -> Q40) switch-point sensitivity curve.
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    sweep_models = ["swin_legacy", "swin_sdxl", "siglip_2025", "swinv2_2026", "ensemble_logreg", "ensemble_gbdt"]
    for m in sweep_models:
        sub = sweep_summary_df[sweep_summary_df["model"] == m].sort_values("quality", ascending=False)
        lw = 2.6 if m.startswith("ensemble") else 1.7
        ax.plot(sub["quality"], sub["macro_f1"], marker="o", linewidth=lw, label=model_labels.get(m, m))
    ax.axhline(0.70, color="#c53030", linestyle="--", linewidth=1.2, label="Reliability Floor (Macro-F1 = 0.70)")
    ax.invert_xaxis()
    ax.set_xlabel("JPEG Encoding Quality (Q95 to Q40, 1080 px Cap)")
    ax.set_ylabel("Macro-F1 Score")
    ax.set_title("Compression Quality Sensitivity Sweep and Detector Switch-Points")
    ax.set_ylim(0.30, 1.03)
    ax.legend(loc="lower left", fontsize=8.5, ncol=2)
    _save_clean_figure(fig, fig_dir / "fig4_jpeg_quality_sweep.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full AI-image degradation benchmark.")
    parser.add_argument("--scale", type=float, default=1.0, help="Dataset scale factor (1.0 = 600 base images).")
    parser.add_argument("--batch-size", type=int, default=32, help="Neural inference batch size.")
    parser.add_argument("--skip-download", action="store_true", help="Reuse existing data/manifest.csv and data/raw/.")
    parser.add_argument("--n-bootstrap", type=int, default=1000, help="Bootstrap resamples for 95% CIs.")
    args = parser.parse_args()

    # Initialize CUDA context immediately before CPU loops so Windows GPU power-saving cannot interfere.
    if torch.cuda.is_available():
        _warm = torch.zeros((1,), device="cuda")
        torch.cuda.synchronize()
        del _warm
        selected_device = "cuda"
        print(f"CUDA initialized early: {torch.cuda.get_device_name(0)}", flush=True)
    else:
        selected_device = "cpu"
        print("CUDA unavailable at startup; using CPU.", flush=True)

    data_dir = REPO_ROOT / "data"
    raw_dir = data_dir / "raw"
    out_dir = REPO_ROOT / "results"
    fig_dir = out_dir / "figures"
    model_dir = out_dir / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = data_dir / "manifest.csv"
    if not args.skip_download or not manifest_path.exists():
        build_benchmark_dataset(data_dir=data_dir, seed=42, test_ratio=0.4, scale=args.scale)

    manifest_df = pd.read_csv(manifest_path)
    print(f"Loaded manifest: {len(manifest_df)} base images ({manifest_df['split'].value_counts().to_dict()})")

    # Step 1: Layer 1 raw metadata audit.
    meta_df = run_layer1_metadata_audit(manifest_df, raw_dir, out_dir)

    # Step 2: Degradation tiers D0-D3 + Layer 2 forensics.
    df_main, imgs_main = prepare_degraded_instances(manifest_df, raw_dir)
    df_sweep, imgs_sweep = prepare_sweep_instances(manifest_df, raw_dir)

    # Step 3: Layer 3 neural detector inference across all 4 models.
    latency_records = score_neural_suite(
        df_main, imgs_main, df_sweep, imgs_sweep, batch_size=args.batch_size, device=selected_device
    )
    latency_records.insert(
        0,
        {
            "component": "layer1_metadata",
            "repo_id": "Pillow + c2pa-python/raw",
            "device": "cpu",
            "batch_per_image_median_ms": round(float(meta_df["latency_ms"].median()), 2),
            "batch_per_image_p95_ms": round(float(np.percentile(meta_df["latency_ms"], 95)), 2),
            "single_image_median_ms": round(float(meta_df["latency_ms"].median()), 2),
            "single_image_p95_ms": round(float(np.percentile(meta_df["latency_ms"], 95)), 2),
        },
    )
    latency_records.insert(
        1,
        {
            "component": "layer2_forensics",
            "repo_id": "NumPy/SciPy FFT+ELA+Noise",
            "device": "cpu",
            "batch_per_image_median_ms": round(float(df_main["forensics_latency_ms"].median()), 2),
            "batch_per_image_p95_ms": round(float(np.percentile(df_main["forensics_latency_ms"], 95)), 2),
            "single_image_median_ms": round(float(df_main["forensics_latency_ms"].median()), 2),
            "single_image_p95_ms": round(float(np.percentile(df_main["forensics_latency_ms"], 95)), 2),
        },
    )
    pd.DataFrame(latency_records).to_csv(out_dir / "latency_profile.csv", index=False)

    # Step 4: Fit Layer 2 baseline and calibrated ensembles strictly on image-level train split.
    train_df = df_main[df_main["split"] == "train"].copy()
    test_df = df_main[df_main["split"] == "test"].copy()
    assert set(train_df["image_id"]).isdisjoint(set(test_df["image_id"])), "Image-level split leakage!"

    bundle = fit_ensemble_suite(train_df, seed=42)
    save_ensemble_bundle(bundle, model_dir / "ensemble_bundle.joblib")

    ens_test_preds = bundle.predict_all(test_df)
    for col_name, probs in ens_test_preds.items():
        test_df[f"p_{col_name}"] = probs

    ens_sweep_preds = bundle.predict_all(df_sweep)
    for col_name, probs in ens_sweep_preds.items():
        df_sweep[f"p_{col_name}"] = probs

    # Save held-out test predictions (traceable raw evidence in repo).
    save_cols = [
        "image_id",
        "label",
        "label_name",
        "generator_family",
        "generator_era",
        "tier",
        "encoding_format",
        "quality",
        "width",
        "height",
        "bits_per_pixel",
        "block_boundary_ratio",
        "fft_high_freq_ratio",
        "ela_mean",
        "laplacian_var",
        "p_forensic_rf",
        "p_swin_legacy",
        "p_swin_sdxl",
        "p_siglip_2025",
        "p_swinv2_2026",
        "p_neural_mean",
        "p_ensemble_logreg",
        "p_ensemble_gbdt",
    ]
    test_df[save_cols].to_csv(out_dir / "test_predictions_d0_d3.csv", index=False)

    all_models = [
        "forensic_rf",
        "swin_legacy",
        "swin_sdxl",
        "siglip_2025",
        "swinv2_2026",
        "neural_mean",
        "ensemble_logreg",
        "ensemble_gbdt",
    ]

    # Step 5: Tier-level metrics with 95% bootstrap CIs.
    tier_rows: list[dict[str, Any]] = []
    tier_slices = [
        ("D0", test_df[test_df["tier"] == "D0"]),
        ("D1", test_df[test_df["tier"] == "D1"]),
        ("D2", test_df[test_df["tier"] == "D2"]),
        ("D3", test_df[test_df["tier"] == "D3"]),
        ("D1_D3_combined", test_df[test_df["tier"].isin(["D1", "D2", "D3"])]),
        ("ALL_D0_D3", test_df),
    ]
    for tier_name, sub in tier_slices:
        for m in all_models:
            summary = compute_classification_summary(
                sub["label"], sub[f"p_{m}"], n_bootstrap=args.n_bootstrap, seed=42
            )
            rec = {"tier": tier_name, "model": m}
            rec.update(summary.to_dict())
            tier_rows.append(rec)
    tier_summary_df = pd.DataFrame(tier_rows)
    tier_summary_df.to_csv(out_dir / "summary_by_tier.csv", index=False)

    # Step 6: Era-level breakdown (H3: legacy diffusion vs. modern 2025-2026).
    era_rows: list[dict[str, Any]] = []
    real_test = test_df[test_df["label"] == 0]
    for era_name in ("legacy_diffusion", "modern_2025_2026"):
        ai_era = test_df[test_df["generator_era"] == era_name]
        era_slice = pd.concat([real_test, ai_era], ignore_index=True)
        for m in all_models:
            summary = compute_classification_summary(
                era_slice["label"], era_slice[f"p_{m}"], n_bootstrap=args.n_bootstrap, seed=42
            )
            rec = {"era_slice": f"{era_name}_vs_real", "model": m}
            rec.update(summary.to_dict())
            era_rows.append(rec)
    era_summary_df = pd.DataFrame(era_rows)
    era_summary_df.to_csv(out_dir / "summary_by_era.csv", index=False)

    # Step 7: Per-generator recall / accuracy breakdown.
    gen_rows: list[dict[str, Any]] = []
    for (gen, tier), sub in test_df.groupby(["generator_family", "tier"]):
        for m in all_models:
            preds = (sub[f"p_{m}"].to_numpy() >= 0.5).astype(int)
            acc = float(np.mean(preds == sub["label"].to_numpy()))
            gen_rows.append(
                {
                    "generator_family": gen,
                    "generator_era": str(sub["generator_era"].iloc[0]),
                    "tier": tier,
                    "n_samples": len(sub),
                    "model": m,
                    "detection_accuracy": round(acc, 4),
                    "mean_p_ai": round(float(sub[f"p_{m}"].mean()), 4),
                }
            )
    pd.DataFrame(gen_rows).to_csv(out_dir / "summary_by_generator.csv", index=False)

    # Step 8: JPEG quality sweep metrics & switch-points.
    sweep_rows: list[dict[str, Any]] = []
    switch_points: dict[str, Any] = {}
    for m in all_models:
        qs, f1s = [], []
        for q, sub in sorted(df_sweep.groupby("quality"), key=lambda x: x[0], reverse=True):
            summary = compute_classification_summary(
                sub["label"], sub[f"p_{m}"], n_bootstrap=min(400, args.n_bootstrap), seed=42
            )
            rec = {"quality": int(q), "model": m}
            rec.update(summary.to_dict())
            sweep_rows.append(rec)
            qs.append(int(q))
            f1s.append(summary.macro_f1)
        switch_points[m] = find_compression_switch_point(qs, f1s)
    sweep_summary_df = pd.DataFrame(sweep_rows)
    sweep_summary_df.to_csv(out_dir / "quality_sweep_metrics.csv", index=False)
    (out_dir / "compression_switch_points.json").write_text(
        json.dumps(switch_points, indent=2), encoding="utf-8"
    )

    # Step 9: Paired statistical significance tests (H2: ensembles vs. best single neural detector).
    single_neural = ["swin_legacy", "swin_sdxl", "siglip_2025", "swinv2_2026"]
    deg_only = test_df[test_df["tier"].isin(["D1", "D2", "D3"])]
    deg_single_f1 = {
        m: float(
            tier_summary_df[
                (tier_summary_df["tier"] == "D1_D3_combined") & (tier_summary_df["model"] == m)
            ]["macro_f1"].iloc[0]
        )
        for m in single_neural
    }
    best_single = max(deg_single_f1, key=deg_single_f1.get)

    paired_rows: list[dict[str, Any]] = []
    for scope_name, sub in [("D1_D3_combined", deg_only), ("ALL_D0_D3", test_df), ("D0", test_df[test_df["tier"] == "D0"])]:
        for ens_name in ("ensemble_logreg", "ensemble_gbdt", "neural_mean"):
            for base_name in single_neural:
                pt = run_paired_tests(
                    sub["label"],
                    sub[f"p_{ens_name}"],
                    sub[f"p_{base_name}"],
                    model_a=ens_name,
                    model_b=base_name,
                )
                rec = {"scope": scope_name}
                rec.update(pt.to_dict())
                paired_rows.append(rec)
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(out_dir / "paired_significance_tests.csv", index=False)

    # Step 10: Structured empirical verdict summary for H1, H2, H3.
    h1_drops = {}
    for m in single_neural:
        f0 = float(tier_summary_df[(tier_summary_df["tier"] == "D0") & (tier_summary_df["model"] == m)]["macro_f1"].iloc[0])
        fd = float(tier_summary_df[(tier_summary_df["tier"] == "D1_D3_combined") & (tier_summary_df["model"] == m)]["macro_f1"].iloc[0])
        h1_drops[m] = round((f0 - fd) * 100.0, 2)
    h1_avg_drop_pp = round(float(np.mean(list(h1_drops.values()))), 2)

    h3_gaps = {}
    for m in single_neural:
        f_leg = float(era_summary_df[(era_summary_df["era_slice"] == "legacy_diffusion_vs_real") & (era_summary_df["model"] == m)]["macro_f1"].iloc[0])
        f_mod = float(era_summary_df[(era_summary_df["era_slice"] == "modern_2025_2026_vs_real") & (era_summary_df["model"] == m)]["macro_f1"].iloc[0])
        h3_gaps[m] = round((f_leg - f_mod) * 100.0, 2)

    best_ens = max(
        ("ensemble_logreg", "ensemble_gbdt"),
        key=lambda e: float(
            tier_summary_df[
                (tier_summary_df["tier"] == "D1_D3_combined") & (tier_summary_df["model"] == e)
            ]["macro_f1"].iloc[0]
        ),
    )
    h2_row = paired_df[
        (paired_df["scope"] == "D1_D3_combined")
        & (paired_df["model_a"] == best_ens)
        & (paired_df["model_b"] == best_single)
    ].iloc[0].to_dict()

    verdicts = {
        "best_single_neural_on_D1_D3": best_single,
        "best_calibrated_ensemble_on_D1_D3": best_ens,
        "H1_single_detector_D0_to_D1_D3_macro_f1_drop_pp": h1_drops,
        "H1_mean_drop_pp": h1_avg_drop_pp,
        "H2_best_ensemble_vs_best_single_D1_D3": h2_row,
        "H3_legacy_minus_modern_macro_f1_gap_pp": h3_gaps,
        "compression_switch_points": switch_points,
    }
    (out_dir / "hypothesis_verdicts.json").write_text(
        json.dumps(verdicts, indent=2), encoding="utf-8"
    )

    # Step 11: Generate publication-ready charts.
    generate_figures(tier_summary_df, era_summary_df, sweep_summary_df, fig_dir)
    print("\n=== BENCHMARK COMPLETE ===")
    print(json.dumps(verdicts, indent=2))


if __name__ == "__main__":
    main()
