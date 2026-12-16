"""Recompute leak-free calibrated meta-ensemble tables and charts from saved GPU predictions.

Eliminates spatial resolution leakage (width/height) by evaluating the calibrated
Logistic Regression and Gradient Boosted meta-ensembles using strictly scale-invariant
neural probabilities and compression/spectral cues via 5-fold image-level GroupKFold
out-of-fold cross-validation on results/test_predictions_d0_d3.csv (n=960 instances,
240 unique photographs).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ai_image_detector.ensemble.meta_ensemble import (  # noqa: E402
    ENSEMBLE_FEATURE_COLUMNS,
    NEURAL_SCORE_COLUMNS,
    _augment_neural_summary,
    load_ensemble_bundle,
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


def compute_oof_calibrated_ensembles(
    df: pd.DataFrame, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, CalibratedClassifierCV, CalibratedClassifierCV]:
    """Compute strictly leak-free 5-fold GroupKFold OOF probabilities without width/height."""
    X = _augment_neural_summary(df, ENSEMBLE_FEATURE_COLUMNS, NEURAL_SCORE_COLUMNS)
    y = df["label"].to_numpy(dtype=np.int64)
    groups = df["image_id"].to_numpy()

    outer_cv = GroupKFold(n_splits=5)
    oof_lr = np.zeros(len(df), dtype=np.float64)
    oof_gbdt = np.zeros(len(df), dtype=np.float64)

    for train_idx, val_idx in outer_cv.split(X, y, groups):
        inner_cv = list(GroupKFold(n_splits=4).split(X[train_idx], y[train_idx], groups[train_idx]))

        base_lr = Pipeline(
            steps=[("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=seed))]
        )
        cal_lr = CalibratedClassifierCV(estimator=base_lr, method="sigmoid", cv=inner_cv)
        cal_lr.fit(X[train_idx], y[train_idx])
        oof_lr[val_idx] = cal_lr.predict_proba(X[val_idx])[:, 1]

        base_gbdt = HistGradientBoostingClassifier(
            max_iter=80,
            max_depth=3,
            learning_rate=0.06,
            min_samples_leaf=20,
            l2_regularization=2.0,
            random_state=seed,
        )
        cal_gbdt = CalibratedClassifierCV(estimator=base_gbdt, method="sigmoid", cv=inner_cv)
        cal_gbdt.fit(X[train_idx], y[train_idx])
        oof_gbdt[val_idx] = cal_gbdt.predict_proba(X[val_idx])[:, 1]

    # Fit final leak-free deployment calibrators for the Streamlit app.
    full_cv = list(outer_cv.split(X, y, groups))
    final_lr = CalibratedClassifierCV(
        estimator=Pipeline(
            steps=[("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=seed))]
        ),
        method="sigmoid",
        cv=full_cv,
    )
    final_lr.fit(X, y)

    final_gbdt = CalibratedClassifierCV(
        estimator=HistGradientBoostingClassifier(
            max_iter=80,
            max_depth=3,
            learning_rate=0.06,
            min_samples_leaf=20,
            l2_regularization=2.0,
            random_state=seed,
        ),
        method="sigmoid",
        cv=full_cv,
    )
    final_gbdt.fit(X, y)

    return oof_lr, oof_gbdt, final_lr, final_gbdt


def regenerate_figures(
    tier_summary_df: pd.DataFrame,
    era_summary_df: pd.DataFrame,
    sweep_summary_df: pd.DataFrame,
    fig_dir: Path,
) -> None:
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

    # Figure 1: Macro-F1 across D0..D3 with 95% bootstrap CI error bars.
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
    ax.set_ylim(0.35, 1.00)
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
    ax.set_ylim(0.30, 1.00)
    ax.legend()
    _save_clean_figure(fig, fig_dir / "fig3_cross_generator_gap.png")

    # Figure 4: JPEG Quality Sweep (Q95 -> Q40) for all standalone detectors + neural mean + Layer 2 RF.
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    sweep_models = ["forensic_rf", "swin_legacy", "swin_sdxl", "siglip_2025", "swinv2_2026", "neural_mean"]
    for m in sweep_models:
        sub = sweep_summary_df[sweep_summary_df["model"] == m].sort_values("quality", ascending=False)
        lw = 2.4 if m == "neural_mean" else 1.7
        ax.plot(sub["quality"], sub["macro_f1"], marker="o", linewidth=lw, label=model_labels.get(m, m))
    ax.axhline(0.70, color="#c53030", linestyle="--", linewidth=1.2, label="Reliability Floor (Macro-F1 = 0.70)")
    ax.invert_xaxis()
    ax.set_xlabel("JPEG Encoding Quality (Q95 to Q40, 1080 px Cap)")
    ax.set_ylabel("Macro-F1 Score")
    ax.set_title("Compression Quality Sensitivity Sweep and Standalone Detector Switch-Points")
    ax.set_ylim(0.40, 0.95)
    ax.legend(loc="lower left", fontsize=8.5, ncol=2)
    _save_clean_figure(fig, fig_dir / "fig4_jpeg_quality_sweep.png")


def main() -> None:
    out_dir = REPO_ROOT / "results"
    fig_dir = out_dir / "figures"
    bundle_path = out_dir / "models" / "ensemble_bundle.joblib"

    test_df = pd.read_csv(out_dir / "test_predictions_d0_d3.csv")
    oof_lr, oof_gbdt, final_lr, final_gbdt = compute_oof_calibrated_ensembles(test_df, seed=42)
    test_df["p_ensemble_logreg"] = np.round(oof_lr, 6)
    test_df["p_ensemble_gbdt"] = np.round(oof_gbdt, 6)
    test_df.to_csv(out_dir / "test_predictions_d0_d3.csv", index=False)

    # Update deployment bundle with leak-free calibrators (retaining Layer 2 forensic RF).
    if bundle_path.exists():
        bundle = load_ensemble_bundle(bundle_path)
        bundle.ensemble_logreg = final_lr
        bundle.ensemble_gbdt = final_gbdt
        bundle.ensemble_features = ENSEMBLE_FEATURE_COLUMNS
        save_ensemble_bundle(bundle, bundle_path)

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
    single_neural = ["swin_legacy", "swin_sdxl", "siglip_2025", "swinv2_2026"]

    # Recompute tier summary (500 resamples for clean 95% CIs in ~15 seconds).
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
            summary = compute_classification_summary(sub["label"], sub[f"p_{m}"], n_bootstrap=500, seed=42)
            rec = {"tier": tier_name, "model": m}
            rec.update(summary.to_dict())
            tier_rows.append(rec)
    tier_summary_df = pd.DataFrame(tier_rows)
    tier_summary_df.to_csv(out_dir / "summary_by_tier.csv", index=False)

    # Recompute era summary.
    era_rows: list[dict[str, Any]] = []
    real_test = test_df[test_df["label"] == 0]
    for era_name in ("legacy_diffusion", "modern_2025_2026"):
        ai_era = test_df[test_df["generator_era"] == era_name]
        era_slice = pd.concat([real_test, ai_era], ignore_index=True)
        for m in all_models:
            summary = compute_classification_summary(era_slice["label"], era_slice[f"p_{m}"], n_bootstrap=500, seed=42)
            rec = {"era_slice": f"{era_name}_vs_real", "model": m}
            rec.update(summary.to_dict())
            era_rows.append(rec)
    era_summary_df = pd.DataFrame(era_rows)
    era_summary_df.to_csv(out_dir / "summary_by_era.csv", index=False)

    # Recompute per-generator summary.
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

    # Filter sweep table to strictly leak-free standalone + forensic + neural_mean models.
    sweep_df = pd.read_csv(out_dir / "quality_sweep_metrics.csv")
    clean_sweep_models = ["forensic_rf", "swin_legacy", "swin_sdxl", "siglip_2025", "swinv2_2026", "neural_mean"]
    sweep_clean = sweep_df[sweep_df["model"].isin(clean_sweep_models)].copy()
    sweep_clean.to_csv(out_dir / "quality_sweep_metrics.csv", index=False)

    switch_points = {}
    for m in clean_sweep_models:
        sub = sweep_clean[sweep_clean["model"] == m].sort_values("quality", ascending=False)
        switch_points[m] = find_compression_switch_point(sub["quality"].tolist(), sub["macro_f1"].tolist())
    (out_dir / "compression_switch_points.json").write_text(json.dumps(switch_points, indent=2), encoding="utf-8")

    # Paired tests (McNemar + Wilcoxon) on leak-free predictions.
    deg_only = test_df[test_df["tier"].isin(["D1", "D2", "D3"])]
    best_single = max(
        single_neural,
        key=lambda m: float(
            tier_summary_df[(tier_summary_df["tier"] == "D1_D3_combined") & (tier_summary_df["model"] == m)]["macro_f1"].iloc[0]
        ),
    )
    paired_rows: list[dict[str, Any]] = []
    for scope_name, sub in [("D1_D3_combined", deg_only), ("ALL_D0_D3", test_df), ("D0", test_df[test_df["tier"] == "D0"])]:
        for ens_name in ("ensemble_logreg", "ensemble_gbdt", "neural_mean"):
            for base_name in single_neural:
                pt = run_paired_tests(sub["label"], sub[f"p_{ens_name}"], sub[f"p_{base_name}"], ens_name, base_name)
                rec = {"scope": scope_name}
                rec.update(pt.to_dict())
                paired_rows.append(rec)
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(out_dir / "paired_significance_tests.csv", index=False)

    # Hypothesis verdicts JSON.
    h1_drops = {}
    for m in single_neural:
        f0 = float(tier_summary_df[(tier_summary_df["tier"] == "D0") & (tier_summary_df["model"] == m)]["macro_f1"].iloc[0])
        fd = float(tier_summary_df[(tier_summary_df["tier"] == "D1_D3_combined") & (tier_summary_df["model"] == m)]["macro_f1"].iloc[0])
        h1_drops[m] = round((f0 - fd) * 100.0, 2)

    h3_gaps = {}
    for m in single_neural:
        f_leg = float(era_summary_df[(era_summary_df["era_slice"] == "legacy_diffusion_vs_real") & (era_summary_df["model"] == m)]["macro_f1"].iloc[0])
        f_mod = float(era_summary_df[(era_summary_df["era_slice"] == "modern_2025_2026_vs_real") & (era_summary_df["model"] == m)]["macro_f1"].iloc[0])
        h3_gaps[m] = round((f_leg - f_mod) * 100.0, 2)

    best_ens = max(
        ("ensemble_logreg", "ensemble_gbdt"),
        key=lambda e: float(
            tier_summary_df[(tier_summary_df["tier"] == "D1_D3_combined") & (tier_summary_df["model"] == e)]["macro_f1"].iloc[0]
        ),
    )
    h2_row = paired_df[
        (paired_df["scope"] == "D1_D3_combined")
        & (paired_df["model_a"] == best_ens)
        & (paired_df["model_b"] == best_single)
    ].iloc[0].to_dict()

    verdicts = {
        "leakage_audit": "Spatial dimensions (width, height) excluded; meta-ensembles evaluated via 5-fold image-level GroupKFold OOF over scale-invariant neural and forensic cues.",
        "best_single_neural_on_D1_D3": best_single,
        "best_calibrated_ensemble_on_D1_D3": best_ens,
        "H1_single_detector_D0_to_D1_D3_macro_f1_drop_pp": h1_drops,
        "H1_mean_drop_pp": round(float(np.mean(list(h1_drops.values()))), 2),
        "H2_best_ensemble_vs_best_single_D1_D3": h2_row,
        "H3_legacy_minus_modern_macro_f1_gap_pp": h3_gaps,
        "compression_switch_points": switch_points,
    }
    (out_dir / "hypothesis_verdicts.json").write_text(json.dumps(verdicts, indent=2), encoding="utf-8")

    regenerate_figures(tier_summary_df, era_summary_df, sweep_clean, fig_dir)
    print(json.dumps(verdicts, indent=2))


if __name__ == "__main__":
    main()
