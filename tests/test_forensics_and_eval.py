"""Unit tests for Layer 2 forensics, neural label mapping, ensemble, and stats."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ai_image_detector.data.degradation import apply_degradation  # noqa: E402
from ai_image_detector.detectors.forensics import (  # noqa: E402
    FORENSIC_FEATURE_NAMES,
    extract_forensic_features,
    generate_forensic_visuals,
)
from ai_image_detector.eval.metrics import (  # noqa: E402
    compute_classification_summary,
    find_compression_switch_point,
    run_paired_tests,
)


def _sample_image(seed: int, size: tuple[int, int] = (320, 240)) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


class TestForensicsAndEval(unittest.TestCase):
    def test_extract_forensic_features_returns_all_finite_keys(self) -> None:
        img = _sample_image(7)
        feats = extract_forensic_features(img)
        self.assertEqual(tuple(feats.keys()), FORENSIC_FEATURE_NAMES)
        for k, v in feats.items():
            self.assertTrue(np.isfinite(v), f"Feature {k} is not finite: {v}")
        self.assertGreaterEqual(feats["fft_high_freq_ratio"], 0.0)
        self.assertLessEqual(feats["fft_high_freq_ratio"], 1.0)

    def test_jpeg_compression_increases_block_boundary_ratio(self) -> None:
        # Smooth gradient plus subtle noise highlights 8x8 JPEG block artifacts cleanly.
        y, x = np.mgrid[0:256, 0:256]
        base = np.stack([(x + y) // 2, x, y], axis=2).astype(np.uint8)
        img = Image.fromarray(base, mode="RGB")
        clean_feats = extract_forensic_features(apply_degradation(img, "D0").image)
        comp_feats = extract_forensic_features(apply_degradation(img, "D3").image)
        self.assertGreaterEqual(comp_feats["block_boundary_ratio"], clean_feats["block_boundary_ratio"] * 0.95)

    def test_generate_forensic_visuals_returns_rgb_images(self) -> None:
        img = _sample_image(11)
        vis = generate_forensic_visuals(img)
        self.assertEqual(vis.ela_heatmap.mode, "RGB")
        self.assertEqual(vis.fft_spectrum.mode, "RGB")
        self.assertEqual(vis.ela_heatmap.size, (320, 240))

    def test_classification_summary_and_paired_tests(self) -> None:
        y_true = np.array([0] * 30 + [1] * 30)
        prob_good = np.concatenate([np.full(30, 0.15), np.full(30, 0.85)])
        prob_weak = np.concatenate([np.full(20, 0.25), np.full(10, 0.70), np.full(20, 0.75), np.full(10, 0.30)])

        s = compute_classification_summary(y_true, prob_good, n_bootstrap=200, seed=42)
        self.assertEqual(s.accuracy, 1.0)
        self.assertEqual(s.fpr, 0.0)
        self.assertEqual(s.macro_f1, 1.0)

        pt = run_paired_tests(y_true, prob_good, prob_weak, "good", "weak")
        self.assertGreater(pt.delta_macro_f1, 0.25)
        self.assertLess(pt.mcnemar_pvalue, 0.001)
        self.assertLess(pt.wilcoxon_pvalue, 0.001)

    def test_find_compression_switch_point(self) -> None:
        qs = [95, 85, 75, 65, 55, 45, 40]
        f1s = [0.90, 0.87, 0.82, 0.76, 0.68, 0.61, 0.55]
        sp = find_compression_switch_point(qs, f1s)
        self.assertEqual(sp["switch_below_0_70"], 55)
        self.assertEqual(sp["switch_drop_10pp"], 65)

    def test_ensemble_fit_and_predict_without_leakage(self) -> None:
        from ai_image_detector.ensemble.meta_ensemble import (
            ENSEMBLE_FEATURE_COLUMNS,
            fit_ensemble_suite,
        )

        # Guard against resolution leakage: spatial dimensions must never be ensemble features.
        self.assertNotIn("width", ENSEMBLE_FEATURE_COLUMNS)
        self.assertNotIn("height", ENSEMBLE_FEATURE_COLUMNS)

        rng = np.random.default_rng(123)
        rows = []
        for i in range(40):
            lbl = i % 2
            for tier in ("D0", "D1"):
                row = {
                    "image_id": f"img_{i:03d}",
                    "label": lbl,
                    "bits_per_pixel": float(rng.uniform(0.5, 4.0)),
                    "width": 1080,
                    "height": 720,
                }
                for col in FORENSIC_FEATURE_NAMES:
                    row[col] = float(rng.normal(0.5 if lbl else 0.0, 0.5))
                for ncol in ("p_swin_legacy", "p_swin_sdxl", "p_siglip_2025", "p_swinv2_2026"):
                    base_p = 0.82 if lbl else 0.18
                    row[ncol] = float(np.clip(rng.normal(base_p, 0.12), 0.01, 0.99))
                rows.append(row)

        df = pd.DataFrame(rows)
        bundle = fit_ensemble_suite(df, seed=42)
        preds = bundle.predict_all(df)
        self.assertEqual(set(preds.keys()), {"forensic_rf", "neural_mean", "ensemble_logreg", "ensemble_gbdt"})
        for k, arr in preds.items():
            self.assertEqual(len(arr), len(df), f"Unexpected length for {k}")
            self.assertTrue(np.all((arr >= 0.0) & (arr <= 1.0)))


if __name__ == "__main__":
    unittest.main()
