"""Unit tests for Layer 3 label resolution and image-level split stratification."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ai_image_detector.data.dataset_builder import assign_stratified_splits  # noqa: E402
from ai_image_detector.detectors.neural import DEFAULT_MODELS, resolve_ai_label_index  # noqa: E402


class TestNeuralAndDatasetUtils(unittest.TestCase):
    def test_resolve_ai_label_index_handles_all_known_schemas(self) -> None:
        self.assertEqual(resolve_ai_label_index({0: "artificial", 1: "human"}), 0)
        self.assertEqual(resolve_ai_label_index({"0": "ai", "1": "hum"}), 0)
        self.assertEqual(resolve_ai_label_index({0: "REAL", 1: "FAKE"}), 1)
        self.assertEqual(resolve_ai_label_index({0: "artificial", 1: "real"}), 0)

    def test_default_models_have_unique_keys_and_valid_repo_ids(self) -> None:
        keys = [m.key for m in DEFAULT_MODELS]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertGreaterEqual(len(DEFAULT_MODELS), 4)
        for spec in DEFAULT_MODELS:
            self.assertIn("/", spec.repo_id)
            self.assertTrue(spec.rationale)

    def test_assign_stratified_splits_is_deterministic_and_balanced(self) -> None:
        rows = []
        for fam in ("real_coco", "sd21", "flux2_klein"):
            for i in range(20):
                rows.append({"image_id": f"{fam}_{i:03d}", "generator_family": fam})

        split_a = assign_stratified_splits([dict(r) for r in rows], test_ratio=0.4, seed=42)
        split_b = assign_stratified_splits([dict(r) for r in rows], test_ratio=0.4, seed=42)
        self.assertEqual([r["split"] for r in split_a], [r["split"] for r in split_b])

        for fam in ("real_coco", "sd21", "flux2_klein"):
            fam_rows = [r for r in split_a if r["generator_family"] == fam]
            n_test = sum(1 for r in fam_rows if r["split"] == "test")
            self.assertEqual(n_test, 8)


if __name__ == "__main__":
    unittest.main()
