"""Unit tests for format normalization and social media degradation tiers."""

from __future__ import annotations

import sys
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

# Allow direct execution via `python -m unittest` without editable install.
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ai_image_detector.data.degradation import (  # noqa: E402
    DEGRADATION_TIERS,
    INSTAGRAM_MAX_EDGE,
    apply_degradation,
    generate_quality_sweep,
    normalize_image,
)
from ai_image_detector.detectors.metadata import inspect_image_bytes  # noqa: E402


def _make_textured_image(width: int = 1600, height: int = 1200, mode: str = "RGB") -> Image.Image:
    """Create a deterministic high-frequency synthetic test image."""
    rng = np.random.default_rng(42)
    channels = 4 if mode == "RGBA" else 3
    arr = rng.integers(0, 256, size=(height, width, channels), dtype=np.uint8)
    return Image.fromarray(arr, mode=mode)


class TestDegradationPipeline(unittest.TestCase):
    def test_normalize_image_converts_rgba_and_strips_exif(self) -> None:
        img = _make_textured_image(320, 240, mode="RGBA")
        clean = normalize_image(img)
        self.assertEqual(clean.mode, "RGB")
        self.assertEqual(clean.size, (320, 240))
        self.assertEqual(len(clean.getexif()), 0)

    def test_all_four_tiers_run_and_strip_metadata(self) -> None:
        base = _make_textured_image(1600, 1200)
        exif = Image.Exif()
        exif[271] = "TestCameraMake"
        exif[272] = "TestCameraModel"
        buf = BytesIO()
        base.save(buf, format="JPEG", quality=95, exif=exif)
        with Image.open(BytesIO(buf.getvalue())) as with_exif:
            with_exif.load()
            for tier in DEGRADATION_TIERS:
                res = apply_degradation(with_exif, tier)
                self.assertEqual(res.tier, tier)
                self.assertGreater(len(res.encoded_bytes), 0)
                self.assertGreater(res.bits_per_pixel, 0.0)
                report = inspect_image_bytes(res.encoded_bytes)
                self.assertFalse(report.has_exif)
                self.assertEqual(report.provenance_status, "stripped_or_absent")

    def test_d1_enforces_instagram_max_edge_and_jpeg_q80(self) -> None:
        img = _make_textured_image(2000, 1000)
        res = apply_degradation(img, "D1")
        self.assertEqual(res.encoding_format, "JPEG")
        self.assertEqual(res.quality, 80)
        self.assertEqual(res.width, INSTAGRAM_MAX_EDGE)
        self.assertEqual(res.height, 540)

    def test_d2_applies_crop_and_lower_quality_encoding(self) -> None:
        img = _make_textured_image(800, 600)
        res = apply_degradation(img, "D2")
        self.assertIn(res.encoding_format, ("WEBP", "JPEG"))
        self.assertEqual(res.quality, 60)
        # 5% total crop removes 20 px on each side of 800 -> 760, and 15 px on 600 -> 570.
        self.assertEqual(res.width, 760)
        self.assertEqual(res.height, 570)

    def test_d3_two_hop_introduces_additional_pixel_difference(self) -> None:
        img = _make_textured_image(1200, 900)
        d1 = apply_degradation(img, "D1")
        d3 = apply_degradation(img, "D3")
        self.assertEqual(d1.image.size, d3.image.size)
        arr1 = np.asarray(d1.image, dtype=np.int16)
        arr3 = np.asarray(d3.image, dtype=np.int16)
        mean_abs_diff = float(np.mean(np.abs(arr1 - arr3)))
        self.assertGreater(mean_abs_diff, 0.5)

    def test_quality_sweep_decreases_encoded_size_monotonically(self) -> None:
        img = _make_textured_image(1200, 800)
        sweep = generate_quality_sweep(img, qualities=(95, 75, 55, 40))
        self.assertEqual([r.tier for r in sweep], ["Q95", "Q75", "Q55", "Q40"])
        sizes = [len(r.encoded_bytes) for r in sweep]
        self.assertEqual(sizes, sorted(sizes, reverse=True))

    def test_invalid_tier_raises_value_error(self) -> None:
        img = _make_textured_image(128, 128)
        with self.assertRaises(ValueError):
            apply_degradation(img, "D9")


if __name__ == "__main__":
    unittest.main()
