"""Unit tests for Layer 1 metadata and provenance inspection."""

from __future__ import annotations

import sys
import unittest
from io import BytesIO
from pathlib import Path

from PIL import Image, PngImagePlugin

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ai_image_detector.detectors.metadata import inspect_image_bytes  # noqa: E402


class TestMetadataInspector(unittest.TestCase):
    def test_detects_camera_exif(self) -> None:
        img = Image.new("RGB", (256, 256), color=(120, 140, 160))
        exif = Image.Exif()
        exif[271] = "Sony"
        exif[272] = "ILCE-7M4"
        exif[305] = "Ver.2.00"
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=90, exif=exif)

        report = inspect_image_bytes(buf.getvalue())
        self.assertTrue(report.has_exif)
        self.assertEqual(report.camera_make, "Sony")
        self.assertEqual(report.camera_model, "ILCE-7M4")
        self.assertEqual(report.provenance_status, "camera_exif_present")
        self.assertEqual(report.ai_metadata_markers, [])

    def test_detects_png_ai_generator_chunk(self) -> None:
        img = Image.new("RGB", (256, 256), color=(30, 40, 50))
        pnginfo = PngImagePlugin.PngInfo()
        pnginfo.add_text(
            "parameters",
            "photorealistic street scene, Steps: 28, Model: FLUX.1-dev",
        )
        buf = BytesIO()
        img.save(buf, format="PNG", pnginfo=pnginfo)

        report = inspect_image_bytes(buf.getvalue())
        self.assertEqual(report.file_format, "PNG")
        self.assertIn("flux", report.ai_metadata_markers)
        self.assertEqual(report.provenance_status, "verified_ai_marker")

    def test_detects_stripped_image_without_metadata(self) -> None:
        img = Image.new("RGB", (128, 128), color=(200, 100, 50))
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=80)

        report = inspect_image_bytes(buf.getvalue())
        self.assertFalse(report.has_exif)
        self.assertFalse(report.has_c2pa_manifest)
        self.assertEqual(report.provenance_status, "stripped_or_absent")

    def test_detects_raw_c2pa_ai_marker_when_embedded(self) -> None:
        img = Image.new("RGB", (128, 128), color=(90, 90, 90))
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=85)
        # Append a synthetic JUMBF/C2PA assertion payload to verify fallback scanner.
        payload = (
            buf.getvalue()
            + b"jumb...c2pa.actions...digitalSourceType:trainedAlgorithmicMedia"
        )
        report = inspect_image_bytes(payload)
        if report.c2pa_backend == "raw_scan":
            self.assertTrue(report.has_c2pa_manifest)
            self.assertTrue(report.c2pa_ai_assertion)
            self.assertEqual(report.provenance_status, "verified_ai_marker")


if __name__ == "__main__":
    unittest.main()
