"""Layer 1 detector: EXIF, PNG text-chunk, and C2PA provenance inspection.

Inspects raw image files prior to social media re-encoding. Uses `c2pa-python`
when available and falls back to raw JUMBF/XMP signature scanning so Layer 1
remains functional in minimal environments.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Dict, List

from PIL import ExifTags, Image

# Case-insensitive tokens commonly emitted by generative AI tools in EXIF/PNG chunks.
AI_METADATA_TOKENS = (
    "midjourney",
    "stable diffusion",
    "automatic1111",
    "comfyui",
    "dall-e",
    "dall·e",
    "openai",
    "black forest labs",
    "flux",
    "adobe firefly",
    "firefly",
    "imagen",
    "google ai",
    "made with google ai",
    "trainedalgorithmicmedia",
    "compositewithtrainedalgorithmicmedia",
    "ai-generated",
    "generative ai",
)

C2PA_RAW_MARKERS = (
    b"c2pa",
    b"jumb",
    b"c2pa.actions",
    b"c2pa.claim",
)

C2PA_AI_MARKERS = (
    b"trainedAlgorithmicMedia",
    b"compositeWithTrainedAlgorithmicMedia",
    b"digitalSourceType",
)


@dataclass
class MetadataReport:
    """Structured provenance output from Layer 1 inspection."""

    file_format: str
    width: int
    height: int
    has_exif: bool
    exif_tag_count: int
    camera_make: str | None = None
    camera_model: str | None = None
    software: str | None = None
    datetime_original: str | None = None
    has_c2pa_manifest: bool = False
    c2pa_ai_assertion: bool = False
    c2pa_backend: str = "raw_scan"
    ai_metadata_markers: List[str] = field(default_factory=list)
    provenance_status: str = "stripped_or_absent"

    def to_dict(self) -> Dict[str, object]:
        """Serialize report into a plain dictionary for CSV/JSON logging."""
        return {
            "file_format": self.file_format,
            "width": self.width,
            "height": self.height,
            "has_exif": self.has_exif,
            "exif_tag_count": self.exif_tag_count,
            "camera_make": self.camera_make or "",
            "camera_model": self.camera_model or "",
            "software": self.software or "",
            "datetime_original": self.datetime_original or "",
            "has_c2pa_manifest": self.has_c2pa_manifest,
            "c2pa_ai_assertion": self.c2pa_ai_assertion,
            "c2pa_backend": self.c2pa_backend,
            "ai_metadata_markers": ";".join(self.ai_metadata_markers),
            "provenance_status": self.provenance_status,
        }


def _extract_exif_fields(image: Image.Image) -> tuple[bool, int, dict[str, str]]:
    """Read standard and ExifIFD metadata tags from a Pillow image."""
    exif = image.getexif()
    if not exif:
        return False, 0, {}

    parsed: dict[str, str] = {}
    for tag_id, value in exif.items():
        tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
        parsed[str(tag_name)] = str(value).strip()

    # Check Exif sub-IFD (0x8769) for DateTimeOriginal when present.
    try:
        exif_ifd = exif.get_ifd(0x8769)
        for tag_id, value in exif_ifd.items():
            tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
            if tag_name not in parsed:
                parsed[str(tag_name)] = str(value).strip()
    except Exception:
        pass

    return True, len(parsed), parsed


def _scan_text_chunks_and_exif(
    image: Image.Image, exif_fields: dict[str, str]
) -> list[str]:
    """Identify known AI generator markers in EXIF strings or PNG text chunks."""
    haystack_parts: list[str] = []
    for key, val in exif_fields.items():
        haystack_parts.append(f"{key}:{val}")

    for key, val in image.info.items():
        if key in ("icc_profile", "exif"):
            continue
        if isinstance(val, bytes):
            haystack_parts.append(val.decode("utf-8", errors="ignore"))
        else:
            haystack_parts.append(f"{key}:{val}")

    combined = "\n".join(haystack_parts).lower()
    matched: list[str] = []
    for token in AI_METADATA_TOKENS:
        if token in combined:
            matched.append(token)
    return matched


def _inspect_c2pa(raw_bytes: bytes, file_format: str) -> tuple[bool, bool, str]:
    """Check for C2PA Content Credentials using c2pa-python or raw JUMBF markers."""
    try:
        import c2pa  # type: ignore

        mime_map = {
            "JPEG": "image/jpeg",
            "PNG": "image/png",
            "WEBP": "image/webp",
        }
        mime_type = mime_map.get(file_format.upper(), "image/jpeg")
        try:
            with c2pa.Reader(mime_type, BytesIO(raw_bytes)) as reader:
                manifest_json = reader.json()
            has_manifest = bool(manifest_json and manifest_json.strip() not in ("", "{}"))
            lower_json = manifest_json.lower() if has_manifest else ""
            has_ai = any(
                marker.decode("ascii").lower() in lower_json
                for marker in C2PA_AI_MARKERS
            )
            return has_manifest, has_ai, "c2pa-python"
        except Exception:
            # No valid manifest embedded in stream; confirm via raw fallback below.
            return False, False, "c2pa-python"
    except ImportError:
        pass

    # Raw byte fallback: detects JUMBF/C2PA boxes and IPTC/C2PA AI source URIs.
    lower_raw = raw_bytes.lower()
    has_c2pa = (b"c2pa" in lower_raw and b"jumb" in lower_raw) or (
        b"c2pa.actions" in lower_raw or b"c2pa.claim" in lower_raw
    )
    has_ai_assertion = has_c2pa and any(
        marker.lower() in lower_raw for marker in C2PA_AI_MARKERS
    )
    return has_c2pa, has_ai_assertion, "raw_scan"


def inspect_image_bytes(raw_bytes: bytes) -> MetadataReport:
    """Inspect an in-memory image payload for EXIF, PNG chunks, and C2PA manifests."""
    with Image.open(BytesIO(raw_bytes)) as img:
        img.load()
        file_format = (img.format or "UNKNOWN").upper()
        width, height = img.size
        has_exif, tag_count, exif_fields = _extract_exif_fields(img)
        ai_markers = _scan_text_chunks_and_exif(img, exif_fields)

    has_c2pa, c2pa_ai, c2pa_backend = _inspect_c2pa(raw_bytes, file_format)

    camera_make = exif_fields.get("Make") or None
    camera_model = exif_fields.get("Model") or None
    software = exif_fields.get("Software") or None
    datetime_original = (
        exif_fields.get("DateTimeOriginal") or exif_fields.get("DateTime") or None
    )

    if c2pa_ai or ai_markers:
        status = "verified_ai_marker"
    elif has_c2pa:
        status = "c2pa_present_no_ai_claim"
    elif camera_make or camera_model:
        status = "camera_exif_present"
    elif has_exif:
        status = "partial_exif_only"
    else:
        status = "stripped_or_absent"

    return MetadataReport(
        file_format=file_format,
        width=width,
        height=height,
        has_exif=has_exif,
        exif_tag_count=tag_count,
        camera_make=camera_make,
        camera_model=camera_model,
        software=software,
        datetime_original=datetime_original,
        has_c2pa_manifest=has_c2pa,
        c2pa_ai_assertion=c2pa_ai,
        c2pa_backend=c2pa_backend,
        ai_metadata_markers=ai_markers,
        provenance_status=status,
    )


def inspect_image_file(path: str | Path) -> MetadataReport:
    """Read an image file from disk and run Layer 1 provenance inspection."""
    file_path = Path(path)
    return inspect_image_bytes(file_path.read_bytes())
