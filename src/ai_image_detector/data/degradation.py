"""Format normalization and four-tier social media degradation simulator.

Implements controlled transcoding profiles (D0 through D3) plus a JPEG quality
sweep to evaluate detector robustness while preventing PNG-vs-JPEG format leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Iterable, Tuple

from PIL import Image, ImageOps, features

DEGRADATION_TIERS: Tuple[str, ...] = ("D0", "D1", "D2", "D3")
INSTAGRAM_MAX_EDGE = 1080
CROP_MARGIN_FRACTION = 0.025  # 2.5% per side = 5% total width and height crop


@dataclass(frozen=True)
class DegradationResult:
    """Output container for a single normalized or degraded image variant."""

    tier: str
    image: Image.Image
    encoded_bytes: bytes
    encoding_format: str
    quality: int | None
    width: int
    height: int
    bits_per_pixel: float


def normalize_image(image: Image.Image) -> Image.Image:
    """Convert any input image to a clean, metadata-free 8-bit RGB image.

    Applying EXIF orientation and stripping container metadata guarantees that
    downstream pixel detectors receive an identical baseline representation for
    real camera JPEGs and synthetic PNGs.
    """
    oriented = ImageOps.exif_transpose(image)
    if oriented.mode in ("RGBA", "LA") or (
        oriented.mode == "P" and "transparency" in oriented.info
    ):
        rgba = oriented.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(background, rgba).convert("RGB")
    else:
        rgb = oriented.convert("RGB")

    # Copy pixel buffer into a fresh Image instance to guarantee zero leftover info/EXIF.
    clean = Image.frombytes("RGB", rgb.size, rgb.tobytes())
    return clean


def _resize_longest_edge(image: Image.Image, max_edge: int) -> Image.Image:
    """Downscale image proportionally when its longest edge exceeds max_edge."""
    width, height = image.size
    longest = max(width, height)
    if longest <= max_edge:
        return image.copy()
    scale = max_edge / float(longest)
    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def _center_crop(image: Image.Image, margin_fraction: float) -> Image.Image:
    """Apply a symmetrical center crop removing margin_fraction from each edge."""
    width, height = image.size
    dx = int(round(width * margin_fraction))
    dy = int(round(height * margin_fraction))
    if width - 2 * dx < 16 or height - 2 * dy < 16:
        return image.copy()
    return image.crop((dx, dy, width - dx, height - dy))


def _encode_and_decode(
    image: Image.Image,
    fmt: str,
    quality: int | None = None,
    subsampling: int | None = None,
) -> Tuple[Image.Image, bytes]:
    """Encode image to target format in memory (stripping metadata) and decode back."""
    buf = BytesIO()
    save_kwargs: dict[str, object] = {}
    if fmt == "JPEG":
        save_kwargs["quality"] = quality if quality is not None else 80
        save_kwargs["subsampling"] = subsampling if subsampling is not None else 2
        save_kwargs["optimize"] = True
    elif fmt == "WEBP":
        save_kwargs["quality"] = quality if quality is not None else 60
        save_kwargs["method"] = 4
    elif fmt == "PNG":
        save_kwargs["optimize"] = False

    image.save(buf, format=fmt, **save_kwargs)
    raw_bytes = buf.getvalue()

    decoded = Image.open(BytesIO(raw_bytes))
    decoded.load()
    rgb_decoded = Image.frombytes("RGB", decoded.size, decoded.convert("RGB").tobytes())
    return rgb_decoded, raw_bytes


def _build_result(
    tier: str,
    decoded: Image.Image,
    raw_bytes: bytes,
    fmt: str,
    quality: int | None,
) -> DegradationResult:
    width, height = decoded.size
    bpp = (len(raw_bytes) * 8.0) / float(max(1, width * height))
    return DegradationResult(
        tier=tier,
        image=decoded,
        encoded_bytes=raw_bytes,
        encoding_format=fmt,
        quality=quality,
        width=width,
        height=height,
        bits_per_pixel=round(bpp, 4),
    )


def apply_degradation(image: Image.Image, tier: str) -> DegradationResult:
    """Apply one of the four controlled benchmark degradation tiers (D0..D3).

    Tiers:
        D0: Clean format-normalized RGB baseline saved as lossless PNG.
        D1: Single-hop social media feed (<= 1080 px, JPEG Q80, 4:2:0, no metadata).
        D2: Heavy compression + crop (5% center crop, <= 1080 px, WebP Q60 or JPEG Q60).
        D3: Two-hop reshare loop (output of D1 re-encoded at JPEG Q65, 4:2:0).
    """
    tier_code = tier.upper().strip()
    if tier_code not in DEGRADATION_TIERS:
        raise ValueError(
            f"Unsupported degradation tier '{tier}'. Expected one of {DEGRADATION_TIERS}."
        )

    clean = normalize_image(image)

    if tier_code == "D0":
        decoded, raw = _encode_and_decode(clean, fmt="PNG")
        return _build_result("D0", decoded, raw, "PNG", None)

    if tier_code == "D1":
        resized = _resize_longest_edge(clean, INSTAGRAM_MAX_EDGE)
        decoded, raw = _encode_and_decode(resized, fmt="JPEG", quality=80, subsampling=2)
        return _build_result("D1", decoded, raw, "JPEG", 80)

    if tier_code == "D2":
        cropped = _center_crop(clean, CROP_MARGIN_FRACTION)
        resized = _resize_longest_edge(cropped, INSTAGRAM_MAX_EDGE)
        fmt = "WEBP" if features.check("webp") else "JPEG"
        decoded, raw = _encode_and_decode(
            resized,
            fmt=fmt,
            quality=60,
            subsampling=2 if fmt == "JPEG" else None,
        )
        return _build_result("D2", decoded, raw, fmt, 60)

    # D3: two-hop social media reshare starting from D1 output.
    hop1 = apply_degradation(clean, "D1")
    decoded, raw = _encode_and_decode(hop1.image, fmt="JPEG", quality=65, subsampling=2)
    return _build_result("D3", decoded, raw, "JPEG", 65)


def generate_quality_sweep(
    image: Image.Image,
    qualities: Iterable[int] = (95, 85, 75, 65, 55, 45, 40),
    max_edge: int = INSTAGRAM_MAX_EDGE,
) -> list[DegradationResult]:
    """Generate a sequence of JPEG-compressed variants for switch-point evaluation."""
    clean = normalize_image(image)
    resized = _resize_longest_edge(clean, max_edge)
    results: list[DegradationResult] = []
    for q in qualities:
        if not 1 <= int(q) <= 100:
            raise ValueError(f"JPEG quality must be in [1, 100], received {q}.")
        q_int = int(q)
        decoded, raw = _encode_and_decode(resized, fmt="JPEG", quality=q_int, subsampling=2)
        results.append(_build_result(f"Q{q_int}", decoded, raw, "JPEG", q_int))
    return results
