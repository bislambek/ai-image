"""Layer 2 detector: classical spectral, compression, and noise forensics.

Extracts 14 interpretable signal-processing features (2D FFT radial spectrum,
Error Level Analysis residuals, Laplacian noise variance, inter-channel noise
correlation, and 8x8 JPEG block-boundary ratio) plus visual diagnostic maps
for the interactive verification prototype.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Dict, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage, stats

FORENSIC_FEATURE_NAMES: Tuple[str, ...] = (
    "fft_high_freq_ratio",
    "fft_mid_freq_ratio",
    "fft_radial_slope",
    "fft_azimuthal_std",
    "ela_mean",
    "ela_std",
    "ela_p95",
    "laplacian_var",
    "laplacian_kurtosis",
    "noise_residual_std",
    "rg_noise_corr",
    "rb_noise_corr",
    "color_sat_mean",
    "block_boundary_ratio",
)


@dataclass(frozen=True)
class ForensicVisuals:
    """Diagnostic visualizations for interactive inspection."""

    ela_heatmap: Image.Image
    fft_spectrum: Image.Image


def _prepare_analysis_array(image: Image.Image, max_side: int = 512) -> Tuple[Image.Image, np.ndarray]:
    """Normalize input to RGB and cap working resolution for consistent forensic stats."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        rgb = rgb.resize(
            (max(32, int(round(w * scale))), max(32, int(round(h * scale)))),
            Image.Resampling.LANCZOS,
        )
    arr = np.asarray(rgb, dtype=np.float32)
    return rgb, arr


def _compute_fft_features(gray: np.ndarray) -> Tuple[float, float, float, float, np.ndarray]:
    """Compute 2D FFT radial power spectrum ratios, slope, anisotropy, and log map."""
    h, w = gray.shape
    # Apply 2D Hann window to suppress border leakage in the spectrum.
    window = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    centered = (gray - float(np.mean(gray))) * window
    spectrum = np.fft.fftshift(np.fft.fft2(centered))
    mag = np.abs(spectrum)
    power = mag**2
    log_mag = np.log1p(mag)

    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    r_max = float(max(1.0, min(cy, cx)))
    norm_r = radius / r_max

    total_power = float(np.sum(power[norm_r <= 1.0])) + 1e-12
    mid_mask = (norm_r >= 0.2) & (norm_r < 0.5)
    high_mask = (norm_r >= 0.5) & (norm_r <= 1.0)
    mid_ratio = float(np.sum(power[mid_mask]) / total_power)
    high_ratio = float(np.sum(power[high_mask]) / total_power)

    # Azimuthally averaged radial profile for spectral roll-off slope.
    n_bins = 24
    bin_edges = np.linspace(0.05, 0.95, n_bins + 1)
    radial_r: list[float] = []
    radial_p: list[float] = []
    for i in range(n_bins):
        mask = (norm_r >= bin_edges[i]) & (norm_r < bin_edges[i + 1])
        if np.any(mask):
            mean_p = float(np.mean(power[mask]))
            if mean_p > 0:
                radial_r.append(0.5 * (bin_edges[i] + bin_edges[i + 1]))
                radial_p.append(np.log10(mean_p + 1e-9))

    if len(radial_r) >= 4:
        slope = float(np.polyfit(np.log10(radial_r), radial_p, 1)[0])
    else:
        slope = 0.0

    # Azimuthal energy variation in outer ring (sensitive to periodic grid artifacts).
    angles = np.arctan2(yy - cy, xx - cx)
    ring_mask = (norm_r >= 0.35) & (norm_r <= 0.85)
    sector_edges = np.linspace(-np.pi, np.pi, 13)
    sector_vals: list[float] = []
    for i in range(12):
        sm = ring_mask & (angles >= sector_edges[i]) & (angles < sector_edges[i + 1])
        if np.any(sm):
            sector_vals.append(float(np.mean(log_mag[sm])))
    az_std = float(np.std(sector_vals)) if len(sector_vals) >= 4 else 0.0

    return high_ratio, mid_ratio, slope, az_std, log_mag


def _compute_ela(rgb: Image.Image, arr: np.ndarray, quality: int = 90) -> Tuple[float, float, float, np.ndarray]:
    """Compute Error Level Analysis residual statistics and amplified residual map."""
    buf = BytesIO()
    rgb.save(buf, format="JPEG", quality=quality, subsampling=2)
    with Image.open(BytesIO(buf.getvalue())) as resaved:
        resaved_arr = np.asarray(resaved.convert("RGB"), dtype=np.float32)
    diff = np.abs(arr - resaved_arr)
    gray_diff = np.mean(diff, axis=2)
    return (
        float(np.mean(gray_diff)),
        float(np.std(gray_diff)),
        float(np.percentile(gray_diff, 95)),
        diff,
    )


def _compute_jpeg_blockiness(gray: np.ndarray) -> float:
    """Measure 8x8 JPEG block-boundary gradient energy vs. interior gradient energy.

    Values noticeably above 1.0 indicate strong lossy JPEG quantization, serving
    as a direct model-free compression cue for the degradation-aware ensemble.
    """
    h, w = gray.shape
    if h < 24 or w < 24:
        return 1.0

    dx = np.abs(np.diff(gray, axis=1))
    dy = np.abs(np.diff(gray, axis=0))

    b_cols = np.arange(7, dx.shape[1], 8)
    b_rows = np.arange(7, dy.shape[0], 8)
    if len(b_cols) == 0 or len(b_rows) == 0:
        return 1.0

    mask_x = np.zeros(dx.shape[1], dtype=bool)
    mask_x[b_cols] = True
    mask_y = np.zeros(dy.shape[0], dtype=bool)
    mask_y[b_rows] = True

    boundary_grad = 0.5 * (float(np.mean(dx[:, mask_x])) + float(np.mean(dy[mask_y, :])))
    interior_grad = 0.5 * (float(np.mean(dx[:, ~mask_x])) + float(np.mean(dy[~mask_y, :])))
    return float(boundary_grad / (interior_grad + 1e-6))


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa < 1e-6 or sb < 1e-6:
        return 0.0
    val = float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
    return 0.0 if np.isnan(val) else val


def extract_forensic_features(image: Image.Image) -> Dict[str, float]:
    """Extract all 14 Layer 2 classical signal-forensic features from an image."""
    rgb, arr = _prepare_analysis_array(image)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    fft_high, fft_mid, fft_slope, fft_az_std, _ = _compute_fft_features(gray)
    ela_mean, ela_std, ela_p95, _ = _compute_ela(rgb, arr, quality=90)

    lap = ndimage.laplace(gray)
    lap_var = float(np.var(lap))
    lap_kurt = float(stats.kurtosis(lap.ravel(), fisher=True, nan_policy="omit"))
    if not np.isfinite(lap_kurt):
        lap_kurt = 0.0

    # High-pass noise residual via Gaussian subtraction across RGB channels.
    smooth_r = ndimage.gaussian_filter(arr[:, :, 0], sigma=1.0)
    smooth_g = ndimage.gaussian_filter(arr[:, :, 1], sigma=1.0)
    smooth_b = ndimage.gaussian_filter(arr[:, :, 2], sigma=1.0)
    res_r = arr[:, :, 0] - smooth_r
    res_g = arr[:, :, 1] - smooth_g
    res_b = arr[:, :, 2] - smooth_b
    noise_std = float(np.std(0.299 * res_r + 0.587 * res_g + 0.114 * res_b))
    rg_corr = _safe_corr(res_r, res_g)
    rb_corr = _safe_corr(res_r, res_b)

    hsv = np.asarray(rgb.convert("HSV"), dtype=np.float32)
    sat_mean = float(np.mean(hsv[:, :, 1]) / 255.0)
    block_ratio = _compute_jpeg_blockiness(gray)

    return {
        "fft_high_freq_ratio": round(fft_high, 6),
        "fft_mid_freq_ratio": round(fft_mid, 6),
        "fft_radial_slope": round(fft_slope, 6),
        "fft_azimuthal_std": round(fft_az_std, 6),
        "ela_mean": round(ela_mean, 6),
        "ela_std": round(ela_std, 6),
        "ela_p95": round(ela_p95, 6),
        "laplacian_var": round(lap_var, 6),
        "laplacian_kurtosis": round(lap_kurt, 6),
        "noise_residual_std": round(noise_std, 6),
        "rg_noise_corr": round(rg_corr, 6),
        "rb_noise_corr": round(rb_corr, 6),
        "color_sat_mean": round(sat_mean, 6),
        "block_boundary_ratio": round(block_ratio, 6),
    }


def generate_forensic_visuals(image: Image.Image) -> ForensicVisuals:
    """Render amplified ELA residual heatmap and 2D FFT log-magnitude spectrum."""
    rgb, arr = _prepare_analysis_array(image, max_side=512)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    _, _, _, _, log_mag = _compute_fft_features(gray)
    _, _, _, ela_diff = _compute_ela(rgb, arr, quality=90)

    # Normalize ELA difference map for clear visual inspection (15x boost clipped to 255).
    ela_scale = max(1.0, float(np.percentile(ela_diff, 99)))
    ela_vis = np.clip((ela_diff / ela_scale) * 255.0, 0, 255).astype(np.uint8)
    ela_img = Image.fromarray(ela_vis, mode="RGB")

    fft_norm = log_mag - float(np.min(log_mag))
    denom = float(np.max(fft_norm)) + 1e-9
    fft_u8 = np.clip((fft_norm / denom) * 255.0, 0, 255).astype(np.uint8)
    fft_img = Image.fromarray(fft_u8, mode="L").convert("RGB")

    return ForensicVisuals(ela_heatmap=ela_img, fft_spectrum=fft_img)
