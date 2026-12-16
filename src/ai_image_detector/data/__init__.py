"""Data normalization, degradation simulation, and public dataset acquisition."""

from .dataset_builder import assign_stratified_splits, build_benchmark_dataset
from .degradation import (
    DEGRADATION_TIERS,
    DegradationResult,
    apply_degradation,
    generate_quality_sweep,
    normalize_image,
)

__all__ = [
    "DEGRADATION_TIERS",
    "DegradationResult",
    "apply_degradation",
    "assign_stratified_splits",
    "build_benchmark_dataset",
    "generate_quality_sweep",
    "normalize_image",
]
