"""Quantitative evaluation metrics, bootstrap CIs, and paired statistical tests."""

from .metrics import (
    ClassificationSummary,
    PairedTestResult,
    compute_classification_summary,
    find_compression_switch_point,
    run_paired_tests,
)

__all__ = [
    "ClassificationSummary",
    "PairedTestResult",
    "compute_classification_summary",
    "find_compression_switch_point",
    "run_paired_tests",
]
