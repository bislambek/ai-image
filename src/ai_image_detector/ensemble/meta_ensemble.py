"""Calibrated degradation-aware meta-ensemble combining Layers 2 and 3.

Trains strictly on image-level training splits so degraded variants (D0..D3)
of any test photograph never appear during training or calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..detectors.forensics import FORENSIC_FEATURE_NAMES

NEURAL_SCORE_COLUMNS: Tuple[str, ...] = (
    "p_swin_legacy",
    "p_swin_sdxl",
    "p_siglip_2025",
    "p_swinv2_2026",
)

# Strictly scale-invariant compression and spectral cues (raw width/height excluded to prevent resolution leakage).
COMPRESSION_CUE_COLUMNS: Tuple[str, ...] = (
    "bits_per_pixel",
    "block_boundary_ratio",
    "fft_high_freq_ratio",
    "ela_mean",
    "laplacian_var",
)

ENSEMBLE_FEATURE_COLUMNS: Tuple[str, ...] = NEURAL_SCORE_COLUMNS + COMPRESSION_CUE_COLUMNS


@dataclass
class EnsembleBundle:
    """Serializable collection of trained Layer 2 and Meta-Ensemble models."""

    forensic_baseline: Pipeline
    ensemble_logreg: CalibratedClassifierCV
    ensemble_gbdt: CalibratedClassifierCV
    forensic_features: Tuple[str, ...]
    ensemble_features: Tuple[str, ...]
    neural_columns: Tuple[str, ...]
    selected_threshold: float = 0.50

    def predict_all(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Predict AI probabilities for all comparative ensemble variants."""
        x_for = df[list(self.forensic_features)].to_numpy(dtype=np.float64)
        x_ens = _augment_neural_summary(df, self.ensemble_features, self.neural_columns)
        mean_neural = df[list(self.neural_columns)].mean(axis=1).to_numpy(dtype=np.float64)

        return {
            "forensic_rf": self.forensic_baseline.predict_proba(x_for)[:, 1],
            "neural_mean": mean_neural,
            "ensemble_logreg": self.ensemble_logreg.predict_proba(x_ens)[:, 1],
            "ensemble_gbdt": self.ensemble_gbdt.predict_proba(x_ens)[:, 1],
        }


def _augment_neural_summary(
    df: pd.DataFrame,
    ensemble_features: Sequence[str],
    neural_columns: Sequence[str],
) -> np.ndarray:
    """Build meta-feature matrix with neural probabilities, disagreement, and compression cues."""
    base = df[list(ensemble_features)].to_numpy(dtype=np.float64)
    neural_vals = df[list(neural_columns)].to_numpy(dtype=np.float64)
    # Summary dispersion features capture model disagreement under heavy compression.
    n_mean = np.mean(neural_vals, axis=1, keepdims=True)
    n_std = np.std(neural_vals, axis=1, keepdims=True)
    n_max = np.max(neural_vals, axis=1, keepdims=True)
    n_min = np.min(neural_vals, axis=1, keepdims=True)
    return np.hstack([base, n_mean, n_std, n_max, n_min])


def fit_ensemble_suite(
    train_df: pd.DataFrame,
    seed: int = 42,
    forensic_features: Tuple[str, ...] = FORENSIC_FEATURE_NAMES,
    ensemble_features: Tuple[str, ...] = ENSEMBLE_FEATURE_COLUMNS,
    neural_columns: Tuple[str, ...] = NEURAL_SCORE_COLUMNS,
) -> EnsembleBundle:
    """Fit Layer 2 forensic classifier and calibrated degradation-aware ensembles."""
    y = train_df["label"].to_numpy(dtype=np.int64)
    groups = train_df["image_id"].to_numpy()
    n_unique_groups = len(np.unique(groups))
    n_splits = min(5, max(2, n_unique_groups))
    gkf = GroupKFold(n_splits=n_splits)
    cv_splits = list(gkf.split(train_df, y, groups))

    # 1. Layer 2 classical forensic baseline (no neural inputs).
    x_for = train_df[list(forensic_features)].to_numpy(dtype=np.float64)
    forensic_pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=250,
                    max_depth=10,
                    min_samples_leaf=3,
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    forensic_pipe.fit(x_for, y)

    # 2. Calibrated degradation-aware Logistic Regression meta-ensemble.
    x_ens = _augment_neural_summary(train_df, ensemble_features, neural_columns)
    base_lr = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]
    )
    cal_lr = CalibratedClassifierCV(estimator=base_lr, method="sigmoid", cv=cv_splits)
    cal_lr.fit(x_ens, y)

    # 3. Calibrated degradation-aware Gradient Boosted meta-ensemble (non-linear interaction).
    base_gbdt = HistGradientBoostingClassifier(
        max_iter=120,
        max_depth=4,
        learning_rate=0.06,
        min_samples_leaf=15,
        l2_regularization=1.0,
        random_state=seed,
    )
    cal_gbdt = CalibratedClassifierCV(estimator=base_gbdt, method="sigmoid", cv=cv_splits)
    cal_gbdt.fit(x_ens, y)

    return EnsembleBundle(
        forensic_baseline=forensic_pipe,
        ensemble_logreg=cal_lr,
        ensemble_gbdt=cal_gbdt,
        forensic_features=forensic_features,
        ensemble_features=ensemble_features,
        neural_columns=neural_columns,
        selected_threshold=0.50,
    )


def save_ensemble_bundle(bundle: EnsembleBundle, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_ensemble_bundle(path: Path) -> EnsembleBundle:
    return joblib.load(path)
