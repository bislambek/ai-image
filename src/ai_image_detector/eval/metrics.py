"""Evaluation metrics, 95% bootstrap confidence intervals, and paired hypothesis tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score


@dataclass(frozen=True)
class ClassificationSummary:
    """Point estimates and 95% bootstrap confidence intervals for a detector."""

    n_samples: int
    accuracy: float
    accuracy_ci_low: float
    accuracy_ci_high: float
    macro_f1: float
    macro_f1_ci_low: float
    macro_f1_ci_high: float
    roc_auc: float
    roc_auc_ci_low: float
    roc_auc_ci_high: float
    fpr: float
    fpr_ci_low: float
    fpr_ci_high: float
    tpr: float
    brier_score: float

    def to_dict(self) -> Dict[str, float | int]:
        return {
            "n_samples": self.n_samples,
            "accuracy": round(self.accuracy, 4),
            "accuracy_ci_low": round(self.accuracy_ci_low, 4),
            "accuracy_ci_high": round(self.accuracy_ci_high, 4),
            "macro_f1": round(self.macro_f1, 4),
            "macro_f1_ci_low": round(self.macro_f1_ci_low, 4),
            "macro_f1_ci_high": round(self.macro_f1_ci_high, 4),
            "roc_auc": round(self.roc_auc, 4),
            "roc_auc_ci_low": round(self.roc_auc_ci_low, 4),
            "roc_auc_ci_high": round(self.roc_auc_ci_high, 4),
            "fpr": round(self.fpr, 4),
            "fpr_ci_low": round(self.fpr_ci_low, 4),
            "fpr_ci_high": round(self.fpr_ci_high, 4),
            "tpr": round(self.tpr, 4),
            "brier_score": round(self.brier_score, 4),
        }


@dataclass(frozen=True)
class PairedTestResult:
    """Paired statistical comparison between Model A (proposed) and Model B (baseline)."""

    model_a: str
    model_b: str
    n_samples: int
    delta_macro_f1: float
    delta_fpr: float
    mcnemar_b: int  # A right, B wrong
    mcnemar_c: int  # A wrong, B right
    mcnemar_pvalue: float
    wilcoxon_stat: float
    wilcoxon_pvalue: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "model_a": self.model_a,
            "model_b": self.model_b,
            "n_samples": self.n_samples,
            "delta_macro_f1": round(self.delta_macro_f1, 4),
            "delta_fpr": round(self.delta_fpr, 4),
            "mcnemar_a_only_correct": self.mcnemar_b,
            "mcnemar_b_only_correct": self.mcnemar_c,
            "mcnemar_pvalue": round(self.mcnemar_pvalue, 6),
            "wilcoxon_stat": round(self.wilcoxon_stat, 4),
            "wilcoxon_pvalue": round(self.wilcoxon_pvalue, 6),
        }


def _compute_fpr_tpr(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float]:
    neg = y_true == 0
    pos = y_true == 1
    fpr = float(np.mean(y_pred[neg] == 1)) if np.any(neg) else float("nan")
    tpr = float(np.mean(y_pred[pos] == 1)) if np.any(pos) else float("nan")
    return fpr, tpr


def compute_classification_summary(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    threshold: float = 0.5,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> ClassificationSummary:
    """Compute point metrics and 95% non-parametric bootstrap confidence intervals."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    yhat = (yp >= threshold).astype(np.int64)

    n = len(yt)
    acc = float(accuracy_score(yt, yhat))
    mf1 = float(f1_score(yt, yhat, average="macro", zero_division=0))
    auc = float(roc_auc_score(yt, yp)) if len(np.unique(yt)) > 1 else float("nan")
    fpr, tpr = _compute_fpr_tpr(yt, yhat)
    brier = float(brier_score_loss(yt, np.clip(yp, 0.0, 1.0)))

    rng = np.random.default_rng(seed)
    boot_acc = np.empty(n_bootstrap, dtype=np.float64)
    boot_f1 = np.empty(n_bootstrap, dtype=np.float64)
    boot_auc = np.full(n_bootstrap, np.nan, dtype=np.float64)
    boot_fpr = np.full(n_bootstrap, np.nan, dtype=np.float64)

    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt_b = yt[idx]
        yp_b = yp[idx]
        yh_b = yhat[idx]
        boot_acc[i] = accuracy_score(yt_b, yh_b)
        boot_f1[i] = f1_score(yt_b, yh_b, average="macro", zero_division=0)
        if len(np.unique(yt_b)) > 1:
            boot_auc[i] = roc_auc_score(yt_b, yp_b)
        fpr_b, _ = _compute_fpr_tpr(yt_b, yh_b)
        boot_fpr[i] = fpr_b

    def _ci(arr: np.ndarray) -> Tuple[float, float]:
        valid = arr[np.isfinite(arr)]
        if len(valid) == 0:
            return float("nan"), float("nan")
        lo, hi = np.percentile(valid, [2.5, 97.5])
        return float(lo), float(hi)

    acc_lo, acc_hi = _ci(boot_acc)
    f1_lo, f1_hi = _ci(boot_f1)
    auc_lo, auc_hi = _ci(boot_auc)
    fpr_lo, fpr_hi = _ci(boot_fpr)

    return ClassificationSummary(
        n_samples=n,
        accuracy=acc,
        accuracy_ci_low=acc_lo,
        accuracy_ci_high=acc_hi,
        macro_f1=mf1,
        macro_f1_ci_low=f1_lo,
        macro_f1_ci_high=f1_hi,
        roc_auc=auc,
        roc_auc_ci_low=auc_lo,
        roc_auc_ci_high=auc_hi,
        fpr=fpr,
        fpr_ci_low=fpr_lo,
        fpr_ci_high=fpr_hi,
        tpr=tpr,
        brier_score=brier,
    )


def run_paired_tests(
    y_true: Sequence[int] | np.ndarray,
    prob_a: Sequence[float] | np.ndarray,
    prob_b: Sequence[float] | np.ndarray,
    model_a: str,
    model_b: str,
    threshold: float = 0.5,
) -> PairedTestResult:
    """Run exact McNemar's test (predictions) and Wilcoxon signed-rank test (Brier errors)."""
    yt = np.asarray(y_true, dtype=np.int64)
    pa = np.asarray(prob_a, dtype=np.float64)
    pb = np.asarray(prob_b, dtype=np.float64)
    pred_a = (pa >= threshold).astype(np.int64)
    pred_b = (pb >= threshold).astype(np.int64)

    correct_a = pred_a == yt
    correct_b = pred_b == yt
    b = int(np.sum(correct_a & (~correct_b)))
    c = int(np.sum((~correct_a) & correct_b))

    if b + c == 0:
        mcnemar_p = 1.0
    else:
        mcnemar_p = float(stats.binomtest(min(b, c), n=b + c, p=0.5, alternative="two-sided").pvalue)

    err_a = (yt - pa) ** 2
    err_b = (yt - pb) ** 2
    diff = err_b - err_a
    if np.allclose(diff, 0.0):
        w_stat, w_p = 0.0, 1.0
    else:
        res = stats.wilcoxon(err_a, err_b, zero_method="wilcox", alternative="two-sided")
        w_stat, w_p = float(res.statistic), float(res.pvalue)

    f1_a = float(f1_score(yt, pred_a, average="macro", zero_division=0))
    f1_b = float(f1_score(yt, pred_b, average="macro", zero_division=0))
    fpr_a, _ = _compute_fpr_tpr(yt, pred_a)
    fpr_b, _ = _compute_fpr_tpr(yt, pred_b)

    return PairedTestResult(
        model_a=model_a,
        model_b=model_b,
        n_samples=len(yt),
        delta_macro_f1=f1_a - f1_b,
        delta_fpr=fpr_a - fpr_b,
        mcnemar_b=b,
        mcnemar_c=c,
        mcnemar_pvalue=mcnemar_p,
        wilcoxon_stat=w_stat,
        wilcoxon_pvalue=w_p,
    )


def find_compression_switch_point(
    qualities: Sequence[int],
    macro_f1_scores: Sequence[float],
    f1_floor: float = 0.70,
    drop_threshold: float = 0.10,
) -> Dict[str, object]:
    """Identify the highest JPEG quality where Macro-F1 drops below f1_floor or falls >= 10 pp."""
    pairs = sorted(zip(qualities, macro_f1_scores), key=lambda x: x[0], reverse=True)
    if not pairs:
        return {"baseline_quality": None, "switch_below_floor": None, "switch_drop_10pp": None}

    q0, f0 = pairs[0]
    below_floor = next((q for q, f in pairs if f < f1_floor), None)
    drop_10pp = next((q for q, f in pairs if (f0 - f) >= drop_threshold), None)
    return {
        "baseline_quality": int(q0),
        "baseline_macro_f1": round(float(f0), 4),
        "min_quality": int(pairs[-1][0]),
        "min_quality_macro_f1": round(float(pairs[-1][1]), 4),
        "max_drop_pp": round(float((f0 - min(f for _, f in pairs)) * 100.0), 2),
        "switch_below_0_70": below_floor,
        "switch_drop_10pp": drop_10pp,
    }
