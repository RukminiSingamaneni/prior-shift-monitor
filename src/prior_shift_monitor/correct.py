"""Posterior correction for label shift and the culture-workload rule built on it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .metrics import expected_calibration_error, nll

DEFAULT_THRESHOLD = 0.2


def reweight_posteriors(
    probs: np.ndarray, source_priors: np.ndarray, target_priors: np.ndarray
) -> np.ndarray:
    """p_t(y|x) proportional to p_s(y|x) * pi_t(y) / pi_s(y), renormalised per specimen."""
    adjusted = probs * (np.asarray(target_priors) / np.asarray(source_priors))
    return adjusted / adjusted.sum(axis=1, keepdims=True)


def culture_flags(probs: np.ndarray, threshold: float) -> np.ndarray:
    """Send to full culture when P(growth) = 1 - P(no growth) is at least ``threshold``."""
    return (1.0 - probs[:, 0]) >= threshold


def predicted_ppv(probs: np.ndarray, flags: np.ndarray) -> float:
    """Expected share of flagged specimens that grow bacteria, according to ``probs``."""
    if not flags.any():
        return float("nan")
    return float((1.0 - probs[flags, 0]).mean())


def true_ppv(y: np.ndarray, flags: np.ndarray) -> float:
    """Observed share of flagged specimens whose culture grew bacteria."""
    if not flags.any():
        return float("nan")
    return float((y[flags] != 0).mean())


def workload(probs: np.ndarray, threshold: float) -> float:
    """Share of specimens sent to culture."""
    return float(culture_flags(probs, threshold).mean())


def sensitivity(y: np.ndarray, probs: np.ndarray, label: int, threshold: float) -> float:
    """Recall of class ``label`` when flagging P(label) >= ``threshold``."""
    members = y == label
    return float((probs[members, label] >= threshold).mean())


@dataclass(frozen=True)
class CorrectionReport:
    """Before/after scores of the label-shift correction on labelled evaluation data."""

    nll_uncorrected: float
    nll_corrected: float
    ece_uncorrected: float
    ece_corrected: float
    threshold: float
    workload_uncorrected: float
    workload_corrected: float
    ppv_predicted_uncorrected: float
    ppv_predicted_corrected: float
    ppv_true: float


def evaluate_correction(
    y: np.ndarray,
    probs: np.ndarray,
    source_priors: np.ndarray,
    target_priors: np.ndarray,
    threshold: float = DEFAULT_THRESHOLD,
) -> CorrectionReport:
    """Compare uncorrected and corrected posteriors against known labels.

    The deployed rule flags specimens on the uncorrected scores. Both PPV predictions are made
    for that same flagged set, one from the uncorrected and one from the corrected posteriors,
    and are compared with the observed share of flagged specimens that grew bacteria.
    """
    corrected = reweight_posteriors(probs, source_priors, target_priors)
    flags = culture_flags(probs, threshold)
    return CorrectionReport(
        nll_uncorrected=nll(probs, y),
        nll_corrected=nll(corrected, y),
        ece_uncorrected=expected_calibration_error(probs, y),
        ece_corrected=expected_calibration_error(corrected, y),
        threshold=threshold,
        workload_uncorrected=workload(probs, threshold),
        workload_corrected=workload(corrected, threshold),
        ppv_predicted_uncorrected=predicted_ppv(probs, flags),
        ppv_predicted_corrected=predicted_ppv(corrected, flags),
        ppv_true=true_ppv(y, flags),
    )
