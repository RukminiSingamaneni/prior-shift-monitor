import numpy as np
import pytest

from prior_shift_monitor.correct import (
    culture_flags,
    evaluate_correction,
    predicted_ppv,
    reweight_posteriors,
    true_ppv,
    workload,
)
from prior_shift_monitor.estimate import em_prior


def test_reweighting_matches_a_hand_computation():
    probs = np.array([[0.6, 0.4]])
    out = reweight_posteriors(probs, np.array([0.5, 0.5]), np.array([0.9, 0.1]))
    assert out[0, 0] == pytest.approx(0.6 * 0.9 / (0.6 * 0.9 + 0.4 * 0.1))
    assert out.sum() == pytest.approx(1.0)


def test_reweighting_with_equal_priors_is_the_identity(bundle, clinic_a):
    _, probs = clinic_a
    assert np.allclose(reweight_posteriors(probs, bundle.priors, bundle.priors), probs)


def test_culture_rule_and_predicted_ppv_on_a_small_example():
    probs = np.array([[0.9, 0.05, 0.05], [0.4, 0.5, 0.1], [0.2, 0.7, 0.1], [0.5, 0.3, 0.2]])
    assert culture_flags(probs, 0.5).tolist() == [False, True, True, True]
    assert workload(probs, 0.5) == 0.75
    flags = culture_flags(probs, 0.5)
    assert predicted_ppv(probs, flags) == pytest.approx((0.6 + 0.8 + 0.5) / 3)
    assert true_ppv(np.array([0, 1, 0, 2]), flags) == pytest.approx(2 / 3)


def test_correction_improves_nll_and_calibration_on_clinic_a(bundle, clinic_a):
    frame, probs = clinic_a
    estimated = em_prior(probs, bundle.priors).priors
    report = evaluate_correction(frame["culture"].to_numpy(), probs, bundle.priors, estimated)
    assert report.nll_corrected < report.nll_uncorrected
    assert report.ece_corrected < 0.04
    assert report.ece_corrected < report.ece_uncorrected


def test_corrected_ppv_prediction_is_accurate_and_uncorrected_is_not(bundle, clinic_a):
    frame, probs = clinic_a
    estimated = em_prior(probs, bundle.priors).priors
    report = evaluate_correction(frame["culture"].to_numpy(), probs, bundle.priors, estimated)
    assert abs(report.ppv_predicted_corrected - report.ppv_true) < 0.03
    assert abs(report.ppv_predicted_uncorrected - report.ppv_true) > 0.05
