import numpy as np
import pytest

from prior_shift_monitor.correct import DEFAULT_THRESHOLD as THRESHOLD
from prior_shift_monitor.correct import culture_flags, sensitivity, true_ppv
from prior_shift_monitor.estimate import (
    bbse,
    bootstrap_priors,
    classify_and_count,
    confusion_condition,
    em_prior,
    estimate_priors,
    mle_mixture_weights,
    percentile_interval,
)
from prior_shift_monitor.model import confusion_matrix


def test_classify_and_count_is_the_prediction_share():
    pred = np.array([0, 0, 1, 2, 0, 1])
    assert classify_and_count(pred, 3).tolist() == [0.5, 1 / 3, 1 / 6]


def test_bbse_recovers_priors_exactly_from_a_known_confusion_matrix():
    confusion = np.array([[0.9, 0.2, 0.1], [0.07, 0.7, 0.2], [0.03, 0.1, 0.7]])
    truth = np.array([0.6, 0.3, 0.1])
    mu = confusion @ truth
    pred = np.repeat(np.arange(3), np.round(mu * 100000).astype(int))
    assert np.allclose(bbse(pred, confusion), truth, atol=1e-4)


def test_bbse_clips_negative_solutions_and_renormalises():
    confusion = np.array([[0.8, 0.3], [0.2, 0.7]])
    pred = np.array([0] * 90 + [1] * 10)  # mu = (0.9, 0.1) implies a negative second prior
    w = bbse(pred, confusion)
    assert w.min() >= 0 and w.sum() == pytest.approx(1.0)
    assert w.tolist() == [1.0, 0.0]


def test_bbse_refuses_a_classifier_that_never_predicts_one_class():
    y = np.repeat([0, 1, 2], 100)
    pred = np.where(y == 2, 1, y)  # gram-positive is never predicted
    confusion = confusion_matrix(y, pred)
    assert confusion_condition(confusion) > 1e6
    with pytest.raises(ValueError, match=r"condition number \S+ exceeds 50"):
        bbse(pred, confusion)


def test_bbse_error_reports_the_condition_number_value():
    confusion = np.array([[0.5, 0.5], [0.5, 0.5]])
    with pytest.raises(ValueError, match="condition number"):
        bbse(np.array([0, 1]), confusion)


def test_em_on_unshifted_probabilities_returns_the_source_priors():
    priors = np.array([0.5, 0.3, 0.2])
    probs = np.tile(priors, (50, 1))
    result = em_prior(probs, priors)
    assert result.converged
    assert np.allclose(result.priors, priors)


def test_em_recovers_a_shift_in_a_two_class_toy_problem():
    rng = np.random.default_rng(3)
    source = np.array([0.5, 0.5])
    y = rng.random(40000) < 0.2  # target prior of class 1 is 0.2
    # calibrated source posteriors from known likelihoods N(+-1, 1) with a 0.5/0.5 prior
    x = rng.normal(np.where(y, 1.0, -1.0), 1.0)
    p1 = 1 / (1 + np.exp(-2 * x))
    probs = np.column_stack([1 - p1, p1])
    est = em_prior(probs, source).priors
    assert est[1] == pytest.approx(0.2, abs=0.015)


def test_em_batch_matches_single_runs(bundle, clinic_a):
    _, probs = clinic_a
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(probs), size=(3, len(probs)))
    batch = em_prior(probs[idx], bundle.priors).priors
    for b in range(3):
        assert np.allclose(batch[b], em_prior(probs[idx[b]], bundle.priors).priors, atol=1e-8)


def test_cc_is_biased_but_bbse_and_em_recover_clinic_a(bundle, clinic_a, truth_a):
    _, probs = clinic_a
    cc = estimate_priors("cc", bundle, probs)
    assert abs(cc[0] - truth_a[0]) >= 0.04
    for method in ("bbse", "em"):
        est = estimate_priors(method, bundle, probs)
        assert np.abs(est - truth_a).max() <= 0.025, method


def test_em_equals_direct_maximum_likelihood_mixture_weights(bundle, clinic_a):
    _, probs = clinic_a
    em = em_prior(probs, bundle.priors)
    assert em.converged
    mle = mle_mixture_weights(probs, bundle.priors)
    assert np.abs(em.priors - mle).max() < 1e-4


def test_em_on_a_source_calibration_resample_returns_source_priors(bundle):
    rng = np.random.default_rng(11)
    idx = rng.integers(0, len(bundle.calibration_probs), len(bundle.calibration_probs))
    est = em_prior(bundle.calibration_probs[idx], bundle.priors).priors
    assert np.abs(est - bundle.priors).max() < 0.02


def test_pure_label_shift_leaves_sensitivity_alone_but_moves_ppv(bundle, clinic_a):
    frame, probs = clinic_a
    y = frame["culture"].to_numpy()
    y_src = bundle.test["culture"].to_numpy()
    sens_target = sensitivity(y, probs, 1, THRESHOLD)
    sens_source = sensitivity(y_src, bundle.test_probs, 1, THRESHOLD)
    assert abs(sens_target - sens_source) < 0.05
    ppv_target = true_ppv(y, culture_flags(probs, THRESHOLD))
    ppv_source = true_ppv(y_src, culture_flags(bundle.test_probs, THRESHOLD))
    assert ppv_source - ppv_target > 0.10


def test_bootstrap_interval_for_clinic_a_covers_the_truth(bundle, clinic_a, truth_a):
    _, probs = clinic_a
    for method in ("em", "bbse", "cc"):
        draws = bootstrap_priors(method, bundle, probs, n_boot=200, seed=0)
        lo, hi = percentile_interval(draws, 0.95)
        assert draws.shape == (200, 3)
        if method != "cc":  # CC is biased, so its interval is not expected to cover
            assert lo[0] <= truth_a[0] <= hi[0], method
        assert (lo <= hi).all()


def test_bootstrap_is_deterministic_for_a_fixed_seed(bundle, clinic_a):
    _, probs = clinic_a
    a = bootstrap_priors("em", bundle, probs, n_boot=20, seed=5)
    b = bootstrap_priors("em", bundle, probs, n_boot=20, seed=5)
    assert np.array_equal(a, b)


def test_unknown_method_is_rejected(bundle, clinic_a):
    with pytest.raises(ValueError, match="unknown method"):
        estimate_priors("nope", bundle, clinic_a[1])
