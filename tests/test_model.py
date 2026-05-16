import numpy as np

from prior_shift_monitor.metrics import expected_calibration_error, nll
from prior_shift_monitor.model import confusion_matrix, fit_temperature_bias


def test_calibration_head_does_not_hurt_and_is_calibrated(bundle):
    y = bundle.test["culture"].to_numpy()
    raw = bundle.model.predict_proba_uncalibrated(bundle.test)
    assert nll(bundle.test_probs, y) <= nll(raw, y) + 0.005
    assert expected_calibration_error(bundle.test_probs, y) < 0.03
    assert (bundle.test_probs.argmax(axis=1) == y).mean() > 0.8


def test_probabilities_are_a_simplex(bundle):
    assert np.allclose(bundle.test_probs.sum(axis=1), 1.0)
    assert (bundle.test_probs >= 0).all()


def test_temperature_scaling_recovers_a_planted_temperature():
    rng = np.random.default_rng(0)
    true_logits = rng.normal(0, 2.0, size=(20000, 3))
    p = np.exp(true_logits) / np.exp(true_logits).sum(axis=1, keepdims=True)
    y = np.array([rng.choice(3, p=row) for row in p])
    overconfident = true_logits * 2.0  # the classifier reports twice the true logits
    temperature, bias = fit_temperature_bias(overconfident, y)
    assert abs(temperature - 2.0) < 0.1
    assert np.abs(bias).max() < 0.1
    assert bias[0] == 0.0


def test_bias_term_corrects_a_constant_logit_offset():
    rng = np.random.default_rng(1)
    true_logits = rng.normal(0, 1.5, size=(20000, 3))
    p = np.exp(true_logits) / np.exp(true_logits).sum(axis=1, keepdims=True)
    y = np.array([rng.choice(3, p=row) for row in p])
    shifted = true_logits + np.array([0.0, 0.8, -0.6])
    temperature, bias = fit_temperature_bias(shifted, y)
    assert abs(temperature - 1.0) < 0.08
    assert np.allclose(bias, [0.0, -0.8, 0.6], atol=0.1)


def test_confusion_matrix_columns_are_conditional_distributions():
    y = np.array([0, 0, 0, 0, 1, 1, 2, 2])
    pred = np.array([0, 0, 0, 1, 1, 1, 1, 2])
    c = confusion_matrix(y, pred)
    assert np.allclose(c.sum(axis=0), 1.0)
    assert c[0, 0] == 0.75 and c[1, 0] == 0.25
    assert c[1, 1] == 1.0
    assert c[1, 2] == 0.5 and c[2, 2] == 0.5


def test_source_confusion_is_well_conditioned(bundle):
    assert np.linalg.cond(bundle.confusion) < 10
