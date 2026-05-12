import numpy as np
import pytest

from prior_shift_monitor.diagnose import (
    CONSISTENT,
    NOT_LABEL_SHIFT,
    diagnose_target,
    energy_statistic,
    importance_resample,
    permutation_pvalue,
)
from prior_shift_monitor.model import build_source
from prior_shift_monitor.simulate import generate_site


def test_energy_statistic_matches_the_definition():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(6, 2))
    y = rng.normal(loc=1.0, size=(4, 2))
    pooled = np.vstack([x, y])
    d = np.linalg.norm(pooled[:, None] - pooled[None], axis=2)
    mask = np.array([True] * 6 + [False] * 4)
    dxy = d[:6, 6:].mean()
    dxx = d[:6, :6].sum() / 36
    dyy = d[6:, 6:].sum() / 16
    assert energy_statistic(d, mask) == pytest.approx(2 * dxy - dxx - dyy)


def test_permutation_test_separates_shifted_from_identical_samples():
    rng = np.random.default_rng(1)
    same_a, same_b = rng.normal(size=(200, 3)), rng.normal(size=(200, 3))
    far = rng.normal(loc=0.5, size=(200, 3))
    _, p_same = permutation_pvalue(same_a, same_b, np.random.default_rng(2))
    _, p_far = permutation_pvalue(same_a, far, np.random.default_rng(2))
    assert p_same > 0.05
    assert p_far == pytest.approx(1 / 200)


def test_importance_resample_follows_the_target_class_shares():
    y = np.repeat([0, 1, 2], 1000)
    probs = np.eye(3)[y]
    out = importance_resample(
        probs, y, np.array([0.85, 0.11, 0.04]), 1000, np.random.default_rng(0)
    )
    shares = out.mean(axis=0)
    assert np.allclose(shares, [0.85, 0.11, 0.04], atol=1e-9)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_label_shift_sites_are_consistent_and_covariate_shift_is_flagged(seed):
    bundle = build_source(seed)
    for site in ("clinic_a", "flu_season_ed"):
        probs = bundle.score(generate_site(site, seed))
        result = diagnose_target(bundle, probs, seed=seed)
        assert result.p_value > 0.05, (site, result.p_value)
        assert result.verdict == CONSISTENT
    result = diagnose_target(bundle, bundle.score(generate_site("clinic_cath", seed)), seed=seed)
    assert result.p_value < 0.01
    assert result.verdict == NOT_LABEL_SHIFT


def test_diagnosis_is_deterministic(bundle, clinic_a):
    probs = clinic_a[1][:300]  # determinism does not need the full 1,000-row subsample
    a = diagnose_target(bundle, probs, seed=4)
    b = diagnose_target(bundle, probs, seed=4)
    assert (a.statistic, a.p_value) == (b.statistic, b.p_value)
