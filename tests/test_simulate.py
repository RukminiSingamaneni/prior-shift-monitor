import numpy as np
import pytest

from prior_shift_monitor.simulate import (
    FEATURES,
    LABEL,
    SITES,
    STREAM_STEP_WEEK,
    STREAM_WEEK_SIZE,
    STREAM_WEEKS,
    class_counts,
    generate_site,
    split_source,
    weekly_priors,
    weekly_stream,
)


@pytest.mark.parametrize("site", list(SITES))
def test_empirical_shares_match_planted_priors(site):
    frame = generate_site(site, seed=3)
    shares = np.bincount(frame[LABEL], minlength=3) / len(frame)
    assert len(frame) == SITES[site].n
    assert np.abs(shares - np.array(SITES[site].priors)).max() <= 0.015


def test_class_counts_sum_to_n_and_follow_priors():
    counts = class_counts(301, (0.62, 0.28, 0.10))
    assert counts.sum() == 301
    assert counts.tolist() == [187, 84, 30]


def test_same_seed_gives_identical_frames_and_different_seed_differs():
    a = generate_site("clinic_a", 5)
    b = generate_site("clinic_a", 5)
    c = generate_site("clinic_a", 6)
    assert a.equals(b)
    assert not a.equals(c)


def test_feature_columns_and_ranges():
    frame = generate_site("central", 1)
    assert tuple(frame.columns) == (*FEATURES, LABEL)
    assert frame["age"].between(18, 95).all()
    assert set(frame["le_grade"].unique()) == {0, 1, 2, 3}
    assert set(frame["nitrite"].unique()) <= {0, 1}
    assert (frame["log_wbc"] >= 0).all() and (frame["log_bacteria"] >= 0).all()


def test_class_conditional_nitrite_rates_follow_the_documentation():
    frame = generate_site("central", 2)
    rates = frame.groupby(LABEL)["nitrite"].mean().to_numpy()
    assert np.abs(rates - np.array([0.05, 0.50, 0.10])).max() < 0.03


def test_clinic_cath_has_more_catheters_and_raised_no_growth_scores():
    cath = generate_site("clinic_cath", 1)
    source = generate_site("central", 1)
    assert cath["catheter"].mean() > 0.35 > source["catheter"].mean() + 0.2
    ng_cath = cath[(cath[LABEL] == 0) & (cath["catheter"] == 1)]
    ng_mid = cath[(cath[LABEL] == 0) & (cath["catheter"] == 0)]
    assert ng_cath["log_wbc"].mean() - ng_mid["log_wbc"].mean() > 1.2
    assert ng_cath["log_bacteria"].mean() - ng_mid["log_bacteria"].mean() > 1.4


def test_weekly_stream_has_a_prevalence_step_at_week_seven():
    stream = weekly_stream(4)
    assert len(stream) == STREAM_WEEKS * STREAM_WEEK_SIZE
    share = stream.groupby("week")[LABEL].apply(lambda s: (s == 0).mean())
    assert share.loc[1 : STREAM_STEP_WEEK - 1].round(2).eq(0.62).all()
    assert share.loc[STREAM_STEP_WEEK:].round(2).eq(0.80).all()
    assert abs(sum(weekly_priors(9)) - 1.0) < 1e-12


def test_source_split_is_a_partition():
    frame = generate_site("central", 1)
    train, calibration, test = split_source(frame, 1)
    assert (len(train), len(calibration), len(test)) == (6000, 3000, 3000)
    assert np.bincount(train[LABEL]).sum() + len(calibration) + len(test) == len(frame)
