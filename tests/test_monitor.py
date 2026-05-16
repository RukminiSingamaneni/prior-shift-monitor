import numpy as np
import pytest

from prior_shift_monitor.monitor import first_alert_week, monitor_stream
from prior_shift_monitor.simulate import STREAM_STEP_WEEK, weekly_stream


@pytest.fixture(scope="module")
def weeks(bundle):
    return monitor_stream(bundle, weekly_stream(7), n_boot=100, seed=7)


def test_alert_fires_after_two_consecutive_weeks_outside_the_interval(weeks):
    assert len(weeks) == 12
    assert not any(w.alert for w in weeks[:7])
    assert first_alert_week(weeks) in (8, 9)


def test_no_week_before_the_step_is_outside_for_two_weeks(weeks):
    pre = [w for w in weeks if w.week < STREAM_STEP_WEEK]
    assert sum(w.outside for w in pre) <= 1


def test_weekly_estimates_track_the_planted_step(weeks):
    early = np.mean([w.priors[0] for w in weeks[:6]])
    late = np.mean([w.priors[0] for w in weeks[6:]])
    assert abs(early - 0.62) < 0.03 and abs(late - 0.80) < 0.03
    assert all(w.lo[0] <= w.priors[0] <= w.hi[0] for w in weeks)


def test_a_stationary_stream_never_alerts(weeks):
    # the alert rule only looks backwards, so the first six weeks are a stationary stream
    assert first_alert_week(weeks[:6]) is None
