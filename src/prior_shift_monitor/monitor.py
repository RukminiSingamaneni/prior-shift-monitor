"""Weekly prior monitoring: alert when the no-growth prior leaves its training value."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .estimate import bootstrap_priors, estimate_priors, percentile_interval
from .model import SourceBundle

LEVEL = 0.99
CONSECUTIVE = 2


@dataclass(frozen=True)
class WeekEstimate:
    week: int
    n: int
    priors: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    outside: bool
    alert: bool


def monitor_stream(
    bundle: SourceBundle,
    stream: pd.DataFrame,
    method: str = "em",
    level: float = LEVEL,
    n_boot: int = 300,
    consecutive: int = CONSECUTIVE,
    seed: int = 0,
) -> list[WeekEstimate]:
    """Weekly prior estimates with bootstrap CIs and a consecutive-weeks alert rule.

    A week is "outside" when the CI of the no-growth prior (class 0, the prevalence the lab
    watches) excludes its training prior. Watching one class keeps the per-week false-alarm rate at
    ``1 - level``; monitoring all three classes would need a multiplicity correction. ``lo`` and
    ``hi`` are still reported for every class. The alert fires in the week where the run of
    outside weeks reaches ``consecutive``, and stays on while the run continues.
    """
    weeks: list[WeekEstimate] = []
    run = 0
    for week, frame in stream.groupby("week", sort=True):
        probs = bundle.score(frame)
        point = estimate_priors(method, bundle, probs)
        draws = bootstrap_priors(method, bundle, probs, n_boot=n_boot, seed=seed + int(week))
        lo, hi = percentile_interval(draws, level)
        outside = bool(bundle.priors[0] < lo[0] or bundle.priors[0] > hi[0])
        run = run + 1 if outside else 0
        weeks.append(
            WeekEstimate(int(week), len(frame), point, lo, hi, outside, run >= consecutive)
        )
    return weeks


def first_alert_week(weeks: list[WeekEstimate]) -> int | None:
    """Week number of the first alert, or ``None``."""
    return next((w.week for w in weeks if w.alert), None)
