"""Seeded synthetic urinalysis data with planted class priors and a planted covariate shift.

Every specimen has a culture result (the class) and eleven features drawn from documented
class-conditional distributions. Features are conditionally independent given the class, except
that the specimen type (midstream or catheter) modifies the no-growth distribution at the
``clinic_cath`` site only.

Class-conditional distributions (no growth / gram-negative / gram-positive):

* age: normal, mean 52 / 58 / 76, sd 19 / 18 / 9, clipped to 18-95
* female: Bernoulli 0.55 / 0.75 / 0.65
* nitrite: Bernoulli 0.05 / 0.50 / 0.10
* leukocyte esterase grade 0-3: categorical (see ``LE_GRADE_PROBS``)
* log urine WBC (log1p per microlitre): normal, mean 2.5 / 4.6 / 3.4, sd 1.0 / 1.1 / 1.1
* log bacteria count (log1p per microlitre): normal, mean 3.0 / 5.8 / 4.0, sd 1.3 / 1.2 / 1.3
* epithelial cells per field: Poisson, mean 6 / 2 / 3 (contamination marker)
* catheter specimen: Bernoulli ``catheter_rate`` (0.10 at every site except ``clinic_cath``)
* dysuria, frequency, fever: Bernoulli (see ``SYMPTOM_PROBS``)

Class counts are fixed (``round(n * prior)``) and then shuffled, so empirical shares equal the
planted priors up to rounding.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

CLASSES = ("no_growth", "gram_negative", "gram_positive")
FEATURES = (
    "age",
    "female",
    "nitrite",
    "le_grade",
    "log_wbc",
    "log_bacteria",
    "epithelial",
    "catheter",
    "dysuria",
    "frequency",
    "fever",
)
LABEL = "culture"

SOURCE_PRIORS = (0.62, 0.28, 0.10)

AGE_MEAN = (52.0, 58.0, 76.0)
AGE_SD = (19.0, 18.0, 9.0)
FEMALE_P = (0.55, 0.75, 0.65)
NITRITE_P = (0.05, 0.50, 0.10)
LE_GRADE_PROBS = (
    (0.55, 0.25, 0.15, 0.05),
    (0.08, 0.17, 0.35, 0.40),
    (0.15, 0.20, 0.30, 0.35),
)
LOG_WBC_MEAN = (2.5, 4.6, 3.4)
LOG_WBC_SD = (1.0, 1.1, 1.1)
LOG_BACT_MEAN = (3.0, 5.8, 4.0)
LOG_BACT_SD = (1.3, 1.2, 1.3)
EPITHELIAL_MEAN = (6.0, 2.0, 3.0)
SYMPTOM_PROBS = {
    "dysuria": (0.15, 0.55, 0.30),
    "frequency": (0.15, 0.50, 0.25),
    "fever": (0.05, 0.20, 0.60),
}

# Catheterised no-growth specimens at clinic_cath: colonisation raises leukocytes and bacteria.
CATH_NO_GROWTH_WBC_SHIFT = 3.0
CATH_NO_GROWTH_BACT_SHIFT = 3.0


@dataclass(frozen=True)
class SiteSpec:
    """A collection site: sample size, class priors and its specimen-type mix."""

    name: str
    n: int
    priors: tuple[float, float, float]
    catheter_rate: float = 0.10
    cath_colonisation: bool = False


SITES: dict[str, SiteSpec] = {
    "central": SiteSpec("central", 12_000, SOURCE_PRIORS),
    "clinic_a": SiteSpec("clinic_a", 4_000, (0.85, 0.11, 0.04)),
    "flu_season_ed": SiteSpec("flu_season_ed", 3_000, (0.50, 0.38, 0.12)),
    "clinic_cath": SiteSpec(
        "clinic_cath", 3_000, SOURCE_PRIORS, catheter_rate=0.40, cath_colonisation=True
    ),
}
TARGET_SITES = ("clinic_a", "flu_season_ed", "clinic_cath")

STREAM_WEEKS = 12
STREAM_WEEK_SIZE = 300
STREAM_STEP_WEEK = 7
STREAM_EARLY_PRIORS = SOURCE_PRIORS
STREAM_LATE_PRIORS = (0.80, 0.20 * 0.28 / 0.38, 0.20 * 0.10 / 0.38)


def class_counts(n: int, priors: tuple[float, ...]) -> np.ndarray:
    """Integer class counts that sum to ``n`` and follow ``priors`` (largest remainder)."""
    raw = np.asarray(priors, dtype=float) * n
    counts = np.floor(raw).astype(int)
    order = np.argsort(-(raw - counts), kind="stable")
    for i in order[: n - counts.sum()]:
        counts[i] += 1
    return counts


def _draw_features(
    labels: np.ndarray, rng: np.random.Generator, catheter_rate: float, cath_colonisation: bool
) -> pd.DataFrame:
    n = len(labels)
    age_mu = np.take(AGE_MEAN, labels)
    age_sd = np.take(AGE_SD, labels)
    age = np.clip(np.round(rng.normal(age_mu, age_sd)), 18, 95)
    female = rng.random(n) < np.take(FEMALE_P, labels)
    nitrite = rng.random(n) < np.take(NITRITE_P, labels)

    catheter = rng.random(n) < catheter_rate
    colonised = catheter & (labels == 0) & cath_colonisation
    le_cdf = np.cumsum(np.asarray(LE_GRADE_PROBS), axis=1)[labels]
    le_grade = (rng.random(n)[:, None] > le_cdf).sum(axis=1).clip(0, 3)

    wbc_mu = np.take(LOG_WBC_MEAN, labels).astype(float)
    bact_mu = np.take(LOG_BACT_MEAN, labels).astype(float)
    wbc_mu = wbc_mu + CATH_NO_GROWTH_WBC_SHIFT * colonised
    bact_mu = bact_mu + CATH_NO_GROWTH_BACT_SHIFT * colonised
    log_wbc = np.clip(rng.normal(wbc_mu, np.take(LOG_WBC_SD, labels)), 0.0, None)
    log_bact = np.clip(rng.normal(bact_mu, np.take(LOG_BACT_SD, labels)), 0.0, None)
    epithelial = rng.poisson(np.take(EPITHELIAL_MEAN, labels))

    columns: dict[str, np.ndarray] = {
        "age": age,
        "female": female.astype(int),
        "nitrite": nitrite.astype(int),
        "le_grade": le_grade,
        "log_wbc": np.round(log_wbc, 3),
        "log_bacteria": np.round(log_bact, 3),
        "epithelial": epithelial,
        "catheter": catheter.astype(int),
    }
    for name, probs in SYMPTOM_PROBS.items():
        columns[name] = (rng.random(n) < np.take(probs, labels)).astype(int)
    frame = pd.DataFrame({name: columns[name] for name in FEATURES})
    frame[LABEL] = labels
    return frame


def generate(
    n: int,
    priors: tuple[float, ...],
    rng: np.random.Generator,
    catheter_rate: float = 0.10,
    cath_colonisation: bool = False,
) -> pd.DataFrame:
    """Draw ``n`` specimens with fixed class counts following ``priors``."""
    labels = np.repeat(np.arange(len(priors)), class_counts(n, priors))
    rng.shuffle(labels)
    return _draw_features(labels, rng, catheter_rate, cath_colonisation)


def generate_site(name: str, seed: int) -> pd.DataFrame:
    """Specimens for one named site; the same ``(name, seed)`` always gives the same frame."""
    spec = SITES[name]
    index = list(SITES).index(name)
    rng = np.random.default_rng([seed, index])
    return generate(spec.n, spec.priors, rng, spec.catheter_rate, spec.cath_colonisation)


def weekly_priors(week: int) -> tuple[float, float, float]:
    """Planted class priors for a 1-based week of the stream."""
    return STREAM_EARLY_PRIORS if week < STREAM_STEP_WEEK else STREAM_LATE_PRIORS


def weekly_stream(seed: int) -> pd.DataFrame:
    """Twelve weeks of 300 specimens; the no-growth prior steps from 0.62 to 0.80 at week 7."""
    rng = np.random.default_rng([seed, 99])
    frames = []
    for week in range(1, STREAM_WEEKS + 1):
        frame = generate(STREAM_WEEK_SIZE, weekly_priors(week), rng)
        frame["week"] = week
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def split_source(
    frame: pd.DataFrame, seed: int, n_train: int = 6_000, n_calibration: int = 3_000
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train / calibration / test split of the source site.

    Each split keeps the source class shares (up to rounding), so the training priors are also
    the priors the calibration head and the test split see.
    """
    rng = np.random.default_rng([seed, 1234])
    labels = frame[LABEL].to_numpy()
    parts: list[list[np.ndarray]] = [[], [], []]
    for c in np.unique(labels):
        members = rng.permutation(np.flatnonzero(labels == c))
        share = len(members) / len(frame)
        n_tr = round(n_train * share)
        n_ca = round(n_calibration * share)
        parts[0].append(members[:n_tr])
        parts[1].append(members[n_tr : n_tr + n_ca])
        parts[2].append(members[n_tr + n_ca :])
    train, calibration, test = (
        frame.iloc[rng.permutation(np.concatenate(p))].reset_index(drop=True) for p in parts
    )
    return train, calibration, test
