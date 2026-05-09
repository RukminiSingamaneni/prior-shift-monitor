"""Label-shift consistency check.

Under pure label shift p(x|y) is unchanged, so target score vectors should look like source score
vectors re-weighted by the class-prior ratio. The check draws a stratified importance resample of
the labelled source test split (class counts follow the estimated target priors) and compares it
with a target subsample using the energy distance and a permutation test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist

from .estimate import em_prior
from .model import SourceBundle

SUBSAMPLE = 1_000
N_PERMUTATIONS = 199
ALPHA = 0.05  # verdict threshold: a null (pure label shift) site is flagged in 5% of runs
CONSISTENT = "label_shift_consistent"
NOT_LABEL_SHIFT = "not_label_shift"


@dataclass(frozen=True)
class Diagnosis:
    statistic: float
    p_value: float
    verdict: str
    target_priors: np.ndarray
    n_target: int
    n_source: int


def score_vectors(probs: np.ndarray) -> np.ndarray:
    """Calibrated scores as centred log-probabilities (the calibrated logits up to a constant).

    Probabilities saturate near 0 and 1 and hide where inside a confident region a specimen
    sits; the log scale keeps that information while staying a function of the calibrated output.
    """
    logp = np.log(np.clip(probs, 1e-9, 1.0))
    return logp - logp.mean(axis=1, keepdims=True)


def energy_statistic(distances: np.ndarray, in_x: np.ndarray) -> float:
    """Energy distance from a pooled distance matrix and a boolean membership of sample X."""
    a = in_x.astype(float)
    b = 1.0 - a
    n, m = a.sum(), b.sum()
    da = distances @ a
    dxx = a @ da
    dxy = b @ da
    dyy = distances.sum() - dxx - 2.0 * dxy
    return float(2.0 * dxy / (n * m) - dxx / n**2 - dyy / m**2)


def permutation_pvalue(
    x: np.ndarray, y: np.ndarray, rng: np.random.Generator, n_permutations: int = N_PERMUTATIONS
) -> tuple[float, float]:
    """Energy distance of ``x`` vs ``y`` and its permutation p-value ``(1 + hits) / (1 + B)``."""
    pooled = np.vstack([x, y])
    distances = cdist(pooled, pooled)
    labels = np.zeros(len(pooled), dtype=bool)
    labels[: len(x)] = True
    observed = energy_statistic(distances, labels)
    hits = 0
    for _ in range(n_permutations):
        if energy_statistic(distances, rng.permutation(labels)) >= observed:
            hits += 1
    return observed, (1 + hits) / (1 + n_permutations)


def importance_resample(
    probs: np.ndarray,
    y: np.ndarray,
    target_priors: np.ndarray,
    size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Rows of ``probs`` resampled so class shares follow ``target_priors``.

    Class counts are the largest-remainder rounding of ``size * target_priors`` and rows are
    drawn without replacement within each class (with replacement only when a class has fewer
    rows than requested). Per-class counts proportional to pi_t equal the importance weights
    pi_t / pi_s of the true source class, because the source class shares are fixed by the
    labelled pool.
    """
    k = probs.shape[1]
    raw = np.asarray(target_priors) * size
    counts = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - counts), kind="stable")[: size - counts.sum()]:
        counts[i] += 1
    picked = []
    for c in range(k):
        pool = np.flatnonzero(y == c)
        replace = counts[c] > len(pool)
        picked.append(rng.choice(pool, size=counts[c], replace=replace))
    return probs[np.concatenate(picked)]


def diagnose_target(
    bundle: SourceBundle,
    target_probs: np.ndarray,
    seed: int = 0,
    target_priors: np.ndarray | None = None,
    alpha: float = ALPHA,
) -> Diagnosis:
    """Test whether ``target_probs`` is consistent with label shift from the source."""
    rng = np.random.default_rng(seed)
    if target_priors is None:
        target_priors = em_prior(target_probs, bundle.priors).priors
    y_test = bundle.test["culture"].to_numpy()
    scores = score_vectors(target_probs)
    source_scores = score_vectors(bundle.test_probs)
    size = min(SUBSAMPLE, len(target_probs))
    source_sample = importance_resample(source_scores, y_test, target_priors, size, rng)
    target_sample = scores[rng.choice(len(scores), size=size, replace=False)]
    statistic, p_value = permutation_pvalue(target_sample, source_sample, rng)
    return Diagnosis(
        statistic=statistic,
        p_value=p_value,
        verdict=CONSISTENT if p_value >= alpha else NOT_LABEL_SHIFT,
        target_priors=np.asarray(target_priors),
        n_target=size,
        n_source=size,
    )
