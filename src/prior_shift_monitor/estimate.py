"""Class-prior estimators for unlabelled target data.

* ``classify_and_count``: the share of hard predictions per class (biased under shift).
* ``bbse``: black-box shift estimation, inverting the source confusion matrix of hard predictions.
* ``em_prior``: maximum-likelihood label shift (Saerens EM) on calibrated probabilities.
* ``mle_mixture_weights``: the same likelihood maximised directly with a constrained optimiser,
  used to check that EM reached its fixed point.
* ``bootstrap_priors`` / ``percentile_interval``: bootstrap draws and intervals for any method.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .model import SourceBundle, confusion_matrix, hard_predictions

METHODS = ("cc", "bbse", "em")
DEFAULT_MAX_CONDITION = 50.0


def classify_and_count(pred: np.ndarray, k: int) -> np.ndarray:
    """Share of target specimens predicted in each class."""
    return np.bincount(pred, minlength=k) / len(pred)


def confusion_condition(confusion: np.ndarray) -> float:
    """2-norm condition number of the confusion matrix (``inf`` when singular)."""
    with np.errstate(all="ignore"):
        cond = float(np.linalg.cond(confusion))
    return cond if np.isfinite(cond) else float("inf")


def _project_to_simplex(w: np.ndarray) -> np.ndarray:
    clipped = np.clip(w, 0.0, None)
    total = clipped.sum()
    if total <= 0.0:
        raise ValueError("BBSE solution has no positive mass after clipping")
    return clipped / total


def bbse(
    pred: np.ndarray, confusion: np.ndarray, max_condition: float = DEFAULT_MAX_CONDITION
) -> np.ndarray:
    """Black-box shift estimation: solve ``C w = mu`` for the target priors ``w``.

    ``C[i, j] = P(pred = i | class = j)`` is measured on labelled source data and ``mu`` is the
    target distribution of hard predictions. The solution is clipped at zero and renormalised.
    Raises ``ValueError`` (with the condition number) when ``C`` is too ill conditioned to invert.
    """
    k = confusion.shape[0]
    cond = confusion_condition(confusion)
    if cond > max_condition:
        raise ValueError(
            f"BBSE refused: confusion matrix condition number {cond:.4g} exceeds {max_condition:g}"
        )
    mu = classify_and_count(pred, k)
    return _project_to_simplex(np.linalg.solve(confusion, mu))


@dataclass(frozen=True)
class EMResult:
    priors: np.ndarray
    n_iter: int
    converged: bool


def em_prior(
    probs: np.ndarray,
    source_priors: np.ndarray,
    tol: float = 1e-10,
    max_iter: int = 5000,
) -> EMResult:
    """Saerens EM for label shift on calibrated source posteriors.

    ``probs`` has shape ``(n, k)``. Each iteration reweights the posteriors by the current prior
    ratio and averages them. The leading batch dimension ``(b, n, k)`` is also accepted and runs
    all bootstrap resamples at once; ``converged`` then means every resample converged.
    """
    w = np.broadcast_to(source_priors, probs.shape[:-2] + (probs.shape[-1],)).copy()
    ratio_base = 1.0 / source_priors
    converged = False
    n_iter = 0
    for n_iter in range(1, max_iter + 1):  # noqa: B007
        adjusted = probs * (w * ratio_base)[..., None, :]
        adjusted /= adjusted.sum(axis=-1, keepdims=True)
        new = adjusted.mean(axis=-2)
        delta = float(np.max(np.abs(new - w)))
        w = new
        if delta < tol:
            converged = True
            break
    return EMResult(priors=w, n_iter=n_iter, converged=converged)


def mle_mixture_weights(probs: np.ndarray, source_priors: np.ndarray) -> np.ndarray:
    """Maximise ``sum_i log(sum_k w_k p_s(k|x_i) / pi_s(k))`` over the simplex directly.

    This is the target log-likelihood under label shift up to a constant, and EM converges to its
    maximiser. The problem is concave, so a constrained quasi-Newton solve finds the optimum.
    """
    k = probs.shape[1]
    scaled = probs / source_priors

    def objective(w: np.ndarray) -> float:
        return float(-np.mean(np.log(np.clip(scaled @ w, 1e-300, None))))

    def gradient(w: np.ndarray) -> np.ndarray:
        denom = np.clip(scaled @ w, 1e-300, None)
        return -(scaled / denom[:, None]).mean(axis=0)

    result = minimize(
        objective,
        np.full(k, 1.0 / k),
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(k)}],
        options={"ftol": 1e-15, "maxiter": 1000},
    )
    return result.x


def estimate_priors(method: str, bundle: SourceBundle, probs: np.ndarray) -> np.ndarray:
    """Point estimate of the target priors with one of ``METHODS``."""
    pred = hard_predictions(probs, bundle.priors)
    k = probs.shape[1]
    if method == "cc":
        return classify_and_count(pred, k)
    if method == "bbse":
        return bbse(pred, bundle.confusion)
    if method == "em":
        return em_prior(probs, bundle.priors).priors
    raise ValueError(f"unknown method {method!r}; choose from {METHODS}")


def bootstrap_priors(
    method: str,
    bundle: SourceBundle,
    probs: np.ndarray,
    n_boot: int = 200,
    seed: int = 0,
) -> np.ndarray:
    """``(n_boot, k)`` bootstrap draws of the prior estimate.

    Target specimens are resampled with replacement. For BBSE the labelled source calibration
    split is resampled too, because the confusion matrix is itself estimated. EM resamples the
    target only: the calibrated model is treated as fixed.
    """
    rng = np.random.default_rng(seed)
    n, k = probs.shape
    idx = rng.integers(0, n, size=(n_boot, n))
    if method == "em":
        return em_prior(probs[idx], bundle.priors).priors
    pred = hard_predictions(probs, bundle.priors)
    if method == "cc":
        onehot = np.eye(k)[pred]
        return onehot[idx].mean(axis=1)
    if method == "bbse":
        y_cal = bundle.calibration["culture"].to_numpy()
        n_cal = len(y_cal)
        cal_idx = rng.integers(0, n_cal, size=(n_boot, n_cal))
        draws = np.empty((n_boot, k))
        for b in range(n_boot):
            confusion = confusion_matrix(y_cal[cal_idx[b]], bundle.calibration_pred[cal_idx[b]], k)
            draws[b] = bbse(pred[idx[b]], confusion, max_condition=np.inf)
        return draws
    raise ValueError(f"unknown method {method!r}; choose from {METHODS}")


def percentile_interval(draws: np.ndarray, level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Equal-tailed percentile interval of bootstrap draws, per class."""
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(draws, [alpha, 1.0 - alpha], axis=0)
    return lo, hi
