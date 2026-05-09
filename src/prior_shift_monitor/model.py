"""Source classifier: standardised multinomial logistic regression plus bias-corrected
temperature scaling, and the labelled source reference that the estimators need."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .simulate import FEATURES, LABEL, SITES, generate_site, split_source

N_CLASSES = 3


def _calibrated_logits(logits: np.ndarray, log_temperature: float, bias: np.ndarray) -> np.ndarray:
    return logits / np.exp(log_temperature) + bias


def fit_temperature_bias(logits: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    """Fit one temperature and per-class biases (class 0 fixed at 0) by minimising NLL.

    Returns ``(temperature, bias)``. The temperature is parameterised on the log scale so it
    stays positive.
    """
    k = logits.shape[1]

    def objective(theta: np.ndarray) -> float:
        bias = np.concatenate([[0.0], theta[1:]])
        logp = log_softmax(_calibrated_logits(logits, theta[0], bias), axis=1)
        return float(-np.mean(logp[np.arange(len(y)), y]))

    start = np.zeros(k)
    result = minimize(objective, start, method="BFGS", options={"gtol": 1e-9})
    theta = result.x
    return float(np.exp(theta[0])), np.concatenate([[0.0], theta[1:]])


class SourceModel:
    """Logistic regression on standardised features with a calibration head."""

    def __init__(self, max_iter: int = 1000) -> None:
        self.scaler = StandardScaler()
        self.classifier = LogisticRegression(max_iter=max_iter)
        self.temperature = 1.0
        self.bias = np.zeros(N_CLASSES)

    def fit(
        self,
        train: pd.DataFrame,
        calibration: pd.DataFrame,
    ) -> SourceModel:
        """Fit the classifier on ``train`` and the calibration head on ``calibration``."""
        x = self.scaler.fit_transform(train[list(FEATURES)].to_numpy(dtype=float))
        self.classifier.fit(x, train[LABEL].to_numpy())
        cal_logits = self.logits(calibration)
        self.temperature, self.bias = fit_temperature_bias(
            cal_logits, calibration[LABEL].to_numpy()
        )
        return self

    def logits(self, frame: pd.DataFrame) -> np.ndarray:
        """Raw decision-function scores of the logistic regression."""
        x = self.scaler.transform(frame[list(FEATURES)].to_numpy(dtype=float))
        return self.classifier.decision_function(x)

    def predict_proba_uncalibrated(self, frame: pd.DataFrame) -> np.ndarray:
        return np.exp(log_softmax(self.logits(frame), axis=1))

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        """Calibrated class probabilities, p_s(y | x)."""
        z = _calibrated_logits(self.logits(frame), np.log(self.temperature), self.bias)
        return np.exp(log_softmax(z, axis=1))


@dataclass
class SourceBundle:
    """A trained source model with its held-out splits and derived reference quantities."""

    model: SourceModel
    train: pd.DataFrame
    calibration: pd.DataFrame
    test: pd.DataFrame
    priors: np.ndarray
    calibration_probs: np.ndarray
    calibration_pred: np.ndarray
    confusion: np.ndarray
    test_probs: np.ndarray

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(frame)


def hard_predictions(probs: np.ndarray, source_priors: np.ndarray) -> np.ndarray:
    """Triage decision: the class with the highest likelihood ratio, ``argmax p(y|x) / pi_s(y)``.

    This is the balanced-accuracy rule. It does not favour the majority class, so a specimen
    that looks even slightly like an infection is flagged, as a lab would want. The decision
    depends on the source priors only, never on the target, which is what BBSE requires.
    """
    return (np.asarray(probs) / np.asarray(source_priors)).argmax(axis=1)


def confusion_matrix(y: np.ndarray, pred: np.ndarray, k: int = N_CLASSES) -> np.ndarray:
    """Column-stochastic matrix C with C[i, j] = P(prediction = i | class = j)."""
    counts = np.zeros((k, k))
    np.add.at(counts, (pred, y), 1.0)
    return counts / counts.sum(axis=0, keepdims=True).clip(min=1.0)


def build_source(seed: int) -> SourceBundle:
    """Simulate the source site, split it, train and calibrate the classifier."""
    frame = generate_site("central", seed)
    assert len(frame) == SITES["central"].n
    train, calibration, test = split_source(frame, seed)
    model = SourceModel().fit(train, calibration)
    calibration_probs = model.predict_proba(calibration)
    priors = np.bincount(train[LABEL].to_numpy(), minlength=N_CLASSES) / len(train)
    calibration_pred = hard_predictions(calibration_probs, priors)
    return SourceBundle(
        model=model,
        train=train,
        calibration=calibration,
        test=test,
        priors=priors,
        calibration_probs=calibration_probs,
        calibration_pred=calibration_pred,
        confusion=confusion_matrix(calibration[LABEL].to_numpy(), calibration_pred),
        test_probs=model.predict_proba(test),
    )
