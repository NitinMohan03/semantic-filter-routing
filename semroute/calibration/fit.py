"""Post-hoc calibrators for the cheap LLM (proposal 4.2, Guo et al. [9]).

All calibrators map raw scores in [0, 1] to calibrated P(match). They are fit on
the calib split only (never on thresh/eval), see scripts/calibrate.py.

  temp   temperature scaling: p = sigmoid(z / T), one parameter, keeps ranking
  platt  Platt scaling:       p = sigmoid(a*z + b), two parameters, keeps ranking
  iso    isotonic regression: monotone step function, can break ties
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from semroute.scorers.base import sigmoid, to_logit


def _nll(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _check(scores, labels) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    if s.shape != y.shape or s.ndim != 1:
        raise ValueError("scores and labels must be 1-D arrays of equal length")
    if len(s) == 0:
        raise ValueError("cannot fit a calibrator on zero examples")
    return s, y


class Calibrator(ABC):
    name: str

    @abstractmethod
    def fit(self, scores, labels) -> "Calibrator": ...

    @abstractmethod
    def transform(self, scores) -> np.ndarray: ...

    # Log-odds interface. Scores saturate to exactly 0.0/1.0 in float64 once |logit|
    # exceeds ~37, which creates ties and destroys ranking; working on stored logits
    # avoids that. Temperature/Platt override these to stay exact.
    def fit_logit(self, z, labels) -> "Calibrator":
        return self.fit(sigmoid(z), labels)

    def transform_logit(self, z) -> np.ndarray:
        return to_logit(self.transform(sigmoid(z)))

    def params(self) -> dict:
        return {}


class Identity(Calibrator):
    name = "raw"

    def fit(self, scores, labels):
        return self

    def transform(self, scores):
        return np.asarray(scores, dtype=float)

    def transform_logit(self, z):
        return np.asarray(z, dtype=float)


class TemperatureScaling(Calibrator):
    name = "temp"

    def __init__(self, bounds: tuple[float, float] = (0.05, 20.0)):
        self.bounds = bounds
        self.T = 1.0

    def fit(self, scores, labels):
        s, y = _check(scores, labels)
        return self.fit_logit(to_logit(s), y)

    def fit_logit(self, z, labels):
        z, y = _check(z, labels)
        lo, hi = np.log(self.bounds[0]), np.log(self.bounds[1])
        res = minimize_scalar(lambda lt: _nll(sigmoid(z / np.exp(lt)), y),
                              bounds=(lo, hi), method="bounded")
        self.T = float(np.exp(res.x))
        return self

    def transform(self, scores):
        return sigmoid(to_logit(scores) / self.T)

    def transform_logit(self, z):
        return np.asarray(z, dtype=float) / self.T

    def params(self):
        return {"T": self.T}


class PlattScaling(Calibrator):
    name = "platt"

    def __init__(self):
        self.a, self.b = 1.0, 0.0

    def fit(self, scores, labels):
        s, y = _check(scores, labels)
        return self.fit_logit(to_logit(s), y)

    def fit_logit(self, z, labels):
        z, y = _check(z, labels)
        if len(np.unique(y)) < 2:  # one class only: logistic fit is undefined
            self.a, self.b = 1.0, 0.0
            return self
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        lr.fit(z.reshape(-1, 1), y.astype(int))
        self.a, self.b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return self

    def transform(self, scores):
        return sigmoid(self.a * to_logit(scores) + self.b)

    def transform_logit(self, z):
        return self.a * np.asarray(z, dtype=float) + self.b

    def params(self):
        return {"a": self.a, "b": self.b}


class IsotonicCalibration(Calibrator):
    name = "iso"

    def __init__(self):
        self.iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip", increasing=True)

    def fit(self, scores, labels):
        s, y = _check(scores, labels)
        self.iso.fit(s, y)
        return self

    def transform(self, scores):
        return np.asarray(self.iso.predict(np.asarray(scores, dtype=float)), dtype=float)

    def params(self):
        return {"n_steps": int(len(getattr(self.iso, "X_thresholds_", [])))}


CALIBRATORS: dict[str, type[Calibrator]] = {
    "raw": Identity,
    "temp": TemperatureScaling,
    "platt": PlattScaling,
    "iso": IsotonicCalibration,
}


def make_calibrator(method: str) -> Calibrator:
    try:
        return CALIBRATORS[method]()
    except KeyError:
        raise ValueError(f"unknown calibration method {method!r}; options: {sorted(CALIBRATORS)}") from None
