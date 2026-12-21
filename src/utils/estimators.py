"""Estimators that are robust to classes missing from a training fold."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier


class LabelSafeXGBClassifier(XGBClassifier):
    """XGBClassifier that re-encodes labels on every fit.

    Plain XGBClassifier raises ``Invalid classes inferred from unique values of
    y`` when a class (here: water, which occupies very few blocks) is absent
    from a spatial-CV training fold. This wrapper encodes the labels it sees to
    0..K-1 and maps predictions back to the original labels.
    ``predict_proba`` columns follow ``label_classes_`` (the classes seen).
    """

    def fit(self, X, y, **kwargs):
        self._label_encoder = LabelEncoder().fit(y)
        self.label_classes_ = self._label_encoder.classes_
        return super().fit(X, self._label_encoder.transform(y), **kwargs)

    def predict(self, X, **kwargs):
        raw = super().predict(X, **kwargs)
        return self._label_encoder.inverse_transform(np.asarray(raw).astype(int))


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip every feature to its training percentiles (default 0.5-99.5).

    Needed in front of the SVM's StandardScaler: ratio indices of dark pixels
    (water) have very long tails after the BOA-offset correction (e.g. BAEI),
    which stretches the scaler and pushes the few water samples far away from
    the rest in an RBF kernel. Percentiles are learned on the training fold
    only, so nothing leaks from validation or test data.
    """

    def __init__(self, lower=0.5, upper=99.5):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        self.lo_ = np.nanpercentile(X, self.lower, axis=0)
        self.hi_ = np.nanpercentile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=np.float64), self.lo_, self.hi_)
