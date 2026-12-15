"""Layer 3a: IsolationForest anomaly score, used only as an input feature to the LightGBM model."""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from features.pipeline import ANOMALY_INPUTS


class AnomalyModel:
    def __init__(self, n_estimators: int = 200, random_state: int = 42):
        self.forest = IsolationForest(n_estimators=n_estimators, random_state=random_state, n_jobs=1)
        self.lo = self.hi = 0.0

    def fit(self, train: pd.DataFrame) -> "AnomalyModel":
        """Fit on the training split only."""
        X = train[ANOMALY_INPUTS].to_numpy(dtype=float)
        self.forest.fit(X)
        raw = -self.forest.score_samples(X)
        self.lo, self.hi = np.quantile(raw, [0.01, 0.99])
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        """Normalized score in [0, 1]; higher is more anomalous."""
        raw = -self.forest.score_samples(frame[ANOMALY_INPUTS].to_numpy(dtype=float))
        return np.clip((raw - self.lo) / max(self.hi - self.lo, 1e-9), 0.0, 1.0)

    def save(self, path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "AnomalyModel":
        return joblib.load(path)
