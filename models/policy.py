"""Select a review cutoff from one mature, sealed policy window."""
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class ReviewConstraints:
    budget: float
    min_precision: float | None = None
    max_fpr: float | None = None

    def __post_init__(self):
        if not 0 < self.budget < 1:
            raise ValueError("budget must be strictly between 0 and 1")
        for name, value in (("min_precision", self.min_precision), ("max_fpr", self.max_fpr)):
            if value is not None and not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")

    def select(self, scores, labels):
        """Maximize recall, then prefer fewer alerts. Never split equal scores."""
        scores, labels = np.asarray(scores, dtype=float), np.asarray(labels)
        if scores.ndim != 1 or scores.shape != labels.shape:
            raise ValueError("policy scores and labels must be aligned 1-D arrays")
        if not (np.isfinite(scores).all() and ((0 <= scores) & (scores <= 1)).all()
                and np.isin(labels, (0, 1)).all()):
            raise ValueError("policy scores must be probabilities and labels must be binary")
        report = dict(status="unavailable", reason=None, selected_on="mature_policy",
                      constraints=asdict(self), operator=">=", cutoff=None)
        if not len(scores):
            return {**report, "reason": "empty_policy"}
        positives = int(np.count_nonzero(labels == 1))
        negatives = len(labels) - positives
        if not positives or not negatives:
            return {**report, "reason": "no_positives" if not positives else "no_negatives"}

        order = np.argsort(-scores, kind="stable")
        ranked = scores[order]
        ends = np.r_[np.flatnonzero(ranked[:-1] != ranked[1:]) + 1, len(scores)]
        tp = np.cumsum(labels[order] == 1)[ends - 1]
        feasible = ends / len(scores) <= self.budget
        if self.min_precision is not None:
            feasible &= tp / ends >= self.min_precision
        if self.max_fpr is not None:
            feasible &= (ends - tp) / negatives <= self.max_fpr
        candidates = np.flatnonzero(feasible)
        if not len(candidates):
            return {**report, "reason": "no_nonempty_threshold_meets_constraints"}
        # With one fixed denominator, maximizing recall is equivalent to maximizing TP.
        # Ends are increasing, so the first maximum also minimizes reviews.
        best = candidates[np.argmax(tp[candidates])]
        return {**report, "status": "selected", "cutoff": float(ranked[ends[best] - 1])}
